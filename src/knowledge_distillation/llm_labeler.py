from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from .codebook import Codebook
from .config import KnowledgeDistillationConfig


class GPTCodebookLabeler:
    """Codebook-guided GPT teacher with JSON validation and disk caching."""

    def __init__(self, config: KnowledgeDistillationConfig) -> None:
        self.config = config
        api_key = os.getenv(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"Missing API key. Set {config.api_key_env} in the environment before labeling."
            )

        try:
            import openai
            self.openai = openai
            if hasattr(openai, "OpenAI"):
                self.client = openai.OpenAI(api_key=api_key)
            else:
                openai.api_key = api_key
                self.client = None
        except ImportError as exc:
            raise ImportError("Install openai to use GPT codebook labeling") from exc

        random.seed(config.random_seed)
        self.config.outputs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def cache_path(self) -> Path:
        return self.config.outputs_dir / "gpt_codebook_labels.parquet"

    def _request_old_api(self, prompt: str, temperature: float) -> str:
        response = self.openai.ChatCompletion.create(
            model=self.config.gpt_model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "You are a reproducible research annotation engine. Follow the codebook exactly. Return only valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return response["choices"][0]["message"]["content"]

    def _request_new_api(self, prompt: str, temperature: float) -> str:
        response = self.client.chat.completions.create(
            model=self.config.gpt_model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "You are a reproducible research annotation engine. Follow the codebook exactly. Return only valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content

    def label_one(self, sentence: str, section_context: str = "") -> dict:
        """Request and validate one codebook-guided label."""
        prompt = Codebook.build_prompt(sentence, section_context)
        last_error: Exception | None = None

        for attempt in range(4):
            try:
                temperature = 0.0 if attempt == 0 else 0.2
                content = (
                    self._request_new_api(prompt, temperature)
                    if self.client is not None
                    else self._request_old_api(prompt, temperature)
                )
                parsed = json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
                return Codebook.validate_response(parsed)
            except Exception as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"GPT labeling failed after retries: {last_error}")

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Label verified disclosures with resumable disk caching."""
        frame = frame.copy().reset_index(drop=True)

        text_column = "sentence_text" if "sentence_text" in frame.columns else "sentence"
        if text_column not in frame.columns:
            raise ValueError("Frame must contain sentence_text or sentence")

        key_column = "sentence_id" if "sentence_id" in frame.columns else "sent_id"
        if key_column not in frame.columns:
            frame["sentence_id"] = [f"sent_{i}" for i in range(len(frame))]
            key_column = "sentence_id"

        frame["teacher_key"] = frame["doc_id"].astype(str).fillna("") + "|" + frame[key_column].astype(str)
        key_column = "teacher_key"

        cache = pd.DataFrame()
        if self.cache_path.exists() and not self.config.force_label_recompute:
            cache = pd.read_parquet(self.cache_path)

        cache_keys = set(cache["sentence_id"].astype(str)) if "sentence_id" in cache.columns else set()
        labeled_rows: list[dict] = []
        failed_rows: list[dict] = []

        for index, row in tqdm(frame.iterrows(), total=len(frame), desc="GPT codebook labeling"):
            sentence_id = str(row[key_column])
            if sentence_id in cache_keys:
                continue

            section = str(row.get("section_path", "") or row.get("section_header", "") or "")
            try:
                result = self.label_one(str(row[text_column]), section)
                labeled_rows.append({"sentence_id": sentence_id, **result})
            except Exception as exc:
                failed_rows.append({"sentence_id": sentence_id, "error": str(exc)})

        newly_labeled = pd.DataFrame(labeled_rows)

        if failed_rows:
            failure_path = self.config.outputs_dir / "gpt_label_failures.csv"
            pd.DataFrame(failed_rows).to_csv(failure_path, index=False)

        if len(cache) and len(newly_labeled):
            output = pd.concat([cache, newly_labeled], ignore_index=True)
            output = output.drop_duplicates("sentence_id", keep="last")
        elif len(newly_labeled):
            output = newly_labeled
        else:
            output = cache

        if len(output):
            output.to_parquet(self.cache_path, index=False)

        output = frame[[key_column]].merge(
            output.rename(columns={"sentence_id": "teacher_key"}),
            on="teacher_key",
            how="left",
            validate="one_to_one",
        )
        for dimension in ("theme", "temporal_orientation", "narrative_specificity", "oim_framing"):
            if dimension not in output:
                output[dimension] = pd.NA

        return output
