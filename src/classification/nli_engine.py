from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import ClassificationConfig
from .hypotheses import DIMENSION_LABELS, HYPOTHESIS_TEMPLATES


class ZeroShotNLIClassifier:
    """Sentence-level zero-shot NLI classifier for four OIM dimensions."""

    def __init__(self, config: ClassificationConfig) -> None:
        self.config = config
        self.device = self._resolve_device()
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.model_id)
        self.model.to(self.device)
        self.model.eval()
        self.entailment_index = self._resolve_entailment_index()

    def _resolve_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _resolve_entailment_index(self) -> int:
        label2id = getattr(self.model.config, "label2id", {}) or {}
        for label, index in label2id.items():
            if str(label).lower() in {"entailment", "entails", "entail"}:
                return int(index)
        raise ValueError("Could not dynamically resolve entailment label index")

    def build_premise(self, row: pd.Series) -> str:
        sentence = str(row["sentence_text"])
        if self.config.context_mode == "section_and_sentence":
            section = str(row.get("section_path", "") or row.get("section_header", "") or "").strip()
            if section:
                return f"Section: {section}. Disclosure: {sentence}".strip()
        return sentence

    def _row_cache_key(self, frame: pd.DataFrame) -> pd.Series:
        sentence_id = frame["sentence_id"].astype(str)
        return frame["doc_id"].astype(str).fillna("") + "|" + sentence_id

    def classify(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """Run inference and return classified sentences plus runtime seconds."""
        inference_start = time.perf_counter()
        frame = frame.copy().reset_index(drop=True)
        cache_path = Path(self.config.outputs_dir) / self.config.cache_filename
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        cache: pd.DataFrame | None = None
        if cache_path.exists() and not self.config.force_recompute:
            cache = pd.read_parquet(cache_path)

        frame["sentence_id"] = frame["sentence_id"].astype(str)
        frame["_cache_key"] = self._row_cache_key(frame)

        result_columns = []
        for dimension, labels in DIMENSION_LABELS.items():
            result_columns.append(f"pred_{dimension}")
            result_columns.append(f"conf_{dimension}")
            result_columns.append(f"margin_{dimension}")
            result_columns.append(f"entropy_{dimension}")
            result_columns.append(f"is_low_conf_{dimension}")
            for label in labels:
                suffix = self._label_suffix(label)
                result_columns.extend([f"logit_{dimension}_{suffix}", f"prob_{dimension}_{suffix}"])

        if cache is not None and "_cache_key" in cache.columns:
            cache = cache.copy()
            complete_cache_cols = {"_cache_key", *result_columns}
            cache = cache[[c for c in cache.columns if c in complete_cache_cols]]
            cache = cache.drop_duplicates("_cache_key", keep="last")
            merged = frame.merge(cache, on="_cache_key", how="left", validate="one_to_one")
            missing_mask = merged[result_columns[0]].isna()
        else:
            merged = frame.copy()
            missing_mask = pd.Series(True, index=merged.index)

        if missing_mask.any():
            self._classify_missing(merged.loc[missing_mask].copy(), merged, missing_mask)

        for dimension in DIMENSION_LABELS:
            col = f"pred_{dimension}"
            if col in merged:
                merged[col] = merged[col].astype(str)

        start_columns = set(frame.columns)
        merged = merged.drop(columns=[c for c in merged.columns if c.startswith("_cache_key") and c not in start_columns], errors="ignore")
        merged = merged.drop(columns=["_cache_key"], errors="ignore")

        cache_frame = merged.copy()
        cache_frame["_cache_key"] = self._row_cache_key(cache_frame)
        cache_frame[["_cache_key", *[c for c in result_columns if c in cache_frame.columns]]].to_parquet(cache_path, index=False)

        if all(column in merged.columns for column in (
            "oim_framing", "temporal_orientation", "narrative_specificity",
        )):
            merged["oim_profile"] = (
                merged["oim_framing"].astype(str)
                + " | " + merged["temporal_orientation"].astype(str)
                + " | " + merged["narrative_specificity"].astype(str)
            )
        elif all(column in merged.columns for column in (
            "pred_oim_framing", "pred_temporal_orientation", "pred_narrative_specificity",
        )):
            merged["oim_profile"] = (
                merged["pred_oim_framing"].astype(str)
                + " | " + merged["pred_temporal_orientation"].astype(str)
                + " | " + merged["pred_narrative_specificity"].astype(str)
            )

        merged["mean_confidence"] = merged[[f"conf_{d}" for d in DIMENSION_LABELS]].mean(axis=1)
        merged["min_confidence"] = merged[[f"conf_{d}" for d in DIMENSION_LABELS]].min(axis=1)
        merged["mean_margin"] = merged[[f"margin_{d}" for d in DIMENSION_LABELS]].mean(axis=1)
        merged["mean_entropy"] = merged[[f"entropy_{d}" for d in DIMENSION_LABELS]].mean(axis=1)
        merged["n_low_conf_dims"] = merged[[f"is_low_conf_{d}" for d in DIMENSION_LABELS]].sum(axis=1)

        merged.attrs["cache_path"] = str(cache_path)
        self._assert_integrity(merged)
        return merged, float(time.perf_counter() - inference_start)

    def _label_suffix(self, label: str) -> str:
        return label.lower().replace(" ", "_").replace("&", "and").replace("-", "_").replace(",", "")

    def _classify_missing(self, missing: pd.DataFrame, merged: pd.DataFrame, missing_mask: pd.Series) -> float:
        start = time.perf_counter()
        premises = [self.build_premise(row) for _, row in missing.iterrows()]

        for dimension, labels in DIMENSION_LABELS.items():
            logits = np.zeros((len(missing), len(labels)), dtype=np.float32)
            for class_index, label in enumerate(labels):
                hypothesis = HYPOTHESIS_TEMPLATES[dimension][label]
                hypothesis_batch = [hypothesis] * len(premises)
                logits[:, class_index] = self._entailment_logits(premises, hypothesis_batch)

            probabilities = self._softmax(logits)
            pred_indices = probabilities.argmax(axis=1)
            sorted_probs = np.sort(probabilities, axis=1)
            margin = sorted_probs[:, -1] - sorted_probs[:, -2]
            entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(axis=1)
            entropy /= np.log(len(labels))
            confidence = probabilities.max(axis=1)

            suffixes = [self._label_suffix(label) for label in labels]
            for class_index, suffix in enumerate(suffixes):
                missing[f"logit_{dimension}_{suffix}"] = logits[:, class_index]
                missing[f"prob_{dimension}_{suffix}"] = probabilities[:, class_index]

            missing[f"pred_{dimension}"] = [labels[i] for i in pred_indices]
            missing[f"conf_{dimension}"] = confidence
            missing[f"margin_{dimension}"] = margin
            missing[f"entropy_{dimension}"] = entropy
            missing[f"is_low_conf_{dimension}"] = (
                (confidence < self.config.confidence_threshold)
                | (margin < self.config.margin_threshold)
            )

        result_prefixes = ("pred_", "logit_", "prob_", "conf_", "margin_", "entropy_", "is_low_conf_")
        result_columns = [c for c in missing.columns if c.startswith(result_prefixes)]
        for column in result_columns:
            if column not in merged:
                merged[column] = np.nan
            merged.loc[missing.index, column] = missing[column].values
        runtime = time.perf_counter() - start
        merged.attrs["runtime_seconds"] = runtime
        return runtime

    def _entailment_logits(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        scores: list[np.ndarray] = []
        for start in tqdm(range(0, len(premises), self.config.batch_size), desc="NLI batches", leave=False):
            premise_batch = premises[start:start + self.config.batch_size]
            hypothesis_batch = hypotheses[start:start + self.config.batch_size]
            encoded = self.tokenizer(
                premise_batch,
                hypothesis_batch,
                padding=True,
                truncation=True,
                max_length=self.config.max_sequence_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits[:, self.entailment_index].detach().cpu().float().numpy()
            scores.append(logits)
        return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def _assert_integrity(self, frame: pd.DataFrame) -> None:
        for dimension, labels in DIMENSION_LABELS.items():
            probability_columns = [f"prob_{dimension}_{self._label_suffix(label)}" for label in labels]
            if any(column not in frame for column in probability_columns):
                raise AssertionError(f"Missing probability columns for {dimension}")
            simplex = frame[probability_columns].sum(axis=1)
            if not np.isfinite(simplex.to_numpy()).all():
                raise AssertionError(f"Non-finite probabilities in {dimension}")
            if not np.allclose(simplex.to_numpy(), 1.0, atol=1e-5, rtol=0):
                raise AssertionError(f"Probability simplex failed for {dimension}")
