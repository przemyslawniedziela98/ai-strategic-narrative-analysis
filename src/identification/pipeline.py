from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import IdentificationConfig
from .lexicon import NEGATIVE_CONTEXT_PATTERNS, TERM_PATTERNS, compile_patterns


GENERATIVE_STRICT_LABELS = ("genai", "llm", "training_inference")
PREDICTIVE_LABELS = ("adjacent_analytics", "machine_learning", "deep_learning", "neural_networks", "computer_vision")
CORE_AI_LABELS = (
    "ai",
    "genai",
    "machine_learning",
    "deep_learning",
    "llm",
    "nlp",
    "computer_vision",
    "neural_networks",
    "mlops",
    "training_inference",
)


class IdentificationPipeline:
    """Pipeline for AI discourse identification on sentence-level corpus."""

    def __init__(self, config: IdentificationConfig) -> None:
        """Initialize identification pipeline.

        Args:
            config: Runtime identification configuration.
        """
        self.config = config
        self.config.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.compiled_terms = compile_patterns(TERM_PATTERNS)
        self.compiled_negative = compile_patterns(NEGATIVE_CONTEXT_PATTERNS)

    def load_sentences(self) -> pd.DataFrame:
        """Load sentence corpus from preprocessing output.

        Returns:
            Cleaned sentence dataframe.
        """
        frame = pd.read_parquet(self.config.sentences_path)
        frame = frame.copy()
        frame["sentence"] = frame["sentence"].astype(str).str.strip()
        frame["n_words"] = frame["sentence"].str.split().str.len()
        frame = frame[frame["n_words"] >= self.config.min_sentence_words].copy()
        return frame

    def detect_mentions(self, sentence: str) -> dict[str, int]:
        """Count lexicon mentions in one sentence.

        Args:
            sentence: Input sentence text.

        Returns:
            Counts by lexicon label.
        """
        return {label: len(pattern.findall(sentence)) for label, pattern in self.compiled_terms.items()}

    def detect_negative_context(self, sentence: str) -> dict[str, int]:
        """Count negative-context cues for semantic filtering.

        Args:
            sentence: Input sentence text.

        Returns:
            Counts by negative-context label.
        """
        return {label: len(pattern.findall(sentence)) for label, pattern in self.compiled_negative.items()}

    def identify(self, sentences: pd.DataFrame) -> pd.DataFrame:
        """Run discourse identification and semantic filtering.

        Args:
            sentences: Sentence-level dataframe.

        Returns:
            Sentence-level identification dataframe.
        """
        frame = sentences.copy()
        mention_rows = frame["sentence"].map(self.detect_mentions)
        for label in self.compiled_terms:
            frame[f"count_{label}"] = mention_rows.map(lambda row, key=label: row[key])

        neg_rows = frame["sentence"].map(self.detect_negative_context)
        for label in self.compiled_negative:
            frame[f"neg_{label}"] = neg_rows.map(lambda row, key=label: row[key])

        term_cols = [f"count_{label}" for label in self.compiled_terms]
        neg_cols = [f"neg_{label}" for label in self.compiled_negative]
        core_cols = [f"count_{label}" for label in CORE_AI_LABELS if f"count_{label}" in frame.columns]

        frame["ai_mention_count"] = frame[term_cols].sum(axis=1)
        frame["negative_context_count"] = frame[neg_cols].sum(axis=1)
        frame["candidate_ai_sentence"] = frame["ai_mention_count"] > 0
        frame["core_ai_signal_count"] = frame[core_cols].sum(axis=1) if core_cols else 0
        frame["verified_ai_sentence"] = (
            frame["candidate_ai_sentence"]
            & (frame["negative_context_count"] == 0)
            & (frame["core_ai_signal_count"] > 0)
        )
        frame["verified_ai_mentions"] = np.where(frame["verified_ai_sentence"], frame["ai_mention_count"], 0)

        generative_cols = [f"count_{label}" for label in GENERATIVE_STRICT_LABELS if f"count_{label}" in frame.columns]
        predictive_cols = [f"count_{label}" for label in PREDICTIVE_LABELS if f"count_{label}" in frame.columns]

        raw_generative_mentions = frame[generative_cols].sum(axis=1) if generative_cols else 0
        raw_predictive_mentions = frame[predictive_cols].sum(axis=1) if predictive_cols else 0
        frame["generative_mention_count"] = np.where(frame["verified_ai_sentence"], raw_generative_mentions, 0)
        frame["predictive_mention_count"] = np.where(frame["verified_ai_sentence"], raw_predictive_mentions, 0)
        frame["other_ai_mention_count"] = (
            frame["verified_ai_mentions"] - frame["generative_mention_count"] - frame["predictive_mention_count"]
        ).clip(lower=0)

        frame["generative_eligible"] = frame["generative_mention_count"] > 0
        frame["predictive_eligible"] = frame["predictive_mention_count"] > 0

        frame["ai_confidence"] = np.where(
            frame["candidate_ai_sentence"],
            frame["ai_mention_count"] / (frame["ai_mention_count"] + frame["negative_context_count"] + 1e-9),
            0.0,
        )
        return frame

    def aggregate(self, identified: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Aggregate identification outcomes for panel analysis.

        Args:
            identified: Sentence-level identification dataframe.

        Returns:
            Dictionary of aggregated dataframes.
        """
        overall_year = (
            identified.groupby("year", as_index=False)
            .agg(
                total_sentences=("sentence", "count"),
                candidate_ai_sentences=("candidate_ai_sentence", "sum"),
                verified_ai_sentences=("verified_ai_sentence", "sum"),
                total_ai_mentions=("verified_ai_mentions", "sum"),
            )
            .sort_values("year")
        )
        overall_year["candidate_ai_pct"] = 100 * overall_year["candidate_ai_sentences"] / overall_year["total_sentences"]
        overall_year["verified_ai_pct"] = 100 * overall_year["verified_ai_sentences"] / overall_year["total_sentences"]

        by_category_year = (
            identified.groupby(["category", "year"], as_index=False)
            .agg(
                total_sentences=("sentence", "count"),
                candidate_ai_sentences=("candidate_ai_sentence", "sum"),
                verified_ai_sentences=("verified_ai_sentence", "sum"),
                total_ai_mentions=("verified_ai_mentions", "sum"),
            )
            .sort_values(["category", "year"])
        )
        by_category_year["verified_ai_pct"] = 100 * by_category_year["verified_ai_sentences"] / by_category_year["total_sentences"]

        by_company_year = (
            identified.groupby(["company", "year"], as_index=False)
            .agg(
                total_sentences=("sentence", "count"),
                verified_ai_sentences=("verified_ai_sentence", "sum"),
                total_ai_mentions=("verified_ai_mentions", "sum"),
            )
            .sort_values(["company", "year"])
        )

        return {
            "overall_year": overall_year,
            "by_category_year": by_category_year,
            "by_company_year": by_company_year,
        }

    def save_outputs(self, identified: pd.DataFrame, aggregates: dict[str, pd.DataFrame]) -> dict[str, Path]:
        """Save sentence-level and aggregate outputs.

        Args:
            identified: Sentence-level identification dataframe.
            aggregates: Aggregated outputs dictionary.

        Returns:
            Dictionary of saved paths.
        """
        paths = {
            "sentences": self.config.outputs_dir / "identified_sentences.parquet",
            "overall_year": self.config.outputs_dir / "identification_overall_year.csv",
            "by_category_year": self.config.outputs_dir / "identification_by_category_year.csv",
            "by_company_year": self.config.outputs_dir / "identification_by_company_year.csv",
        }
        identified.to_parquet(paths["sentences"], index=False)
        aggregates["overall_year"].to_csv(paths["overall_year"], index=False)
        aggregates["by_category_year"].to_csv(paths["by_category_year"], index=False)
        aggregates["by_company_year"].to_csv(paths["by_company_year"], index=False)
        return paths
