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

    def identify_resumable(self, sentences: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Identify AI discourse while reusing cached document results.

        Args:
            sentences: Sentence-level preprocessed dataframe.

        Returns:
            Tuple of identified sentences and processing run statistics.
        """
        cache_path = self.config.outputs_dir / "identified_sentences.parquet"
        existing = pd.DataFrame()

        if cache_path.exists() and not self.config.overwrite:
            existing = pd.read_parquet(cache_path)

        required_cache_cols = {
            "doc_id",
            "verified_ai_sentence",
            "candidate_ai_sentence",
            "verified_ai_mentions",
            "generative_mention_count",
            "predictive_mention_count",
        }
        cache_is_usable = required_cache_cols.issubset(existing.columns)
        if not cache_is_usable:
            existing = pd.DataFrame()

        if "doc_id" in sentences.columns:
            all_doc_ids = set(sentences["doc_id"].dropna().astype(str))
            existing_doc_ids = set(existing["doc_id"].dropna().astype(str)) if len(existing) else set()
        else:
            all_doc_ids = set()
            existing_doc_ids = set()

        missing_doc_ids = all_doc_ids - existing_doc_ids
        if len(existing) and not missing_doc_ids:
            identified = existing.copy()
            status = "cached"
        elif not len(existing) or self.config.overwrite:
            identified = self.identify(sentences)
            missing_doc_ids = all_doc_ids
            status = "processed"
        else:
            missing = sentences[sentences["doc_id"].astype(str).isin(missing_doc_ids)].copy()
            newly_identified = self.identify(missing)
            identified = pd.concat([existing, newly_identified], ignore_index=True)
            status = "resumed"

        doc_stats = (
            identified.groupby("doc_id", as_index=False)
            .agg(
                company=("company", "first"),
                year=("year", "first"),
                category=("category", "first"),
                total_sentences=("sentence", "count"),
                candidate_ai_sentences=("candidate_ai_sentence", "sum"),
                identified_disclosures=("verified_ai_sentence", "sum"),
                total_ai_mentions=("verified_ai_mentions", "sum"),
            )
        )
        doc_stats["candidate_ai_pct"] = np.where(
            doc_stats["total_sentences"] > 0,
            100 * doc_stats["candidate_ai_sentences"] / doc_stats["total_sentences"],
            0,
        )
        doc_stats["identified_disclosure_pct"] = np.where(
            doc_stats["total_sentences"] > 0,
            100 * doc_stats["identified_disclosures"] / doc_stats["total_sentences"],
            0,
        )
        doc_stats["identified_document"] = doc_stats["identified_disclosures"] > 0
        doc_stats["run_status"] = status

        return identified, doc_stats

    def document_and_sentence_statistics(self, identified: pd.DataFrame, doc_stats: pd.DataFrame) -> pd.DataFrame:
        """Build summary statistics for identified documents and sentences.

        Args:
            identified: Sentence-level identified dataframe.
            doc_stats: Per-document identification dataframe.

        Returns:
            One-row summary statistics dataframe.
        """
        total_documents = int(doc_stats["doc_id"].nunique())
        identified_documents = int(doc_stats["identified_document"].sum())
        total_sentences = int(len(identified))
        candidate_sentences = int(identified["candidate_ai_sentence"].sum())
        identified_disclosures = int(identified["verified_ai_sentence"].sum())

        return pd.DataFrame([{
            "run_status": str(doc_stats["run_status"].iloc[0]) if len(doc_stats) else "none",
            "total_documents": total_documents,
            "identified_documents": identified_documents,
            "identified_documents_pct": 100 * identified_documents / total_documents if total_documents else 0,
            "total_sentences": total_sentences,
            "candidate_ai_sentences": candidate_sentences,
            "candidate_ai_sentences_pct": 100 * candidate_sentences / total_sentences if total_sentences else 0,
            "identified_disclosures": identified_disclosures,
            "identified_disclosures_pct": 100 * identified_disclosures / total_sentences if total_sentences else 0,
        }])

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

    def save_outputs(
        self,
        identified: pd.DataFrame,
        aggregates: dict[str, pd.DataFrame],
        doc_stats: pd.DataFrame | None = None,
        run_stats: pd.DataFrame | None = None,
    ) -> dict[str, Path]:
        """Save sentence-level, document-level and aggregate outputs.

        Args:
            identified: Sentence-level identification dataframe.
            aggregates: Aggregated outputs dictionary.
            doc_stats: Optional per-document identification statistics.
            run_stats: Optional overall run summary statistics.

        Returns:
            Dictionary of saved paths.
        """
        paths = {
            "sentences": self.config.outputs_dir / "identified_sentences.parquet",
            "overall_year": self.config.outputs_dir / "identification_overall_year.csv",
            "by_category_year": self.config.outputs_dir / "identification_by_category_year.csv",
            "by_company_year": self.config.outputs_dir / "identification_by_company_year.csv",
            "documents": self.config.outputs_dir / "identified_documents_statistics.csv",
            "run": self.config.outputs_dir / "identification_run_statistics.csv",
        }
        identified.to_parquet(paths["sentences"], index=False)
        aggregates["overall_year"].to_csv(paths["overall_year"], index=False)
        aggregates["by_category_year"].to_csv(paths["by_category_year"], index=False)
        aggregates["by_company_year"].to_csv(paths["by_company_year"], index=False)

        if doc_stats is not None:
            doc_stats.to_csv(paths["documents"], index=False)
        if run_stats is not None:
            run_stats.to_csv(paths["run"], index=False)
        return paths
