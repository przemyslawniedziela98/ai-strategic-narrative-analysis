from __future__ import annotations

from pathlib import Path

import pandas as pd

from .codebook import Codebook


def load_distillation_input(config) -> pd.DataFrame:
    """Load Stage II/III sentence data for GPT labeling.

    Args:
        config: Knowledge-distillation configuration.

    Returns:
        Filtered verified-disclosure dataframe.
    """
    path = Path(config.input_parquet)
    if not path.exists():
        raise FileNotFoundError(f"Distillation input not found: {path}")

    frame = pd.read_parquet(path)
    if "verified_ai_sentence" in frame.columns:
        frame = frame.loc[frame["verified_ai_sentence"]].copy()

    text_column = config.text_column if config.text_column in frame.columns else (
        "sentence" if "sentence" in frame.columns else None
    )
    if text_column is None:
        raise ValueError("No supported disclosure text column found")

    frame[config.text_column if config.text_column == "sentence_text" else text_column] = frame[text_column].astype(str).str.strip()
    if "sentence_text" not in frame.columns:
        frame["sentence_text"] = frame[text_column].astype(str).str.strip()
    frame = frame.loc[frame["sentence_text"].str.len() > 0].copy()

    if "sentence_id" not in frame.columns:
        if "sent_id" in frame.columns:
            frame["sentence_id"] = frame["sent_id"].astype(str)
        else:
            frame["sentence_id"] = [f"sent_{i}" for i in range(len(frame))]

    if "doc_id" not in frame.columns:
        frame["doc_id"] = "unknown"

    frame["teacher_key"] = frame["doc_id"].astype(str).fillna("") + "|" + frame["sentence_id"].astype(str)

    return frame.reset_index(drop=True)


def save_codebook(config) -> Path:
    """Save the codebook as JSON for reproducibility."""
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    path = config.outputs_dir / "codebook.json"
    payload = {
        "codebook_version": Codebook.VERSION,
        "dimensions": [
            {
                "name": dimension.name,
                "labels": list(dimension.classes),
                "instruction": dimension.instruction,
            }
            for dimension in Codebook.DIMENSIONS
        ],
    }
    import json
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def merge_teacher_labels(frame: pd.DataFrame, teacher_labels: pd.DataFrame) -> pd.DataFrame:
    """Merge GPT teacher labels into sentence-level frame."""
    frame = frame.copy()
    teacher_labels = teacher_labels.copy()
    if "teacher_key" not in teacher_labels.columns:
        if "sentence_id" in teacher_labels.columns:
            teacher_labels = teacher_labels.rename(columns={"sentence_id": "teacher_key"})
        else:
            raise ValueError("Teacher labels must contain teacher_key or sentence_id")
    if "teacher_key" not in frame.columns:
        raise ValueError("Input frame must contain teacher_key")
    return frame.merge(teacher_labels, on="teacher_key", how="left", validate="one_to_one")


def save_knowledge_distillation_outputs(
    config,
    teacher_frame: pd.DataFrame,
    metrics: pd.DataFrame,
    reports: dict[str, pd.DataFrame],
    teacher_distribution: pd.DataFrame | None = None,
    teacher_agreement: pd.DataFrame | None = None,
    confusion_stats: pd.DataFrame | None = None,
    reliability_stats: pd.DataFrame | None = None,
    calibration_summary: pd.DataFrame | None = None,
    bootstrap_stats: pd.DataFrame | None = None,
    error_audit: pd.DataFrame | None = None,
) -> dict:
    """Save teacher labels and student evaluation artifacts."""
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    teacher_path = config.outputs_dir / "gpt_codebook_labeled_sentences.parquet"
    teacher_frame.to_parquet(teacher_path, index=False)
    paths["teacher_labels"] = teacher_path

    metrics_path = config.outputs_dir / "student_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    paths["student_metrics"] = metrics_path

    for dimension, report in reports.items():
        report_path = config.outputs_dir / f"classification_report_{dimension}.csv"
        report.to_csv(report_path)
        paths[f"report_{dimension}"] = report_path

    if teacher_distribution is not None:
        distribution_path = config.outputs_dir / "teacher_distribution.parquet"
        teacher_distribution.to_parquet(distribution_path, index=False)
        paths["teacher_distribution"] = distribution_path

    if teacher_agreement is not None:
        agreement_path = config.outputs_dir / "teacher_agreement.parquet"
        teacher_agreement.to_parquet(agreement_path, index=False)
        paths["teacher_agreement"] = agreement_path

    if confusion_stats is not None:
        confusion_path = config.outputs_dir / "confusion_stats.parquet"
        confusion_stats.to_parquet(confusion_path, index=False)
        paths["confusion_stats"] = confusion_path

    if reliability_stats is not None:
        reliability_path = config.outputs_dir / "reliability_stats.parquet"
        reliability_stats.to_parquet(reliability_path, index=False)
        paths["reliability_stats"] = reliability_path

    if calibration_summary is not None:
        calibration_path = config.outputs_dir / "calibration_summary.parquet"
        calibration_summary.to_parquet(calibration_path, index=False)
        paths["calibration_summary"] = calibration_path

    if bootstrap_stats is not None:
        bootstrap_path = config.outputs_dir / "bootstrap_stats.parquet"
        bootstrap_stats.to_parquet(bootstrap_path, index=False)
        paths["bootstrap_stats"] = bootstrap_path

    if error_audit is not None:
        error_audit_path = config.outputs_dir / "error_audit.parquet"
        error_audit.to_parquet(error_audit_path, index=False)
        paths["error_audit"] = error_audit_path

    return paths
