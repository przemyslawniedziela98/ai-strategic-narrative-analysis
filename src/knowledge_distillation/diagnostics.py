from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .codebook import Codebook


def build_teacher_agreement_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare GPT teacher labels with Stage III zero-shot predictions."""
    rows: list[dict] = []
    for dimension in Codebook.DIMENSIONS:
        teacher_col = dimension.name
        nli_col = f"pred_{dimension.name}"
        if nli_col not in frame.columns:
            continue
        clean = frame[[teacher_col, nli_col]].dropna()
        agreement = (clean[teacher_col].astype(str) == clean[nli_col].astype(str))
        kappa = cohen_kappa_score(clean[teacher_col], clean[nli_col]) if len(clean) else 0
        rows.append({
            "dimension": dimension.name,
            "n_compared": len(clean),
            "teacher_nli_agreement_pct": 100 * agreement.mean() if len(clean) else 0,
            "cohen_kappa": float(kappa),
        })
    return pd.DataFrame(rows)


def build_teacher_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Return GPT teacher label counts and shares for all dimensions."""
    rows: list[dict] = []
    for dimension in Codebook.DIMENSIONS:
        counts = frame[dimension.name].value_counts(dropna=True)
        for label in dimension.classes:
            count = int(counts.get(label, 0))
            rows.append({
                "dimension": dimension.name,
                "teacher_label": label,
                "count": count,
                "share_pct": 100 * count / len(frame) if len(frame) else 0,
            })
    return pd.DataFrame(rows)


def build_confusion_matrix_stats(predictions: pd.DataFrame, dimension: str, labels: tuple[str, ...]) -> pd.DataFrame:
    """Build normalized confusion-matrix rows for one student dimension."""
    matrix = confusion_matrix(
        predictions["true_label"],
        predictions["predicted_label"],
        labels=list(labels),
    )
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0) * 100

    rows = []
    for true_index, true_label in enumerate(labels):
        for predicted_index, predicted_label in enumerate(labels):
            rows.append({
                "dimension": dimension,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "count": int(matrix[true_index, predicted_index]),
                "normalized_pct": float(normalized[true_index, predicted_index]),
            })
    return pd.DataFrame(rows)


def build_reliability_table(predictions: pd.DataFrame, dimension: str, n_bins: int = 10) -> pd.DataFrame:
    """Build confidence-bin reliability table for held-out predictions."""
    probability_columns = [column for column in predictions.columns if column.startswith("prob_")]
    if not probability_columns:
        return pd.DataFrame()

    confidence = predictions[probability_columns].max(axis=1)
    correct = predictions["predicted_label"] == predictions["true_label"]
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(confidence, bins[1:-1], right=True)

    rows = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        rows.append({
            "dimension": dimension,
            "bin": bin_id + 1,
            "bin_lower": float(bins[bin_id]),
            "bin_upper": float(bins[bin_id + 1]),
            "n": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()),
            "accuracy": float(correct[mask].mean()),
            "calibration_gap": float(abs(confidence[mask].mean() - correct[mask].mean())),
        })
    return pd.DataFrame(rows)


def build_calibration_summary(reliability: pd.DataFrame) -> pd.DataFrame:
    """Summarize expected calibration error and bins for each dimension."""
    rows = []
    for dimension in reliability["dimension"].unique():
        subset = reliability.loc[reliability["dimension"] == dimension]
        total = subset["n"].sum()
        ece = float((subset["n"] / total * subset["calibration_gap"]).sum()) if total else 0
        rows.append({
            "dimension": dimension,
            "ece": ece,
            "mean_confidence": float((subset["n"] / total * subset["mean_confidence"]).sum()) if total else 0,
            "observed_accuracy": float((subset["n"] / total * subset["accuracy"]).sum()) if total else 0,
        })
    return pd.DataFrame(rows)


def build_error_audit(predictions: pd.DataFrame, dimension: str, text_column: str = "sentence_text", top_k: int = 10) -> pd.DataFrame:
    """Extract held-out errors ordered by confidence for qualitative review."""
    probability_columns = [column for column in predictions.columns if column.startswith("prob_")]
    if probability_columns:
        predictions = predictions.copy()
        predictions["confidence"] = predictions[probability_columns].max(axis=1)
    else:
        predictions = predictions.copy()
        predictions["confidence"] = np.nan

    errors = predictions.loc[predictions["predicted_label"] != predictions["true_label"]].copy()
    errors["dimension"] = dimension
    if text_column not in errors.columns:
        text_column = "sentence" if "sentence" in errors.columns else None

    columns = [column for column in ["dimension", text_column, "true_label", "predicted_label", "confidence"] if column]
    if not len(errors):
        return pd.DataFrame(columns=columns)
    return errors.sort_values("confidence", ascending=False).head(top_k)[columns].reset_index(drop=True)


def build_bootstrap_metrics(predictions: pd.DataFrame, dimension: str, n_bootstrap: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Estimate 95% bootstrap confidence intervals for held-out classification metrics."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    rng = np.random.default_rng(seed)
    y_true = predictions["true_label"]
    y_pred = predictions["predicted_label"]
    n = len(predictions)
    if n == 0:
        return pd.DataFrame()

    values = {"accuracy": [], "balanced_accuracy": [], "macro_f1": []}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, n)
        true_sample = y_true.iloc[indices]
        pred_sample = y_pred.iloc[indices]
        values["accuracy"].append(accuracy_score(true_sample, pred_sample))
        values["balanced_accuracy"].append(balanced_accuracy_score(true_sample, pred_sample))
        values["macro_f1"].append(f1_score(true_sample, pred_sample, average="macro", zero_division=0))

    point_estimates = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    rows = []
    for metric, samples in values.items():
        rows.append({
            "dimension": dimension,
            "metric": metric,
            "estimate": float(point_estimates[metric]),
            "bootstrap_mean": float(np.mean(samples)),
            "ci95_lower": float(np.percentile(samples, 2.5)),
            "ci95_upper": float(np.percentile(samples, 97.5)),
        })
    return pd.DataFrame(rows)
