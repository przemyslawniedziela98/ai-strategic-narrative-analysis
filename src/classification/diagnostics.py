from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr, pearsonr

from .hypotheses import DIMENSION_LABELS


def build_run_stats(model_id: str, device: str, runtime_seconds: float, n_evaluated: int, frame: pd.DataFrame, cache_status: str) -> pd.DataFrame:
    """Build one-row run summary statistics."""
    simplex_ok = True
    for dimension, labels in DIMENSION_LABELS.items():
        suffixes = [label.lower().replace(" ", "_").replace("&", "and").replace("-", "_").replace(",", "") for label in labels]
        columns = [f"prob_{dimension}_{suffix}" for suffix in suffixes]
        if not set(columns).issubset(frame.columns):
            simplex_ok = False
            continue
        sums = frame[columns].sum(axis=1)
        simplex_ok = simplex_ok and bool(np.isfinite(sums.to_numpy()).all()) and bool(np.allclose(sums.to_numpy(), 1.0, atol=1e-5))
    return pd.DataFrame([{
        "model_checkpoint": model_id,
        "device": device,
        "runtime_seconds": round(runtime_seconds, 3),
        "n_evaluated": int(n_evaluated),
        "probability_simplex_status": "PASS" if simplex_ok else "FAIL",
        "cache_status": cache_status,
    }])


def build_dimension_summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Build count/share and distributional diagnostics per dimension and class."""
    rows: list[dict] = []
    for dimension in DIMENSION_LABELS:
        predicted = f"pred_{dimension}"
        for predicted_class in DIMENSION_LABELS[dimension]:
            subset = frame.loc[frame[predicted].astype(str) == predicted_class]
            count = len(subset)
            for metric in (f"conf_{dimension}", f"margin_{dimension}", f"entropy_{dimension}"):
                values = subset[metric].dropna().to_numpy(dtype=float)
                if len(values):
                    q25, median, q75 = np.percentile(values, [25, 50, 75])
                    row = {
                        "dimension": dimension,
                        "predicted_class": predicted_class,
                        "metric": metric,
                        "count": count,
                        "share_pct": 100 * count / len(frame) if len(frame) else 0,
                        "mean": float(values.mean()),
                        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0,
                        "median": float(median),
                        "iqr": float(q75 - q25),
                        "p10": float(np.percentile(values, 10)),
                        "p90": float(np.percentile(values, 90)),
                    }
                    rows.append(row)
    return pd.DataFrame(rows)


def build_threshold_sensitivity_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate coverage and mean confidence across confidence cutoffs."""
    rows: list[dict] = []
    for dimension in DIMENSION_LABELS:
        conf = frame[f"conf_{dimension}"].astype(float)
        for cutoff in np.arange(0.50, 0.951, 0.05):
            cutoff = round(float(cutoff), 2)
            retained = conf >= cutoff
            rows.append({
                "dimension": dimension,
                "minimum_confidence": cutoff,
                "coverage_pct": 100 * retained.mean(),
                "mean_confidence": float(conf[retained].mean()) if retained.any() else 0,
                "n_retained": int(retained.sum()),
            })
    return pd.DataFrame(rows)


def build_cross_dimensional_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Build contingency tables and chi-square/Cramer's V diagnostics."""
    pairs: list[tuple[str, str, str | None, str | None]] = [
        ("oim_framing", "temporal_orientation", None, None),
        ("oim_framing", "narrative_specificity", None, None),
        ("theme", "oim_framing", None, None),
    ]
    if "ai_family" in frame.columns:
        pairs.extend([("ai_family", "theme", None, None), ("ai_family", "oim_framing", None, None)])

    canonical_pairs = pairs
    rows: list[dict] = []
    for row_var, col_var, _, _ in canonical_pairs:
        row_column = row_var if row_var in frame.columns else f"pred_{row_var}"
        col_column = col_var if col_var in frame.columns else f"pred_{col_var}"
        if row_column not in frame.columns or col_column not in frame.columns:
            continue
        clean = frame[[row_column, col_column]].dropna()
        clean = clean.rename(columns={row_column: row_var, col_column: col_var})
        table = pd.crosstab(clean[row_var], clean[col_var])
        chi2, p_value, dof, expected = chi2_contingency(table)
        n = table.to_numpy().sum()
        phi2 = chi2 / n if n else 0
        r, k = table.shape
        cramers_v = np.sqrt(max(phi2 / min(r - 1, k - 1), 0)) if r > 1 and k > 1 else 0

        row_pct = pd.crosstab(clean[row_var], clean[col_var], normalize="index") * 100
        col_pct = pd.crosstab(clean[row_var], clean[col_var], normalize="columns") * 100
        for row_label in table.index:
            for col_label in table.columns:
                rows.append({
                    "pair": f"{row_var} × {col_var}",
                    "row_variable": row_var,
                    "column_variable": col_var,
                    "row_category": str(row_label),
                    "column_category": str(col_label),
                    "count": int(table.loc[row_label, col_label]),
                    "row_pct": float(row_pct.loc[row_label, col_label]),
                    "column_pct": float(col_pct.loc[row_label, col_label]),
                    "chi2": float(chi2),
                    "dof": int(dof),
                    "p_value": float(p_value),
                    "cramers_v": float(cramers_v),
                })
    return pd.DataFrame(rows)


def build_correlation_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Build Pearson and Spearman correlation matrices for key numeric variables."""
    candidates = ["word_count"]
    if "ai_confidence" in frame.columns:
        candidates.append("ai_confidence")
    for dimension in DIMENSION_LABELS:
        candidates.extend([f"conf_{dimension}", f"margin_{dimension}", f"entropy_{dimension}"])
    numeric = frame[[c for c in candidates if c in frame.columns]].apply(pd.to_numeric, errors="coerce")

    pearson = numeric.corr(method="pearson")
    spearman = numeric.corr(method="spearman")
    rows: list[dict] = []
    for variable_a in numeric.columns:
        for variable_b in numeric.columns:
            rows.append({
                "variable_a": variable_a,
                "variable_b": variable_b,
                "pearson_r": float(pearson.loc[variable_a, variable_b]) if pd.notna(pearson.loc[variable_a, variable_b]) else np.nan,
                "spearman_r": float(spearman.loc[variable_a, variable_b]) if pd.notna(spearman.loc[variable_a, variable_b]) else np.nan,
            })
    return pd.DataFrame(rows)


def extract_qualitative_audit_samples(frame: pd.DataFrame, top_k: int = 5, bottom_k: int = 5) -> dict[str, pd.DataFrame]:
    """Extract highest-confidence and lowest-margin examples per dimension."""
    text_col = "sentence_text" if "sentence_text" in frame.columns else "sentence"
    columns = [c for c in ["company", "year", "category", "subsector", text_col] if c in frame.columns]
    outputs: dict[str, pd.DataFrame] = {}
    for dimension in DIMENSION_LABELS:
        conf = f"conf_{dimension}"
        margin = f"margin_{dimension}"
        pred = f"pred_{dimension}"
        audit_cols = columns + [pred, conf, margin]
        high = frame.sort_values(conf, ascending=False).head(top_k)[audit_cols].copy()
        high["audit_type"] = "highest_confidence"
        low = frame.sort_values(margin, ascending=True).head(bottom_k)[audit_cols].copy()
        low["audit_type"] = "lowest_margin"
        outputs[dimension] = pd.concat([high, low], ignore_index=True)
    return outputs
