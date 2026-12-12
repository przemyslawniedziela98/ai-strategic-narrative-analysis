from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_verified_disclosures(config) -> pd.DataFrame:
    """Load and validate Stage II verified AI disclosures.

    Args:
        config: Classification configuration.

    Returns:
        Validated verified-sentence dataframe.
    """
    path = Path(config.input_parquet)
    if not path.exists():
        raise FileNotFoundError(f"Stage II input not found: {path}")

    frame = pd.read_parquet(path)
    if "verified_ai_sentence" not in frame.columns:
        raise ValueError("Missing required column 'verified_ai_sentence'")

    sentence_col = "sentence" if "sentence" in frame.columns else "sentence_text"
    if sentence_col not in frame.columns:
        raise ValueError("Missing required disclosure text column: 'sentence' or 'sentence_text'")

    frame = frame.loc[frame["verified_ai_sentence"]].copy()
    frame["sentence_text"] = frame[sentence_col].astype(str).str.strip()
    frame = frame.loc[frame["sentence_text"].str.len() > 0].copy()

    if "sent_id" in frame.columns:
        frame["sentence_id"] = frame["sent_id"]
    elif "sentence_id" not in frame.columns:
        frame["sentence_id"] = [f"sent_{i}" for i in range(len(frame))]

    if "category" in frame.columns:
        frame["subsector"] = frame["subsector"] if "subsector" in frame.columns else frame["category"]

    if "ai_family" not in frame.columns:
        pred = frame["predictive_eligible"] if "predictive_eligible" in frame.columns else False
        gen = frame["generative_eligible"] if "generative_eligible" in frame.columns else False
        if isinstance(pred, pd.Series) or isinstance(gen, pd.Series):
            pred_bool = pred.fillna(False).astype(bool) if isinstance(pred, pd.Series) else pd.Series(False, index=frame.index)
            gen_bool = gen.fillna(False).astype(bool) if isinstance(gen, pd.Series) else pd.Series(False, index=frame.index)
            frame["ai_family"] = np.select(
                [pred_bool & ~gen_bool, gen_bool & ~pred_bool, pred_bool & gen_bool],
                ["Analytical/Predictive", "Generative/Agentic", "Mixed"],
                default="Other/Unclear",
            )

    frame["word_count"] = frame["sentence_text"].str.split().str.len()
    return frame.reset_index(drop=True)


def save_classification_outputs(
    config,
    classified: pd.DataFrame,
    dimension_stats: pd.DataFrame,
    run_stats: pd.DataFrame,
    threshold_stats: pd.DataFrame,
    cross_dimensional_stats: pd.DataFrame,
    correlation_matrix: pd.DataFrame,
) -> dict[str, Path]:
    """Save Stage III classification and diagnostics outputs.

    Args:
        config: Classification configuration.
        classified: Sentence-level classified dataframe.
        dimension_stats: Dimension/class distributional statistics.
        run_stats: One-row run summary.
        threshold_stats: Confidence threshold sensitivity table.
        cross_dimensional_stats: Cross-dimensional association table.
        correlation_matrix: Sentence-level correlation matrix.

    Returns:
        Mapping of artifact names to output paths.
    """
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "classified": config.outputs_dir / "zero_shot_nli_classified.parquet",
        "dimension_stats": config.outputs_dir / "zero_shot_nli_dimension_stats.csv",
        "run_stats": config.outputs_dir / "zero_shot_nli_run_stats.csv",
        "threshold_stats": config.outputs_dir / "zero_shot_nli_threshold_stats.csv",
        "cross_dimensional_stats": config.outputs_dir / "zero_shot_nli_cross_dimensional_stats.csv",
        "correlation_matrix": config.outputs_dir / "zero_shot_nli_correlation_matrix.csv",
    }
    classified.to_parquet(paths["classified"], index=False)
    dimension_stats.to_csv(paths["dimension_stats"], index=False)
    run_stats.to_csv(paths["run_stats"], index=False)
    threshold_stats.to_csv(paths["threshold_stats"], index=False)
    cross_dimensional_stats.to_csv(paths["cross_dimensional_stats"], index=False)
    correlation_matrix.to_csv(paths["correlation_matrix"])
    return paths
