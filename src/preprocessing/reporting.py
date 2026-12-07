from __future__ import annotations

import numpy as np
import pandas as pd


def company_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Build company-level summary metrics.

    Args:
        summary: Document summary dataframe.

    Returns:
        Company-level aggregated metrics.
    """
    return (
        summary.groupby("company")
        .agg(
            docs=("doc_id", "count"),
            ok=("status", lambda s: int((s == "ok").sum())),
            sentences=("n_sentences", "sum"),
            tables=("n_tables", "sum"),
            avg_pages=("n_pages", "mean"),
        )
        .round(1)
        .sort_values("sentences", ascending=False)
    )


def coverage_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    """Build company-year sentence matrix.

    Args:
        summary: Document summary dataframe.

    Returns:
        Pivoted coverage matrix.
    """
    return summary.pivot_table(index="company", columns="year", values="n_sentences", aggfunc="sum")


def log_coverage(matrix: pd.DataFrame) -> pd.DataFrame:
    """Apply log scaling to coverage matrix.

    Args:
        matrix: Coverage matrix.

    Returns:
        Log-scaled matrix.
    """
    return np.log10(matrix + 1)


def mark_sentences(paragraph_text: str, spans: list[tuple[int, int]]) -> str:
    """Annotate sentence spans inside paragraph text.

    Args:
        paragraph_text: Paragraph text.
        spans: Sentence spans.

    Returns:
        Paragraph text with visual sentence boundaries.
    """
    out: list[str] = []
    last = 0
    for start, end in spans:
        out.append(paragraph_text[last:start])
        out.append(f"⟦{paragraph_text[start:end]}⟧")
        last = end
    out.append(paragraph_text[last:])
    return "".join(out)
