from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .hypotheses import DIMENSION_LABELS


def set_publication_style() -> None:
    """Apply consistent publication-ready plot defaults."""
    sns.set_theme(style="ticks", context="paper")
    import matplotlib.pyplot as mpl
    mpl.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
    })


def figure_class_distribution(frame: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot predicted class counts and shares across four dimensions."""
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, dimension in zip(axes.flat, DIMENSION_LABELS):
        predicted = f"pred_{dimension}"
        counts = frame[predicted].value_counts().reindex(DIMENSION_LABELS[dimension], fill_value=0)
        shares = 100 * counts / counts.sum() if counts.sum() else counts.astype(float)
        bars = ax.bar(counts.index, counts.values, color="#4C78A8")
        ax.set_title(dimension.replace("_", " ").title(), fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.tick_params(axis="x", labelrotation=25, labelsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for bar, count, share in zip(bars, counts.values, shares.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(count)}\n({share:.1f}%)", ha="center", va="bottom", fontsize=12)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def figure_confidence_distributions(frame: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot one stacked row per dimension for confidence and margin distributions."""
    set_publication_style()
    dimensions = list(DIMENSION_LABELS)
    fig, axes = plt.subplots(len(dimensions), 2, figsize=(16, 4 * len(dimensions)), squeeze=False)

    for row_index, dimension in enumerate(dimensions):
        for column_index, (metric, metric_title) in enumerate((("conf", "Confidence"), ("margin", "Decision margin"))):
            ax = axes[row_index, column_index]
            rows = []
            for predicted in DIMENSION_LABELS[dimension]:
                values = frame.loc[
                    frame[f"pred_{dimension}"].astype(str) == predicted,
                    f"{metric}_{dimension}",
                ].dropna()
                for value in values:
                    rows.append({"predicted": predicted, "value": float(value)})

            plot_df = pd.DataFrame(rows)
            if not plot_df.empty:
                sns.boxplot(data=plot_df, x="predicted", y="value", hue="predicted", legend=False, ax=ax)
                sns.stripplot(data=plot_df, x="predicted", y="value", color="#5A5A5A", alpha=0.25, size=2, ax=ax)

            ax.set_title(f"{dimension.replace('_', ' ').title()} — {metric_title}", fontsize=12)
            ax.set_xlabel("Predicted class", fontsize=12)
            ax.set_ylabel(metric_title, fontsize=12)
            ax.tick_params(axis="x", labelrotation=20, labelsize=12)
            ax.tick_params(axis="y", labelsize=12)
            ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def figure_threshold_sensitivity(threshold_df: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot coverage versus mean confidence across thresholds."""
    set_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.lineplot(data=threshold_df, x="minimum_confidence", y="coverage_pct", hue="dimension", marker="o", ax=axes[0])
    sns.lineplot(data=threshold_df, x="minimum_confidence", y="mean_confidence", hue="dimension", marker="o", ax=axes[1])
    axes[0].set_title("Retained Sample Coverage", fontsize=12)
    axes[1].set_title("Mean Confidence of Retained Sample", fontsize=12)
    for ax in axes:
        ax.set_xlabel("Minimum confidence", fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].set_ylabel("Coverage (%)", fontsize=12)
    axes[1].set_ylabel("Mean confidence", fontsize=12)
    for ax in axes:
        ax.legend(title="Dimension", frameon=False, fontsize=12, title_fontsize=12)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def figure_cross_dimensional_heatmaps(cross_df: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot normalized cross-dimensional relationships as heatmaps."""
    set_publication_style()
    pairs = ["oim_framing × temporal_orientation", "oim_framing × narrative_specificity", "theme × oim_framing"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    if cross_df is None or "pair" not in cross_df.columns:
        for ax in axes:
            ax.text(0.5, 0.5, "Cross-tabulation unavailable", ha="center", va="center", fontsize=12)
            ax.set_axis_off()
        plt.tight_layout()
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.show()
        return output_path

    for ax, pair in zip(axes, pairs):
        subset = cross_df.loc[cross_df["pair"] == pair].copy()
        if subset.empty:
            ax.text(0.5, 0.5, "No observations", ha="center", va="center", fontsize=12)
            ax.set_axis_off()
            continue
        heat = subset.pivot(index="row_category", columns="column_category", values="row_pct").fillna(0)
        sns.heatmap(heat, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "Row %"}, ax=ax)
        ax.set_title(pair, fontsize=12)
        ax.set_xlabel(subset["column_variable"].iloc[0].replace("_", " ").title(), fontsize=12)
        ax.set_ylabel(subset["row_variable"].iloc[0].replace("_", " ").title(), fontsize=12)
        ax.tick_params(axis="both", labelsize=12)

    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def figure_oim_joint_space(frame: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot P(Assertive) versus P(Specific), colored by temporal orientation."""
    set_publication_style()
    prob_assertive = "prob_oim_framing_assertive"
    prob_specific = "prob_narrative_specificity_specific"
    if prob_assertive not in frame or prob_specific not in frame:
        raise ValueError("Required OIM probability columns are missing")
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.scatterplot(data=frame, x=prob_assertive, y=prob_specific, hue="pred_temporal_orientation", alpha=0.72, s=45, ax=ax)
    ax.set_title("Empirical OIM Strategic Space", fontsize=12)
    ax.set_xlabel("P(Assertive)", fontsize=12)
    ax.set_ylabel("P(Specific)", fontsize=12)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(title="Temporal orientation", frameon=False, fontsize=12, title_fontsize=12)
    ax.grid(linestyle="--", alpha=0.3)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path
