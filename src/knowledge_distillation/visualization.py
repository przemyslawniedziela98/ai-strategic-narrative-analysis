from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def set_publication_style() -> None:
    """Apply consistent publication-ready matplotlib defaults."""
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
    })


def plot_teacher_distribution(teacher_distribution: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot GPT teacher label shares by dimension."""
    set_publication_style()
    dimensions = teacher_distribution["dimension"].dropna().unique()
    fig, axes = plt.subplots(len(dimensions), 1, figsize=(10, 3.5 * len(dimensions)), squeeze=False)
    for ax, dimension in zip(axes[:, 0], dimensions):
        subset = teacher_distribution.loc[teacher_distribution["dimension"] == dimension]
        bars = ax.barh(subset["teacher_label"], subset["share_pct"], color="#4C78A8")
        ax.set_title(str(dimension).replace("_", " ").title(), fontsize=12)
        ax.set_xlabel("Share (%)", fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        for bar, share in zip(bars, subset["share_pct"]):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{share:.1f}%", va="center", fontsize=12)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def plot_confusion_matrices(confusion_stats: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot normalized confusion matrices by dimension."""
    set_publication_style()
    dimensions = confusion_stats["dimension"].dropna().unique()
    fig, axes = plt.subplots(len(dimensions), 1, figsize=(9, 5.5 * len(dimensions)), squeeze=False)
    for ax, dimension in zip(axes[:, 0], dimensions):
        subset = confusion_stats.loc[confusion_stats["dimension"] == dimension]
        matrix = subset.pivot(index="true_label", columns="predicted_label", values="normalized_pct").fillna(0)
        sns.heatmap(matrix, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "Row %"}, ax=ax)
        ax.set_title(f"{dimension.replace('_', ' ').title()} — Confusion Matrix", fontsize=12)
        ax.set_xlabel("Predicted label", fontsize=12)
        ax.set_ylabel("True teacher label", fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def plot_reliability_diagrams(reliability: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot observed accuracy versus mean confidence by dimension."""
    set_publication_style()
    dimensions = reliability["dimension"].dropna().unique()
    fig, axes = plt.subplots(len(dimensions), 1, figsize=(8, 4.2 * len(dimensions)), squeeze=False)
    for ax, dimension in zip(axes[:, 0], dimensions):
        subset = reliability.loc[reliability["dimension"] == dimension]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Perfect calibration")
        ax.plot(subset["mean_confidence"], subset["accuracy"], marker="o", linewidth=2, color="#1F4E79")
        ax.set_title(dimension.replace("_", " ").title(), fontsize=12)
        ax.set_xlabel("Mean confidence", fontsize=12)
        ax.set_ylabel("Observed accuracy", fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(linestyle="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path


def plot_student_metric_comparison(student_metrics: pd.DataFrame, output_path: Path | None = None) -> Path | None:
    """Plot held-out accuracy, balanced accuracy and macro-F1."""
    set_publication_style()
    metrics = student_metrics.melt(
        id_vars="dimension",
        value_vars=["accuracy", "balanced_accuracy", "macro_f1"],
        var_name="metric",
        value_name="value",
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=metrics, x="dimension", y="value", hue="metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Dimension", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Local Student Held-Out Performance", fontsize=12)
    ax.tick_params(axis="x", labelrotation=25, labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.legend(title="Metric", frameon=False, fontsize=12, title_fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    return output_path
