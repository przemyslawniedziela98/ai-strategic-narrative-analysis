from .config import KnowledgeDistillationConfig
from .codebook import Codebook
from .llm_labeler import GPTCodebookLabeler
from .trainer import DistillationTrainer
from .io import load_distillation_input, merge_teacher_labels, save_codebook, save_knowledge_distillation_outputs
from .diagnostics import (
    build_teacher_agreement_table,
    build_teacher_distribution,
    build_bootstrap_metrics,
    build_calibration_summary,
    build_confusion_matrix_stats,
    build_error_audit,
    build_reliability_table,
)
from .visualization import (
    plot_confusion_matrices,
    plot_reliability_diagrams,
    plot_student_metric_comparison,
    plot_teacher_distribution,
)

__all__ = [
    "KnowledgeDistillationConfig",
    "Codebook",
    "GPTCodebookLabeler",
    "DistillationTrainer",
    "load_distillation_input",
    "merge_teacher_labels",
    "save_codebook",
    "save_knowledge_distillation_outputs",
    "build_teacher_agreement_table",
    "build_teacher_distribution",
    "build_bootstrap_metrics",
    "build_calibration_summary",
    "build_confusion_matrix_stats",
    "build_error_audit",
    "build_reliability_table",
    "plot_confusion_matrices",
    "plot_reliability_diagrams",
    "plot_student_metric_comparison",
    "plot_teacher_distribution",
]
