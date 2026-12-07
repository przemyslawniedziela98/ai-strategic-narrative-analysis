from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class PipelineConfig:
    """Configuration for preprocessing pipeline execution.

    Attributes:
        root: Project root directory.
        metadata_path: Path to metadata JSON file.
        outputs_dir: Root directory for generated outputs.
        overwrite: Whether to overwrite cached document payloads.
        max_pages: Max pages per document. None means all pages.
        enable_tables: Whether table extraction is enabled.
        margin_ratio: Margin share used for header/footer detection.
        repeat_min_frac: Fraction of pages required to mark margin text as repeated.
        full_width_ratio: Width threshold for full-width reading-order split.
        min_paragraph_words: Minimum words to keep a paragraph.
        n_jobs: Number of workers for parallel processing.
    """

    root: Path
    metadata_path: Path
    outputs_dir: Path
    overwrite: bool = False
    max_pages: int | None = None
    enable_tables: bool = True
    margin_ratio: float = 0.07
    repeat_min_frac: float = 0.2
    full_width_ratio: float = 0.65
    min_paragraph_words: int = 3
    n_jobs: int = 4

    @property
    def docs_dir(self) -> Path:
        """Return the cache directory for per-document payloads."""
        return self.outputs_dir / "docs"
