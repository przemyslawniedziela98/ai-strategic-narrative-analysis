from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DocumentMeta:
    """Metadata row representing one source PDF.

    Attributes:
        doc_id: Stable document identifier derived from path.
        path: Relative path to the source PDF.
        company: Company name.
        year: Reporting year.
        category: Sector category from metadata.
        abs_path: Absolute path to the source PDF.
        exists: Whether the file exists on disk.
    """

    doc_id: str
    path: str
    company: str
    year: int
    category: str
    abs_path: str
    exists: bool


@dataclass(slots=True)
class DocumentRunResult:
    """Processing status for one document.

    Attributes:
        doc_id: Stable document identifier.
        path: Relative path to the source PDF.
        company: Company name.
        year: Reporting year.
        category: Sector category.
        status: Processing status.
        error: Error message for failed runs.
        seconds: Processing time in seconds.
        n_pages: Total pages in source PDF.
        n_paragraphs: Extracted paragraph count.
        n_sentences: Extracted sentence count.
        n_tables: Extracted table count.
    """

    doc_id: str
    path: str
    company: str
    year: int
    category: str
    status: str
    error: str = ""
    seconds: float = 0.0
    n_pages: int = 0
    n_paragraphs: int = 0
    n_sentences: int = 0
    n_tables: int = 0
