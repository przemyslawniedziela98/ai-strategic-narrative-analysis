from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import time
from typing import Any

import fitz
import pandas as pd
from joblib import Parallel, delayed

from .config import PipelineConfig
from .models import DocumentMeta, DocumentRunResult
from .parsers import LayoutAwareParser
from .segmenter import SentenceSegmenter
from .utils.io_utils import read_gzip_json, read_json, write_gzip_json


class PreprocessingPipeline:
    """End-to-end preprocessing pipeline for PDF corpora."""

    def __init__(self, config: PipelineConfig) -> None:
        """Create pipeline instance.

        Args:
            config: Runtime pipeline configuration.
        """
        self.config = config
        self.config.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.config.docs_dir.mkdir(parents=True, exist_ok=True)
        self.parser = LayoutAwareParser(
            full_width_ratio=config.full_width_ratio,
            margin_ratio=config.margin_ratio,
            repeat_min_frac=config.repeat_min_frac,
            min_paragraph_words=config.min_paragraph_words,
        )
        self.segmenter = SentenceSegmenter()

    def load_metadata(self) -> pd.DataFrame:
        """Load and validate metadata file.

        Returns:
            Metadata dataframe with absolute paths and doc identifiers.
        """
        meta = read_json(self.config.metadata_path)
        frame = pd.DataFrame(meta)
        frame["year"] = frame["year"].astype(int)
        frame["doc_id"] = (
            frame["path"].str.replace(r"\.pdf$", "", regex=True, case=False).str.replace("/", "__", regex=False)
        )
        frame["abs_path"] = frame["path"].map(lambda path: self.config.root / path)
        frame["exists"] = frame["abs_path"].map(Path.exists)
        return frame

    def make_records(self, metadata: pd.DataFrame) -> list[DocumentMeta]:
        """Build typed document records from metadata dataframe.

        Args:
            metadata: Metadata dataframe.

        Returns:
            List of typed metadata records.
        """
        records: list[DocumentMeta] = []
        for row in metadata.to_dict("records"):
            records.append(
                DocumentMeta(
                    doc_id=row["doc_id"],
                    path=row["path"],
                    company=row["company"],
                    year=int(row["year"]),
                    category=row["category"],
                    abs_path=str(row["abs_path"]),
                    exists=bool(row["exists"]),
                )
            )
        return records

    def _base_meta(self, record: DocumentMeta) -> dict[str, Any]:
        """Build base metadata dictionary.

        Args:
            record: Document metadata record.

        Returns:
            Base dictionary used in outputs.
        """
        return {
            "doc_id": record.doc_id,
            "path": record.path,
            "company": record.company,
            "year": int(record.year),
            "category": record.category,
        }

    def process_document(self, record: DocumentMeta) -> DocumentRunResult:
        """Run preprocessing for one document.

        Args:
            record: Document metadata record.

        Returns:
            Per-document processing status.
        """
        start = time()
        out_path = self.config.docs_dir / f"{record.doc_id}.json.gz"
        base = self._base_meta(record)
        pdf_path = Path(record.abs_path)

        if not pdf_path.exists():
            return DocumentRunResult(**base, status="missing")

        if out_path.exists() and not self.config.overwrite:
            return DocumentRunResult(**base, status="cached")

        try:
            pages: list[list[dict[str, Any]]] = []
            sizes: list[tuple[float, float]] = []
            with fitz.open(pdf_path) as document:
                if document.needs_pass:
                    return DocumentRunResult(**base, status="failed", error="RuntimeError: encrypted PDF")
                n_pages = document.page_count
                last_page = n_pages if self.config.max_pages is None else min(n_pages, self.config.max_pages)
                for index in range(last_page):
                    page = document[index]
                    text_elements, width, height = self.parser.extract_page_elements(page, index + 1)
                    table_elements = self.parser.extract_tables(page, index + 1, self.config.enable_tables)
                    text_elements = [
                        element for element in text_elements if not any(self.parser.inside(element, table) for table in table_elements)
                    ]
                    pages.append(text_elements + table_elements)
                    sizes.append((width, height))

            ordered_elements, stats = self.parser.layout_to_reading_order(pages, sizes)
            paragraphs, tables = self.parser.build_structure(ordered_elements)
            sentences = self.segmenter.segment_paragraphs(paragraphs)

            payload = {
                "meta": base,
                "n_pages": n_pages,
                "n_pages_processed": last_page,
                "stats": stats,
                "paragraphs": paragraphs,
                "sentences": sentences,
                "tables": tables,
            }
            write_gzip_json(out_path, payload)

            status = "ok" if paragraphs else "no_text"
            return DocumentRunResult(
                **base,
                status=status,
                seconds=round(time() - start, 1),
                n_pages=n_pages,
                n_paragraphs=len(paragraphs),
                n_sentences=len(sentences),
                n_tables=len(tables),
            )
        except Exception as exc:
            return DocumentRunResult(
                **base,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                seconds=round(time() - start, 1),
            )

    def process_all(self, records: list[DocumentMeta]) -> pd.DataFrame:
        """Run preprocessing over all records in parallel.

        Args:
            records: Document metadata records.

        Returns:
            Run status dataframe.
        """
        generator = Parallel(n_jobs=self.config.n_jobs, return_as="generator")(
            delayed(self.process_document)(record) for record in records
        )
        results = [asdict(item) for item in generator]
        return pd.DataFrame(results)

    def consolidate(self, records: list[DocumentMeta]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Merge per-document payloads into corpus-level output tables.

        Args:
            records: Document metadata records.

        Returns:
            Paragraphs, sentences, tables and summary dataframes.
        """
        meta_cols = ["doc_id", "path", "company", "year", "category"]

        def front(frame: pd.DataFrame) -> pd.DataFrame:
            return frame[meta_cols + [col for col in frame.columns if col not in meta_cols]]

        paragraph_frames: list[pd.DataFrame] = []
        sentence_frames: list[pd.DataFrame] = []
        table_frames: list[pd.DataFrame] = []
        summary_rows: list[dict[str, Any]] = []

        for record in records:
            base = self._base_meta(record)
            doc_path = self.config.docs_dir / f"{record.doc_id}.json.gz"
            if not doc_path.exists():
                summary_rows.append({**base, "status": "missing_or_failed"})
                continue

            payload = read_gzip_json(doc_path)
            paragraphs = pd.DataFrame(payload["paragraphs"])
            sentences = pd.DataFrame(payload["sentences"])
            tables = pd.DataFrame(payload["tables"])

            if len(paragraphs):
                sentences = sentences.merge(paragraphs[["para_id", "page_start", "section_path"]], on="para_id", how="left")
                paragraph_frames.append(paragraphs.assign(**base))
                sentence_frames.append(sentences.assign(**base))

            if len(tables):
                table_frames.append(tables.assign(**base))

            summary_rows.append(
                {
                    **base,
                    "status": "ok" if len(paragraphs) else "no_text",
                    "n_pages": payload["n_pages"],
                    "n_paragraphs": len(paragraphs),
                    "n_sentences": len(sentences),
                    "n_tables": len(tables),
                    "n_words": int(paragraphs["n_words"].sum()) if len(paragraphs) else 0,
                    **payload["stats"],
                }
            )

        df_paragraphs = front(pd.concat(paragraph_frames, ignore_index=True)) if paragraph_frames else pd.DataFrame()
        df_sentences = front(pd.concat(sentence_frames, ignore_index=True)) if sentence_frames else pd.DataFrame()
        df_tables = front(pd.concat(table_frames, ignore_index=True)) if table_frames else pd.DataFrame()
        df_summary = pd.DataFrame(summary_rows)

        return df_paragraphs, df_sentences, df_tables, df_summary

    def save_outputs(
        self,
        paragraphs: pd.DataFrame,
        sentences: pd.DataFrame,
        tables: pd.DataFrame,
        summary: pd.DataFrame,
        run_stats: pd.DataFrame | None = None,
    ) -> None:
        """Persist consolidated outputs to outputs directory.

        Args:
            paragraphs: Paragraph dataframe.
            sentences: Sentence dataframe.
            tables: Tables dataframe.
            summary: Document summary dataframe.
            run_stats: Optional end-of-run document and sentence statistics.
        """
        paragraphs.to_parquet(self.config.outputs_dir / "paragraphs.parquet", index=False)
        sentences.to_parquet(self.config.outputs_dir / "sentences.parquet", index=False)
        tables.to_parquet(self.config.outputs_dir / "tables.parquet", index=False)
        summary.to_csv(self.config.outputs_dir / "documents_summary.csv", index=False)
        if run_stats is not None:
            run_stats.to_csv(self.config.outputs_dir / "preprocessing_run_statistics.csv", index=False)

    def document_and_sentence_statistics(
        self,
        records: list[DocumentMeta],
        df_run: pd.DataFrame,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build end-of-run statistics for documents and sentences.

        Args:
            records: All metadata records considered by the run.
            df_run: Per-document run status dataframe.
            summary: Consolidated document summary dataframe.

        Returns:
            One-row preprocessing run statistics dataframe.
        """
        total_documents = len(records)
        processed_documents = int((df_run["status"] == "ok").sum())
        cached_documents = int((df_run["status"] == "cached").sum())
        failed_documents = int((df_run["status"] == "failed").sum())
        missing_documents = int((df_run["status"] == "missing").sum())
        no_text_documents = int((df_run["status"] == "no_text").sum())
        available_documents = int((summary["status"] == "ok").sum())

        total_paragraphs = int(summary["n_paragraphs"].fillna(0).sum())
        total_sentences = int(summary["n_sentences"].fillna(0).sum())
        total_tables = int(summary["n_tables"].fillna(0).sum())
        total_words = int(summary["n_words"].fillna(0).sum())

        return pd.DataFrame([{
            "run_status": "override" if self.config.overwrite else "resumable",
            "total_documents": total_documents,
            "processed_documents": processed_documents,
            "cached_documents": cached_documents,
            "available_documents": available_documents,
            "failed_documents": failed_documents,
            "missing_documents": missing_documents,
            "no_text_documents": no_text_documents,
            "total_paragraphs": total_paragraphs,
            "total_sentences": total_sentences,
            "total_tables": total_tables,
            "total_words": total_words,
        }])
