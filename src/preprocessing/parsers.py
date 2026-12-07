from __future__ import annotations

from collections import Counter
from typing import Any

import fitz

from .utils.text_utils import BULLET_RE, PAGE_NUM_RE, TERMINALS, finish_element, norm_key, normalize_text


class LayoutAwareParser:
    """Parse PDF pages with layout-aware reading order.

    Methods implement paragraph extraction, table extraction, reading-order
    reconstruction, heading detection and section-aware structure building.
    """

    def __init__(self, full_width_ratio: float, margin_ratio: float, repeat_min_frac: float, min_paragraph_words: int) -> None:
        """Initialize parser.

        Args:
            full_width_ratio: Width share threshold for full-width blocks.
            margin_ratio: Top or bottom page share considered margin.
            repeat_min_frac: Fraction of pages required to mark repeated margin text.
            min_paragraph_words: Minimum words to keep a paragraph.
        """
        self.full_width_ratio = full_width_ratio
        self.margin_ratio = margin_ratio
        self.repeat_min_frac = repeat_min_frac
        self.min_paragraph_words = min_paragraph_words

    def extract_page_elements(self, page: fitz.Page, page_no: int) -> tuple[list[dict[str, Any]], float, float]:
        """Extract text elements from one page.

        Args:
            page: PyMuPDF page object.
            page_no: 1-based page number.

        Returns:
            Tuple of extracted elements, page width and page height.
        """
        data = page.get_text("dict")
        width, height = page.rect.width, page.rect.height
        elements: list[dict[str, Any]] = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            current = None
            prev_bottom = None
            for line in block.get("lines", []):
                spans = [span for span in line.get("spans", []) if span["text"].strip()]
                if not spans:
                    continue
                line_text = "".join(span["text"] for span in line["spans"]).strip()
                if not line_text:
                    continue
                x0, y0, x1, y1 = line["bbox"]
                line_height = max(y1 - y0, 1.0)
                gap = (y0 - prev_bottom) if prev_bottom is not None else 0.0
                if current is None or gap > 0.5 * line_height or BULLET_RE.match(line_text):
                    if current is not None:
                        elements.append(finish_element(current))
                    current = {
                        "page": page_no,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "lines": [line_text],
                        "sizes": Counter(),
                        "bold": 0,
                        "chars": 0,
                    }
                else:
                    current["lines"].append(line_text)
                    current["x0"], current["y0"] = min(current["x0"], x0), min(current["y0"], y0)
                    current["x1"], current["y1"] = max(current["x1"], x1), max(current["y1"], y1)
                for span in spans:
                    n_chars = len(span["text"].strip())
                    current["sizes"][round(span["size"], 1)] += n_chars
                    current["chars"] += n_chars
                    if (span["flags"] & 16) or "bold" in span["font"].lower():
                        current["bold"] += n_chars
                prev_bottom = y1
            if current is not None:
                elements.append(finish_element(current))
        return [element for element in elements if element["text"]], width, height

    def extract_tables(self, page: fitz.Page, page_no: int, enable_tables: bool) -> list[dict[str, Any]]:
        """Extract tables as structured row matrices.

        Args:
            page: PyMuPDF page object.
            page_no: 1-based page number.
            enable_tables: Table extraction toggle.

        Returns:
            Table elements list.
        """
        if not enable_tables:
            return []
        try:
            found = page.find_tables()
        except Exception:
            return []
        output: list[dict[str, Any]] = []
        for table in found.tables:
            try:
                rows = table.extract()
            except Exception:
                continue
            cleaned_rows = [[normalize_text(cell or "").replace("|", "/") for cell in row] for row in rows]
            cleaned_rows = [row for row in cleaned_rows if any(row)]
            if len(cleaned_rows) < 2 or max(len(row) for row in cleaned_rows) < 2:
                continue
            x0, y0, x1, y1 = table.bbox
            output.append({
                "kind": "table",
                "page": page_no,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "rows": cleaned_rows,
                "text": "",
            })
        return output

    @staticmethod
    def inside(element: dict[str, Any], table: dict[str, Any]) -> bool:
        """Check whether text element center is inside table bbox.

        Args:
            element: Text element dictionary.
            table: Table element dictionary.

        Returns:
            True when inside table bounds.
        """
        cx = (element["x0"] + element["x1"]) / 2
        cy = (element["y0"] + element["y1"]) / 2
        return table["x0"] - 2 <= cx <= table["x1"] + 2 and table["y0"] - 2 <= cy <= table["y1"] + 2

    @staticmethod
    def table_to_markdown(rows: list[list[str]], max_rows: int = 300) -> str:
        """Convert table rows to markdown format.

        Args:
            rows: Two-dimensional row matrix.
            max_rows: Maximum rows to include.

        Returns:
            Markdown table string.
        """
        selected = rows[:max_rows]
        width = max(len(row) for row in selected)
        padded = [row + [""] * (width - len(row)) for row in selected]
        header = "| " + " | ".join(padded[0]) + " |"
        sep = "| " + " | ".join(["---"] * width) + " |"
        body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
        return "\n".join([header, sep] + body)

    @staticmethod
    def order_columns(items: list[dict[str, Any]], page_width: float) -> list[dict[str, Any]]:
        """Order blocks within detected columns.

        Args:
            items: Blocks in one page band.
            page_width: Page width.

        Returns:
            Ordered blocks.
        """
        tolerance = 0.08 * page_width
        columns: list[dict[str, Any]] = []
        for block in sorted(items, key=lambda x: x["x0"]):
            for col in columns:
                if abs(block["x0"] - col["x0"]) <= tolerance:
                    col["items"].append(block)
                    col["x1"] = max(col["x1"], block["x1"])
                    break
            else:
                columns.append({"x0": block["x0"], "x1": block["x1"], "items": [block]})
        columns.sort(key=lambda col: col["x0"])
        clean = all(columns[i]["x1"] <= columns[i + 1]["x0"] + 0.03 * page_width for i in range(len(columns) - 1))
        if len(columns) < 2 or not clean:
            return sorted(items, key=lambda x: (x["y0"], x["x0"]))
        ordered: list[dict[str, Any]] = []
        for col in columns:
            ordered.extend(sorted(col["items"], key=lambda x: x["y0"]))
        return ordered

    def order_elements(self, elements: list[dict[str, Any]], page_width: float) -> list[dict[str, Any]]:
        """Create final reading order for one page.

        Args:
            elements: Page elements.
            page_width: Page width.

        Returns:
            Ordered list.
        """
        ordered = []
        band: list[dict[str, Any]] = []
        for block in sorted(elements, key=lambda x: (x["y0"], x["x0"])):
            if (block["x1"] - block["x0"]) >= self.full_width_ratio * page_width:
                if band:
                    ordered.extend(self.order_columns(band, page_width))
                    band = []
                ordered.append(block)
            else:
                band.append(block)
        if band:
            ordered.extend(self.order_columns(band, page_width))
        return ordered

    @staticmethod
    def in_margin(element: dict[str, Any], page_height: float, margin_ratio: float) -> bool:
        """Check if element lies in top or bottom margin.

        Args:
            element: Element dictionary.
            page_height: Page height.
            margin_ratio: Margin share.

        Returns:
            True when in margin.
        """
        return element["y1"] <= margin_ratio * page_height or element["y0"] >= (1 - margin_ratio) * page_height

    @staticmethod
    def is_heading(element: dict[str, Any], body_font_size: int) -> bool:
        """Identify heading-like elements.

        Args:
            element: Text element dictionary.
            body_font_size: Estimated body font size.

        Returns:
            True if heading-like.
        """
        text = element["text"]
        n_words = len(text.split())
        if n_words == 0 or n_words > 18 or len(text) > 160 or element["n_lines"] > 3:
            return False
        if text.rstrip().endswith((".", ";", ",")):
            return False
        if not any(char.isalpha() for char in text):
            return False
        big = element["size"] >= body_font_size * 1.15
        bold = element["bold_ratio"] >= 0.8 and element["size"] >= body_font_size * 0.95
        return bool(big or bold)

    def layout_to_reading_order(self, pages: list[list[dict[str, Any]]], sizes: list[tuple[float, float]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Apply de-noising and reading-order reconstruction.

        Args:
            pages: Per-page elements.
            sizes: Per-page (width, height).

        Returns:
            Ordered document elements and parsing statistics.
        """
        counts: Counter[str] = Counter()
        for elements, (_, height) in zip(pages, sizes):
            keys = {norm_key(element["text"]) for element in elements if element["kind"] == "text" and self.in_margin(element, height, self.margin_ratio)}
            counts.update(keys)
        threshold = max(3, int(self.repeat_min_frac * len(pages)))
        repeated = {key for key, cnt in counts.items() if cnt >= threshold}

        removed = 0
        cleaned_pages: list[list[dict[str, Any]]] = []
        for elements, (_, height) in zip(pages, sizes):
            keep = []
            for element in elements:
                if element["kind"] == "text" and self.in_margin(element, height, self.margin_ratio):
                    if norm_key(element["text"]) in repeated or PAGE_NUM_RE.fullmatch(element["text"]):
                        removed += 1
                        continue
                keep.append(element)
            cleaned_pages.append(keep)

        size_counter: Counter[int] = Counter()
        for elements in cleaned_pages:
            for element in elements:
                if element["kind"] == "text":
                    size_counter[round(element["size"])] += element["chars"]
        body_font_size = max(size_counter, key=size_counter.get) if size_counter else 10

        heading_sizes: Counter[int] = Counter()
        for elements in cleaned_pages:
            for element in elements:
                if element["kind"] == "text":
                    element["is_heading"] = self.is_heading(element, body_font_size)
                    if element["is_heading"]:
                        heading_sizes[round(element["size"])] += 1

        core = sorted([size for size, cnt in heading_sizes.items() if cnt >= 3], reverse=True)
        if not core:
            core = sorted(heading_sizes, reverse=True)[:4]

        for elements in cleaned_pages:
            for element in elements:
                if element["kind"] == "text" and element.get("is_heading"):
                    element["level"] = min(4, 1 + sum(1 for size in core if size > round(element["size"])))

        ordered: list[dict[str, Any]] = []
        for elements, (width, _) in zip(cleaned_pages, sizes):
            ordered.extend(self.order_elements(elements, width))

        stats = {
            "body_font_size": body_font_size,
            "removed_header_footer": removed,
            "n_heading_levels": len(core),
        }
        return ordered, stats

    def build_structure(self, elements: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build section-aware paragraphs and table payloads.

        Args:
            elements: Ordered document elements.

        Returns:
            Tuple of paragraphs and tables.
        """
        stack: list[tuple[int, str]] = []
        paragraphs: list[dict[str, Any]] = []
        tables: list[dict[str, Any]] = []
        state: dict[str, Any] = {"open": None, "last_heading": None}

        def current_path() -> str:
            return " > ".join(title for _, title in stack)

        def flush_open() -> None:
            paragraph = state["open"]
            state["open"] = None
            if paragraph and len(paragraph["text"].split()) >= self.min_paragraph_words:
                paragraph["para_id"] = len(paragraphs)
                paragraph["n_words"] = len(paragraph["text"].split())
                paragraphs.append(paragraph)

        for element in elements:
            if element["kind"] == "table":
                flush_open()
                state["last_heading"] = None
                tables.append({
                    "table_id": len(tables),
                    "page": element["page"],
                    "section_path": current_path(),
                    "n_rows": len(element["rows"]),
                    "n_cols": max(len(row) for row in element["rows"]),
                    "markdown": self.table_to_markdown(element["rows"]),
                })
                continue

            if element.get("is_heading"):
                flush_open()
                level = element["level"]
                last_heading = state["last_heading"]
                if (
                    last_heading
                    and stack
                    and last_heading["page"] == element["page"]
                    and last_heading["level"] == level
                    and 0 <= element["y0"] - last_heading["y1"] < 1.5 * (element["y1"] - element["y0"])
                ):
                    stack[-1] = (level, (stack[-1][1] + " " + element["text"])[:160])
                else:
                    while stack and stack[-1][0] >= level:
                        stack.pop()
                    stack.append((level, element["text"][:160]))
                state["last_heading"] = {"page": element["page"], "level": level, "y1": element["y1"]}
                continue

            state["last_heading"] = None
            open_paragraph = state["open"]
            continues = (
                open_paragraph is not None
                and not open_paragraph["text"].rstrip().endswith(TERMINALS)
                and element["text"][:1].islower()
                and element["page"] - open_paragraph["page_end"] <= 1
            )
            if continues:
                open_paragraph["text"] = (open_paragraph["text"] + " " + element["text"]).strip()
                open_paragraph["page_end"] = element["page"]
            else:
                flush_open()
                state["open"] = {
                    "page_start": element["page"],
                    "page_end": element["page"],
                    "section_path": current_path(),
                    "section_level": len(stack),
                    "text": element["text"],
                }

        flush_open()
        return paragraphs, tables
