from __future__ import annotations

import re
import unicodedata
from collections import Counter

BULLET_RE = re.compile(r"^(?:[•▪■●◦·–—-]\s+|\(?\d{1,2}[.)]\s+|\(?[a-z][.)]\s+)")
PAGE_NUM_RE = re.compile(r"\W*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\W*", re.IGNORECASE)
TERMINALS = (".", "!", "?", ":", ";", "\u201d", "\u2019")

ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "inc", "ltd", "co", "corp", "vs", "e.g", "i.e",
    "no", "nos", "approx", "fig", "figs", "vol", "st", "jr", "sr", "cf", "al", "ca", "pp",
    "u.s", "u.k", "eur", "usd", "bn", "mn", "sec", "dept", "est", "avg",
}

_BOUNDARY = re.compile(r"([.!?][\x22\x27\u201d\u2019)\]]*)\s+(?=[\x22\x27\u201c\u2018(\[]?[A-Z0-9\u2022])")


def normalize_text(text: str) -> str:
    """Normalize text for downstream parsing.

    Args:
        text: Input text.

    Returns:
        Normalized text.
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\u00ad", "")
    normalized = re.sub(r"\.{4,}", " ", normalized)
    normalized = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def join_lines(lines: list[str]) -> str:
    """Join paragraph lines and repair hyphenation.

    Args:
        lines: List of physical lines.

    Returns:
        One normalized paragraph string.
    """
    output = ""
    for line in lines:
        if not output:
            output = line
        elif len(output) > 1 and output.endswith("-") and output[-2].isalpha() and line[:1].islower():
            output = output[:-1] + line
        else:
            output += " " + line
    return normalize_text(output)


def norm_key(text: str) -> str:
    """Build key for repeated header/footer detection.

    Args:
        text: Input text.

    Returns:
        Normalized key.
    """
    return re.sub(r"\d+", "#", text.lower()).strip()


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Split paragraph text into sentence spans.

    Args:
        text: Paragraph text.

    Returns:
        Character spans for sentence boundaries.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if match.group(1).startswith("."):
            token_match = re.search(r"(\S+)$", text[start:match.start(1)])
            token = re.sub(r"^\W+", "", token_match.group(1).lower()) if token_match else ""
            if token in ABBREV or re.fullmatch(r"[a-z]", token):
                continue
        spans.append((start, match.end(1)))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def finish_element(current: dict[str, object]) -> dict[str, object]:
    """Finalize current text element aggregation.

    Args:
        current: Mutable element aggregation structure.

    Returns:
        Immutable dictionary for one text element.
    """
    size_counter = current["sizes"]
    if not isinstance(size_counter, Counter):
        size = 10.0
    else:
        size = size_counter.most_common(1)[0][0]
    chars = int(current["chars"])
    bold = int(current["bold"])
    return {
        "kind": "text",
        "page": current["page"],
        "x0": current["x0"],
        "y0": current["y0"],
        "x1": current["x1"],
        "y1": current["y1"],
        "text": join_lines(current["lines"]),
        "size": size,
        "chars": chars,
        "bold_ratio": bold / max(chars, 1),
        "n_lines": len(current["lines"]),
    }
