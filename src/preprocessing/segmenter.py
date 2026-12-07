from __future__ import annotations

from typing import Any

from .utils.text_utils import split_sentences


class SentenceSegmenter:
    """Sentence segmentation anchored to paragraph character spans."""

    def segment_paragraphs(self, paragraphs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert paragraph list into sentence records.

        Args:
            paragraphs: Parsed paragraph dictionaries.

        Returns:
            Sentence dictionaries with paragraph anchors.
        """
        sentences: list[dict[str, Any]] = []
        for paragraph in paragraphs:
            spans = split_sentences(paragraph["text"])
            for idx, (start, end) in enumerate(spans):
                sentence = paragraph["text"][start:end].strip()
                if not sentence:
                    continue
                sentences.append(
                    {
                        "sent_id": len(sentences),
                        "para_id": paragraph["para_id"],
                        "sent_idx": idx,
                        "char_start": start,
                        "char_end": end,
                        "sentence": sentence,
                        "n_words": len(sentence.split()),
                    }
                )
        return sentences
