from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class IdentificationConfig:
    """Configuration for identification stage.

    Attributes:
        sentences_path: Path to sentence-level preprocessed data.
        outputs_dir: Directory for identification outputs.
        min_sentence_words: Minimum number of words for sentence eligibility.
        overwrite: Reprocess cached identified sentence data when True.
    """

    sentences_path: Path
    outputs_dir: Path
    min_sentence_words: int = 4
    overwrite: bool = False
