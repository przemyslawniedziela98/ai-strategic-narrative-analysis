from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ClassificationConfig:
    """Configuration for sentence-level zero-shot NLI classification.

    Attributes:
        input_parquet: Stage II verified-sentence parquet path.
        outputs_dir: Directory for Stage III outputs and caches.
        model_id: HuggingFace NLI checkpoint.
        batch_size: Number of premise-hypothesis pairs per forward pass.
        max_sequence_length: Maximum tokenizer sequence length.
        context_mode: Use only the sentence or prepend section context.
        confidence_threshold: Confidence cutoff for low-confidence flags.
        margin_threshold: Margin cutoff for low-confidence flags.
        force_recompute: Recompute all NLI forward passes when true.
        seed: Random seed for deterministic execution.
    """

    input_parquet: Path = Path("outputs/identification/identified_sentences.parquet")
    outputs_dir: Path = Path("outputs/classification")
    model_id: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    batch_size: int = 16
    max_sequence_length: int = 512
    context_mode: str = "section_and_sentence"
    confidence_threshold: float = 0.60
    margin_threshold: float = 0.10
    force_recompute: bool = False
    seed: int = 42
    cache_filename: str = "zero_shot_nli_cache.parquet"

    def __post_init__(self) -> None:
        self.input_parquet = Path(self.input_parquet)
        self.outputs_dir = Path(self.outputs_dir)
        if self.context_mode not in {"sentence", "section_and_sentence"}:
            raise ValueError("context_mode must be 'sentence' or 'section_and_sentence'")
