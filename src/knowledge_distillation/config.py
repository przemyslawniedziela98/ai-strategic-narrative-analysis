from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class KnowledgeDistillationConfig:
    """Configuration for GPT codebook labeling and local classifier distillation.

    Attributes:
        input_parquet: Stage III or Stage II sentence-level parquet path.
        outputs_dir: Directory for labels, splits, models, metrics and caches.
        gpt_model: OpenAI chat-completion model used as the teacher.
        api_key_env: Environment variable containing the OpenAI API key.
        student_model: HuggingFace sequence-classification checkpoint.
        text_column: Primary disclosure text column.
        max_text_length: Maximum tokenized sequence length.
        batch_size: LLM and local model batch size.
        train_epochs: Number of student fine-tuning epochs.
        learning_rate: Student optimizer learning rate.
        random_seed: Seed for deterministic splitting and training.
        train_fraction: Stratified training fraction.
        test_fraction: Stratified test fraction.
        force_label_recompute: Recompute teacher labels instead of cache reuse.
        force_train_recompute: Retrain local student models instead of reuse.
    """

    input_parquet: Path = Path("outputs/classification/zero_shot_nli_classified.parquet")
    outputs_dir: Path = Path("outputs/knowledge_distillation")
    gpt_model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    student_model: str = "distilbert/distilbert-base-uncased"
    text_column: str = "sentence_text"
    max_text_length: int = 384
    batch_size: int = 16
    train_epochs: int = 5
    learning_rate: float = 2e-5
    random_seed: int = 42
    train_fraction: float = 0.70
    test_fraction: float = 0.15
    force_label_recompute: bool = False
    force_train_recompute: bool = False

    def __post_init__(self) -> None:
        self.input_parquet = Path(self.input_parquet)
        self.outputs_dir = Path(self.outputs_dir)
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be between zero and one")
        if not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be between zero and one")
        if self.train_fraction + self.test_fraction >= 1:
            raise ValueError("train_fraction plus test_fraction must be below one")
