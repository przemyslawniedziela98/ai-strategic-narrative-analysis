from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import KnowledgeDistillationConfig


class TextClassificationDataset(Dataset):
    """PyTorch dataset for one distilled classification dimension."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {encoded_name: tensor.squeeze(0) for encoded_name, tensor in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


class DistillationTrainer:
    """Train and evaluate reproducible local students from GPT teacher labels."""

    def __init__(self, config: KnowledgeDistillationConfig) -> None:
        self.config = config
        np.random.seed(config.random_seed)
        torch.manual_seed(config.random_seed)
        self.device = self._resolve_device()
        self.config.outputs_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _split(self, frame: pd.DataFrame, label_column: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create train, validation and test splits with stratification."""
        class_counts = frame[label_column].value_counts()
        if len(class_counts) < 2:
            raise ValueError(f"Need at least two classes for stratified splitting: {label_column}")
        if int(class_counts.min()) < 3:
            raise ValueError(
                f"Insufficient examples per class for stratified train/validation/test splitting: {class_counts.to_dict()}"
            )

        temp_fraction = 1.0 - self.config.train_fraction
        train, temp = train_test_split(
            frame,
            train_size=self.config.train_fraction,
            random_state=self.config.random_seed,
            stratify=frame[label_column],
        )
        relative_test = self.config.test_fraction / temp_fraction
        validation, test = train_test_split(
            temp,
            test_size=relative_test,
            random_state=self.config.random_seed,
            stratify=temp[label_column],
        )
        return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)

    def train_dimension(
        self,
        frame: pd.DataFrame,
        dimension: str,
        labels: tuple[str, ...],
    ) -> dict:
        """Fine-tune one local sequence classifier for a dimension.

        Args:
            frame: Teacher-labeled sentence dataframe.
            dimension: Target dimension name.
            labels: Ordered allowed label names.

        Returns:
            Dictionary with metrics and model paths.
        """
        clean = frame.copy()
        clean = clean.loc[clean[dimension].notna()].copy()
        text_column = self.config.text_column if self.config.text_column in clean.columns else (
            "sentence_text" if "sentence_text" in clean.columns else "sentence"
        )
        clean = clean.loc[clean[text_column].astype(str).str.strip().str.len() > 0].copy()

        if clean[dimension].nunique() < 2:
            raise ValueError(f"Dimension {dimension} has fewer than two observed classes")

        train, validation, test = self._split(clean, dimension)
        label_to_id = {label: index for index, label in enumerate(labels)}
        id_to_label = {str(index): label for label, index in label_to_id.items()}

        try:
            tokenizer = AutoTokenizer.from_pretrained(self.config.student_model, use_fast=True)
        except Exception:
            fallback_model = "distilbert/distilbert-base-uncased"
            tokenizer = AutoTokenizer.from_pretrained(fallback_model, use_fast=True)
            self.config.student_model = fallback_model

        model_dir = self.config.outputs_dir / "models" / dimension

        if model_dir.exists() and not self.config.force_train_recompute:
            model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            model.to(self.device)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                self.config.student_model,
                num_labels=len(labels),
                label2id=label_to_id,
                id2label=id_to_label,
            )
            model.to(self.device)

            train_dataset = TextClassificationDataset(
                train[text_column].astype(str).tolist(),
                [label_to_id[value] for value in train[dimension]],
                tokenizer,
                self.config.max_text_length,
            )
            validation_dataset = TextClassificationDataset(
                validation[text_column].astype(str).tolist(),
                [label_to_id[value] for value in validation[dimension]],
                tokenizer,
                self.config.max_text_length,
            )

            train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
            validation_loader = DataLoader(validation_dataset, batch_size=self.config.batch_size)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)

            model.train()
            for epoch in range(self.config.train_epochs):
                epoch_loss = 0.0
                for batch in tqdm(train_loader, desc=f"{dimension} epoch {epoch + 1}", leave=False):
                    batch = {key: value.to(self.device) for key, value in batch.items()}
                    optimizer.zero_grad()
                    outputs = model(**batch)
                    outputs.loss.backward()
                    optimizer.step()
                    epoch_loss += float(outputs.loss.detach().cpu())

                model.eval()
                validation_loss = 0.0
                with torch.no_grad():
                    for batch in validation_loader:
                        batch = {key: value.to(self.device) for key, value in batch.items()}
                        outputs = model(**batch)
                        validation_loss += float(outputs.loss.detach().cpu())
                model.train()

            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

        test_dataset = TextClassificationDataset(
            test[text_column].astype(str).tolist(),
            [label_to_id[value] for value in test[dimension]],
            tokenizer,
            self.config.max_text_length,
        )
        test_loader = DataLoader(test_dataset, batch_size=self.config.batch_size)

        model.eval()
        predictions: list[int] = []
        probabilities: list[list[float]] = []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Evaluating {dimension}", leave=False):
                batch.pop("labels")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                logits = model(**batch).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                probabilities.extend(probs.tolist())
                predictions.extend(logits.argmax(dim=-1).detach().cpu().numpy().tolist())

        y_true = [label_to_id[value] for value in test[dimension]]
        report = classification_report(
            y_true,
            predictions,
            labels=list(range(len(labels))),
            target_names=list(labels),
            output_dict=True,
            zero_division=0,
        )

        metadata_columns = [column for column in ["teacher_key", "doc_id", "company", "year", "category", "section_path"] if column in test.columns]
        test_output = test[[text_column, dimension] + metadata_columns].copy()
        test_output["predicted_id"] = predictions
        test_output["predicted_label"] = [labels[index] for index in predictions]
        test_output["true_label"] = [labels[index] for index in y_true]
        for index, label in enumerate(labels):
            test_output[f"prob_{label}"] = [row[index] for row in probabilities]

        test_output.to_csv(self.config.outputs_dir / f"test_predictions_{dimension}.csv", index=False)

        metrics = {
            "dimension": dimension,
            "n_train": len(train),
            "n_validation": len(validation),
            "n_test": len(test),
            "accuracy": accuracy_score(y_true, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
            "macro_f1": f1_score(y_true, predictions, average="macro", zero_division=0),
            "model_dir": str(model_dir),
        }
        return {"metrics": metrics, "report": pd.DataFrame(report).T, "predictions": test_output}
