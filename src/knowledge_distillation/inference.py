"""Apply locally saved student models to the existing NLI sentence snapshot.

These are descriptive full-snapshot predictions, not held-out evaluation results.
Run with ``python -m src.knowledge_distillation.inference`` from the project root.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classification.hypotheses import DIMENSION_LABELS


def predict_snapshot(input_path: Path, model_root: Path, output_path: Path, *,
                     batch_size: int = 16, max_length: int = 384,
                     device: str | None = None) -> pd.DataFrame:
    """Predict all four dimensions for every row of the saved NLI input snapshot."""
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    source = pd.read_parquet(input_path)
    columns = ['doc_id', 'sentence_id', 'sentence_text', 'company', 'year', 'category']
    missing = set(columns) - set(source.columns)
    if missing:
        raise ValueError(f"Input snapshot missing columns: {sorted(missing)}")
    if source.empty or source[['doc_id', 'sentence_id']].isna().any().any():
        raise ValueError('Input snapshot is empty or has missing sentence identifiers')
    if source.duplicated(['doc_id', 'sentence_id']).any():
        raise ValueError('Input snapshot has duplicate document/sentence keys')
    if source['sentence_text'].isna().any() or source['sentence_text'].astype(str).str.strip().eq('').any():
        raise ValueError('Input snapshot has empty sentence text')
    result = source[columns].copy().reset_index(drop=True)
    for column in ['subsector', 'section_path']:
        if column in source:
            result[column] = source[column].reset_index(drop=True)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Predicting {len(result):,} sentences using {device}', flush=True)
    texts = result['sentence_text'].astype(str).tolist()
    for dimension, expected_labels in DIMENSION_LABELS.items():
        model_dir = model_root / dimension
        if not model_dir.is_dir():
            raise FileNotFoundError(f'Missing trained student: {model_dir}')
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        if len(labels) != len(expected_labels) or set(labels) != set(expected_labels):
            raise ValueError(f'Unexpected labels in {model_dir}: {labels}')
        model.to(device).eval()
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                    max_length=max_length, return_tensors='pt')
                encoded = {key: value.to(device) for key, value in encoded.items()}
                probs = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
                batches.append(probs)
        probabilities = np.concatenate(batches, axis=0)
        if (probabilities.shape != (len(result), len(labels)) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError(f'Invalid student probabilities for {dimension}')
        indices = probabilities.argmax(axis=1)
        result[f'pred_{dimension}'] = [labels[i] for i in indices]
        result[f'conf_{dimension}'] = probabilities.max(axis=1)
        for i, label in enumerate(labels):
            result[f'prob_{dimension}__{label}'] = probabilities[:, i]
        print(f'  {dimension}: {len(probabilities):,} predictions', flush=True)
        del model
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    print(f'Saved {len(result):,} complete student predictions to {output_path}', flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('outputs/classification/zero_shot_nli_classified.parquet'))
    parser.add_argument('--models', type=Path, default=Path('outputs/knowledge_distillation/models'))
    parser.add_argument('--output', type=Path, default=Path('outputs/knowledge_distillation/full_snapshot_predictions.parquet'))
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default=None)
    args = parser.parse_args()
    predict_snapshot(args.input, args.models, args.output, batch_size=args.batch_size, device=args.device)


if __name__ == '__main__':
    main()