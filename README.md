# AI Strategic Narrative Analysis (2019–2026)

Computational textual analysis of AI discourse in STOXX Europe 600 Food & Beverage annual corporate disclosures.

## Pipeline

1. **Preprocessing**: layout-aware PDF parsing and sentence anchoring.
2. **Identification**: AI discourse detection and semantic verification.
3. **Zero-shot NLI classification**: sentence-level thematic, temporal, specificity, and OIM framing classification.
3A. **Knowledge distillation**: GPT API codebook labeling followed by local BERT/DeBERTa student classifiers.
4. **EDA**: AI exposure trends and narrative deep dives.

## Main notebooks

- `ai_pdf_preprocessing.ipynb`
- `ai_identification_pdf_analysis.ipynb`
- `zero_shot_nli_inference.ipynb`
- `knowledge_distillation.ipynb`
- `ai_eda.ipynb`
- `method_comparison.ipynb`

## Project structure

- `src/preprocessing/` — modular preprocessing pipeline
- `src/identification/` — modular AI identification pipeline
- `src/classification/` — zero-shot NLI model, hypotheses, diagnostics, I/O, and visualization
- `src/knowledge_distillation/` — codebook, GPT teacher labeling, local student training, and diagnostics
- `outputs/` — all generated artifacts

## Run

1. Install dependencies from `requirements.txt`.
2. Set `OPENAI_API_KEY` for the knowledge-distillation notebook.
3. Run notebooks top-to-bottom.
4. Stage III and Stage IIIA cache outputs for resumable execution.

