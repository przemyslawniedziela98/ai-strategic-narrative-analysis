# AI Strategic Narrative Analysis (2019–2026)

Computational textual analysis of AI discourse in STOXX Europe 600 Food & Beverage annual corporate disclosures.

## Pipeline

1. **Preprocessing**: layout-aware PDF parsing and sentence anchoring.
2. **Identification**: AI discourse detection and semantic verification.
3. **Zero-shot NLI classification**: sentence-level thematic, temporal, specificity, and OIM framing classification.
4. **EDA**: AI exposure trends and narrative deep dives.

## Main notebooks

- `ai_pdf_preprocessing.ipynb`
- `ai_identification_pdf_analysis.ipynb`
- `zero_shot_nli_inference.ipynb`
- `ai_eda.ipynb`

## Project structure

- `src/preprocessing/` — modular preprocessing pipeline
- `src/identification/` — modular AI identification pipeline
- `src/classification/` — zero-shot NLI model, hypotheses, diagnostics, I/O, and visualization
- `outputs/` — all generated artifacts

## Run

1. Install dependencies from `requirements.txt`.
2. Run notebooks top-to-bottom.
3. Stage III caches NLI inference results locally for resumable execution.

