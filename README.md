# Multilingual NLP Robustness — Comparative Experiment

## Research question
**Do NLP models fail differently across English, Hindi and Marathi sentiment classification?**

This project follows the original model × language × perturbation × severity design. It trains each model separately within each language and compares clean performance with controlled synthetic perturbations.

## What has actually been run

### Models with measured results
1. **Logistic Regression** — One-vs-Rest LogisticRegression with `liblinear`, class-balanced.
2. **SVM** — class-balanced LinearSVC.
3. **BiLSTM** — word-level bidirectional LSTM trained from scratch with `pack_padded_sequence` and validation early stopping (up to 12 epochs, 64-dim embeddings and 64 hidden units per direction).

The Logistic Regression and SVM models use the same character TF-IDF representation (character n-grams 2–4, 3,000 maximum features). In addition, a 5-seed statistical uncertainty and 95% CI analysis (`seeds 42–46`) is included in `run_multiseed_analysis.py` for Logistic Regression and SVM.

### Transformer
A fine-tuning runner for **mBERT (`bert-base-multilingual-cased`)** is included and upgraded in `run_transformer_comparison.py` (with dynamic batch padding, length-sorted inference, linear LR warmup, validation checkpointing, and `--eval_only` reload), and was verified via a small-subset CPU smoke test. Full-split mBERT experiments have **not** been executed due to multi-hour CPU-only runtime (~2–8+ hours per language on 5.8 GB RAM). Do not report full-split mBERT results until the script has been run on full splits.

## Full cleaned dataset sizes

| Language | Train | Validation / Dev | Test |
|---|---:|---:|---:|
| English — TweetEval Sentiment | 45,583 | 2,000 | 12,282 |
| Hindi — HindiMD | 6,468 | 730 | 1,827 |
| Marathi — MahaSent-GT | 11,636 | 1,475 | 1,497 |

All available cleaned training and test rows were used for the measured models. The validation/development splits were audited but not used for model selection in this baseline comparison.

## Experimental conditions

- Languages: English, Hindi, Marathi.
- Perturbations: spelling errors, character repetition, code-mixing, informal variants, Romanization (Hindi/Marathi only).
- Severity: Level 0 clean, Level 1 mild, Level 2 moderate, Level 3 severe.
- Metrics: Macro-F1 (primary), accuracy, macro precision, macro recall.
- Degradation: `clean Macro-F1 - perturbed Macro-F1`; positive means performance fell.
- Current executed results: 3 models × (13 English conditions + 16 Hindi conditions + 16 Marathi conditions) = **135 model-condition results**, including 9 clean baselines and 126 perturbed conditions.

## Clean baseline results

| Model | English Macro-F1 | Hindi Macro-F1 | Marathi Macro-F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.574 | 0.689 | 0.663 |
| LinearSVC | 0.562 | 0.681 | 0.675 |
| BiLSTM (converged) | 0.582 | 0.570 | 0.618 |

These are within-dataset results. Do not rank languages by these values: the datasets differ in source, domain, collection and annotation. The BiLSTM is scratch-trained without pretrained embeddings.

## Strong-severity observations (Level 3)

- English: character repetition caused the largest tested drop for every model, especially the word-level BiLSTM (0.097 drop vs 0.041 for LR and 0.046 for SVM). Spelling also dropped BiLSTM by 0.047.
- Hindi: automatic Romanization caused large drops for Logistic Regression (0.519), SVM (0.345), and BiLSTM (0.238).
- Marathi: automatic Romanization caused large drops for all three models: 0.371 for Logistic Regression, 0.366 for SVM and 0.341 for BiLSTM. Code-mixing and informal substitutions also caused measurable drops in Marathi (0.016–0.041 for code-mixing and 0.014–0.029 for informal variants).
- 5-seed paired t-tests (`seeds 42–46`, classical models) confirm English spelling and repetition drops are statistically significant (`p < 1e-4`), whereas slight single-seed score gains (e.g., Hindi LR spelling) are non-significant (`p = 0.366`).
- English informal variants have lower coverage (19.7% at Level 3), and all code-mixing/informal perturbations rely on small manually defined lexicons. Small score changes must not be interpreted as evidence that these phenomena are harmless.

## Perturbation validity warning

Perturbations are synthetic:
- Spelling: grapheme deletion from selected words.
- Repetition: duplication of selected graphemes.
- Romanization: Unidecode automatic transliteration, not native-speaker validated.
- Code-mixing: small manually defined bilingual word-substitution lexicons.
- Informal: manually defined shorthand/colloquial substitutions.

Coverage is recorded in `outputs/perturbation_coverage.csv` (at Level 3: English 41.3% code-mixing / 19.7% informal; Hindi 73.1% / 95.6%; Marathi 80.5% / 77.6%; Romanization 99.6% Hindi / 100.0% Marathi). Expand and validate these lexicons with native speakers before making strong claims about those conditions.

## Run instructions (Windows)

### 1. Install base requirements
```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Logistic Regression and SVM comparison
```bat
python run_classical_comparison.py --data_dir data --output_dir outputs/classical --models logreg,svm
```
For debugging one language at a time:
```bat
python run_classical_comparison.py --data_dir data --output_dir outputs/hindi --models logreg,svm --language Hindi
```

### 3. Run BiLSTM comparison
Install the LSTM dependency set:
```bat
pip install -r requirements-lstm.txt
```
Then run:
```bat
python run_lstm_comparison.py --data_dir data --output_dir outputs/lstm --language English --epochs 2
python run_lstm_comparison.py --data_dir data --output_dir outputs/lstm --language Hindi --epochs 2
python run_lstm_comparison.py --data_dir data --output_dir outputs/lstm --language Marathi --epochs 2
```

### 4. Run mBERT (optional; not yet executed)
Install the optional transformer dependencies (includes PyTorch):
```bat
pip install -r requirements-transformer.txt
```
Then run one language at a time:
```bat
python run_transformer_comparison.py --data_dir data --output_dir outputs/transformer --language English --epochs 2
python run_transformer_comparison.py --data_dir data --output_dir outputs/transformer --language Hindi --epochs 2
python run_transformer_comparison.py --data_dir data --output_dir outputs/transformer --language Marathi --epochs 2
```
This downloads the pretrained `bert-base-multilingual-cased` checkpoint on first run and fine-tunes it separately for each language. It can require substantial time, memory and network bandwidth. The script automatically uses CUDA only if PyTorch detects a CUDA device; otherwise it runs on CPU.

### 5. Launch interactive demo
```bat
streamlit run app.py
```
The live app supports Logistic Regression and SVM plus the five perturbation choices. LSTM and mBERT experiment results are available through the experiment runners and CSV outputs rather than the live UI.

## Main output files

- `outputs/model_comparison_results.csv` — all 135 measured model-condition results.
- `outputs/model_comparison_clean_summary.csv` — clean baseline comparison.
- `outputs/model_comparison_degradation.csv` — absolute and relative Macro-F1 degradation.
- `outputs/model_comparison_severe_summary.csv` — Level 3 comparison.
- `outputs/perturbation_coverage.csv` — share of test texts changed by each perturbation.
- `outputs/multiseed_summary.csv` & `outputs/multiseed_raw_results.csv` — 5-seed (`42–46`) 95% CI and paired t-tests for classical models.
- `outputs/per_class_f1_summary.csv`, `outputs/prediction_flip_rates.csv`, `outputs/hindi_script_breakdown.csv`, `outputs/qualitative_error_examples.csv` — per-class collapse, flip/break rates, Hindi script-composition split, and qualitative failure examples.
- `outputs/comparative_experiment_metadata.json` — model and experiment metadata.
- `outputs/*_predictions.csv` — row-level gold/predicted labels for error analysis.

## Limitations before publication

1. mBERT has not yet been run.
2. BiLSTM training is deliberately short and not tuned to convergence.
3. Only one seed was used; add multiple seeds and confidence intervals.
4. Synthetic perturbations need native-speaker review, especially Romanization and code-mixing.
5. Datasets differ in domain, source, size and annotation; cross-language clean scores are confounded.
6. Add per-class metrics, confusion matrices and qualitative error analysis.
7. Document dataset licences and cite the original dataset papers.
