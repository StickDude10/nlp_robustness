# Multilingual NLP Robustness — Comparative Experiment

## Research question
**Do NLP models fail differently across English, Hindi and Marathi sentiment classification?**

This project follows the original model × language × perturbation × severity design. It trains each model separately within each language and compares clean performance with controlled synthetic perturbations.

## What has actually been run

### Models with measured results
1. **Logistic Regression** — One-vs-Rest LogisticRegression with `liblinear`, class-balanced.
2. **SVM** — class-balanced LinearSVC.
3. **BiLSTM** — word-level bidirectional LSTM trained from scratch with `pack_padded_sequence` and validation early stopping (up to 12 epochs, 64-dim embeddings and 64 hidden units per direction; CUDA-enabled when available).
4. **mBERT** — `bert-base-multilingual-cased` fine-tuned per language on CUDA GPU (2 epochs, `batch_size=32`, `max_length=128`, `lr=2e-5`, validation Macro-F1 checkpointing) across English, Hindi, and Marathi (`outputs/transformer/`).
5. **MuRIL** — `google/muril-base-cased` fine-tuned on CUDA GPU (same protocol) across Hindi and Marathi (`outputs/muril/`).

The Logistic Regression and SVM models use the same character TF-IDF representation (character n-grams 2–4, 3,000 maximum features). In addition, a 5-seed statistical uncertainty and 95% CI analysis (`seeds 42–46`) is included in `run_multiseed_analysis.py` for Logistic Regression, SVM, and BiLSTM (`675` raw rows, `135` summary rows), and a 3-seed (`seeds 42–44`) 95% CI analysis is included in `run_transformer_multiseed.py` for `mBERT` and `MuRIL` (plus Phonetic Romanization Level 3).

## Full cleaned dataset sizes

| Language | Train | Validation / Dev | Test | Source |
|---|---:|---:|---:|---|
| English — TweetEval Sentiment | 45,583 | 2,000 | 12,282 | Barbieri et al., Findings of EMNLP 2020 (`cardiffnlp/tweeteval`) |
| Hindi — HindiMD | 6,468 | 730 | 1,827 | Mamta et al., LREC 2022 (`iitp.ac.in/~ai-nlp-ml/resources.html`) |
| Marathi — MahaSent-GT | 11,636 | 1,475 | 1,497 | Pingle et al., PACLIC 2023 / arXiv:2306.13888 (`L3Cube-MahaSent-MD`) |

All available cleaned training and test rows were used for the measured models. The validation/development splits were audited but not used for model selection in this baseline comparison.

## Experimental conditions

- Languages: English, Hindi, Marathi.
- Perturbations: spelling errors, character repetition, code-mixing, informal variants, Romanization (Hindi/Marathi only).
- Severity: Level 0 clean, Level 1 mild, Level 2 moderate, Level 3 severe.
- Metrics: Macro-F1 (primary), accuracy, macro precision, macro recall.
- Degradation: `clean Macro-F1 - perturbed Macro-F1`; positive means performance fell.
- Current executed results: **212 model-condition results**, comprising 14 clean baselines (3 LR + 3 SVM + 3 BiLSTM + 3 mBERT + 2 MuRIL) and 198 perturbed conditions across English (13 conditions/model), Hindi (16 conditions/model), and Marathi (16 conditions/model).

## Clean baseline results

| Model | English Macro-F1 | Hindi Macro-F1 | Marathi Macro-F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.574 | 0.689 | 0.663 |
| LinearSVC | 0.562 | 0.681 | 0.675 |
| BiLSTM (converged) | 0.574 | 0.600 | 0.638 |
| **mBERT (`bert-base-multilingual-cased`)** | **0.657** | 0.703 | 0.699 |
| **MuRIL (`google/muril-base-cased`)** | — | **0.729** | **0.748** |

These are within-dataset results. Do not rank languages by these values: the datasets differ in source, domain, collection and annotation. The BiLSTM is scratch-trained without pretrained embeddings.

## Strong-severity observations (Level 3)

- **English:** character repetition caused the largest tested drop for every model, including word-level BiLSTM (`0.107` single-seed / `0.121 ± 0.015` 5-seed), mBERT (`0.069`), SVM (`0.046`), and LR (`0.041`). Severe spelling dropped BiLSTM by `0.042` (`0.049 ± 0.013` 5-seed) and mBERT by `0.051`.
- **Hindi:** automatic Romanization caused large drops across all 5 architectures: LR (`0.519`), mBERT (`0.468`), MuRIL (`0.439`), BiLSTM (`0.389` single-seed / `0.393 ± 0.019` 5-seed), and SVM (`0.345`). LR (`99.2%`), mBERT (`90.3%`), and MuRIL (`89.9%`) suffer severe neutral-class collapse on Hindi Romanization, while word-level BiLSTM collapses to `97.7%` negative predictions and is also heavily hit by Hindi character repetition (`0.300` drop single-seed / `0.320 ± 0.057` 5-seed).
- **Marathi:** automatic Romanization caused large drops across all models: BiLSTM (`0.430`), LR (`0.371`), SVM (`0.366`), mBERT (`0.233`), and MuRIL (`0.225`). On Marathi lexicon perturbations, MuRIL stays nearly invariant (`0.003` drop code-mixing, `-0.003` informal) compared with BiLSTM (`0.083` / `0.071`), SVM (`0.041` / `0.029`), and mBERT (`0.027` / `0.016`), whereas character repetition hurts word-level BiLSTM (`0.251`) and MuRIL (`0.088`) more than mBERT (`0.017`).
- **3-seed paired t-tests (`seeds 42–44`, `mBERT` & `MuRIL`, `run_transformer_multiseed.py`):** confirm clean rankings (`mBERT` Eng `0.655 ± 0.016`; `MuRIL` Hin `0.725 ± 0.024`, Mar `0.755 ± 0.017`), tight `mBERT` English repetition (`0.071 ± 0.006`, `p = 0.0004`) and spelling (`0.050 ± 0.005`, `p = 0.0005`) drops, statistical invariance of `MuRIL` on Marathi `code_mixing` (`0.003 ± 0.014`, `p = 0.527`), and consistent `MuRIL` recovery under Phonetic Romanization (`0.623 ± 0.074` Hin, `0.634 ± 0.012` Mar vs. `mBERT` `0.260 ± 0.154` / `0.456 ± 0.100`).
- **Phonetic vs. `Unidecode` Romanization ablation (`run_phonetic_romanization_comparison.py`):** replacing `Unidecode` (which strips emojis and produces consonant-cluster strings like `sNbhv`) with schwa-aware emoji-preserving phonetic transliteration (`sambhav`, `sarkar`) restores `MuRIL` by `+0.302` Macro-F1 on Hindi (`0.290` → `0.591`, break rate `65.9%` → `31.9%`) and `+0.108` on Marathi (`0.523` → `0.631`), while non-transliteration models (`LR` `0.161`, `SVM` `0.226`, `BiLSTM` `0.221`, `mBERT` `0.258` on Hindi) still collapse.
- **Expanded `MIX`/`INFORMAL` lexicon ablation (`run_lexicon_expansion_comparison.py`):** expanding English `informal` coverage (`19.7%` → `81.1%`) exposes `2.4x–3.7x` larger drops for LR (`0.021`), SVM (`0.020`), and mBERT (`0.017`), while `MuRIL` stays near-invariant on expanded Marathi code-mixing (`0.008` drop) and informal (`-0.004`).
- **Subword Char-CNN + Word BiLSTM (`run_char_word_bilstm.py`):** adding multi-kernel 1D character convolutions raises clean English (`0.574` → `0.606`) and Hindi (`0.600` → `0.642`) Macro-F1 and lifts Hindi character repetition by `+0.271` (`0.299` → `0.570`), while Marathi shows smaller-split overfitting (`0.638` → `0.603`).
- **Blinded Human Evaluation (`analyze_human_eval.py` over `outputs/human_eval_scored.csv`):** Scoring all `90` blinded Level-3 items (`30` English, `30` Hindi, `30` Marathi) confirms high semantic preservation (`4.29 / 5.0` mean; `90.0%` $\ge 4$) and `71.1%` blinded human–gold agreement (`0.711` Macro-F1, $\kappa=0.55$). Crucially, `Unidecode` Romanization leaves human accuracy at `41.7%` ($\kappa=0.18$), whereas `Phonetic` Romanization reaches `87.5%` ($\kappa=0.79$), validating both human sentiment legibility and MuRIL's cross-script recovery.
- English informal variants have lower coverage (19.7% at Level 3), and all code-mixing/informal perturbations rely on small manually defined lexicons in the initial 212-condition table. Small score changes there must not be interpreted as evidence that these phenomena are harmless.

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
Then run (defaults to up to 12 epochs with `patience=3` validation early stopping; uses CUDA GPU automatically if available):
```bat
python run_lstm_comparison.py --data_dir data --output_dir outputs/lstm --language English
python run_lstm_comparison.py --data_dir data --output_dir outputs/lstm --language Hindi
python run_lstm_comparison.py --data_dir data --output_dir outputs/lstm --language Marathi
```

### 4. Run mBERT and MuRIL (executed on RTX 3060 GPU)
Install the transformer dependencies (includes PyTorch):
```bat
pip install -r requirements-transformer.txt
```
Then run one language at a time:
```bat
python run_transformer_comparison.py --data_dir data --output_dir outputs/transformer --language English --epochs 2 --batch_size 32
python run_transformer_comparison.py --data_dir data --output_dir outputs/transformer --language Hindi --epochs 2 --batch_size 32
python run_transformer_comparison.py --data_dir data --output_dir outputs/transformer --language Marathi --epochs 2 --batch_size 32
python run_transformer_comparison.py --data_dir data --output_dir outputs/muril --model_name google/muril-base-cased --language Hindi --epochs 2 --batch_size 32
python run_transformer_comparison.py --data_dir data --output_dir outputs/muril --model_name google/muril-base-cased --language Marathi --epochs 2 --batch_size 32
```
This downloads the pretrained checkpoints on first run and fine-tunes them separately per language on CUDA if available (or CPU otherwise).

### 5. Launch interactive demo
```bat
streamlit run app.py
```
The live app supports Logistic Regression and LinearSVC (plus saved `mBERT` and `MuRIL` checkpoints when present locally), `6` perturbation modes (`spelling`, `repetition`, `code_mixing`, `informal`, `romanization`, and schwa-aware emoji-preserving `romanization_phonetic`), interactive Altair charts, and all `13` verified benchmark, ablation, and human-evaluation tables in the offline tab.

## Main output files

- `outputs/model_comparison_results.csv` — all 212 measured model-condition results (LR, SVM, BiLSTM, mBERT, MuRIL).
- `outputs/model_comparison_clean_summary.csv` — clean baseline comparison (14 baselines).
- `outputs/model_comparison_degradation.csv` — absolute and relative Macro-F1 degradation (198 conditions).
- `outputs/model_comparison_severe_summary.csv` — Level 3 comparison.
- `outputs/perturbation_coverage.csv` — share of test texts changed by each perturbation.
- `outputs/multiseed_summary.csv` & `outputs/multiseed_raw_results.csv` — 5-seed (`42–46`) 95% CI and paired t-tests for LR, SVM, and BiLSTM (`675` raw rows, `135` summary rows).
- `outputs/transformer_multiseed_summary.csv`, `outputs/transformer_multiseed_raw.csv`, & `outputs/comparison_transformer_multiseed_ci.png` — 3-seed (`42–44`) 95% CI and paired t-tests for `mBERT` and `MuRIL` (`run_transformer_multiseed.py`).
- `outputs/per_class_f1_summary.csv`, `outputs/prediction_flip_rates.csv`, `outputs/hindi_script_breakdown.csv`, `outputs/qualitative_error_examples.csv` — per-class collapse, flip/break rates, Hindi script-composition split, and qualitative failure examples across all 5 models.
- `outputs/phonetic_romanization_comparison.csv`, `outputs/phonetic_romanization_collapse.csv`, `outputs/phonetic_romanization_multiseed.csv`, `outputs/comparison_unidecode_vs_phonetic.png` — Unidecode vs. schwa-aware emoji-preserving Phonetic Romanization ablation (`run_phonetic_romanization_comparison.py`).
- `outputs/lexicon_expansion_comparison.csv` & `outputs/comparison_lexicon_expansion.png` — corpus-frequency expanded lexicon ablation (`run_lexicon_expansion_comparison.py`).
- `outputs/char_word_bilstm_comparison.csv` & `outputs/comparison_word_vs_charword_bilstm.png` — subword Char-CNN + Word BiLSTM ablation (`run_char_word_bilstm.py`).
- `outputs/human_eval_sheet.csv`, `outputs/human_eval_scored.csv`, `outputs/human_eval_answer_key.csv`, `outputs/human_eval_by_language.csv`, `outputs/human_eval_by_perturbation.csv`, `outputs/comparison_human_eval.png`, `outputs/HUMAN_EVAL_GUIDE.md` — blinded 90-item human evaluation sheet, scored annotations, analysis tables, and chart (`generate_human_eval_sheet.py` & `analyze_human_eval.py`).
- `outputs/comparative_experiment_metadata.json` — model and experiment metadata.
- `outputs/*/*_predictions.csv` — row-level gold/predicted labels for error analysis.

## Licenses

- **Code & analysis outputs:** Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
- **Third-party datasets (`data/`):** Governed by their upstream licenses and research-only/non-commercial terms (`TweetEval` subject to source/Twitter rules; `HindiMD` research-only; `MahaSent-GT` / `L3Cube-MahaSent-MD` under `CC BY-NC-SA 4.0`) — see [`DATA_LICENSES.md`](DATA_LICENSES.md).

## Methodological Scope & Future Extensions

1. `mBERT` and `MuRIL` now include 3-seed (`42–44`) CIs alongside the 5-seed (`42–46`) classical/BiLSTM CIs; `ai4bharat/indic-bert` (v1) is gated on HuggingFace (`401 Unauthorized` without explicit token/access approval), so IndicBERTv1/v2 remains an optional backbone extension.
2. While `Char-CNN + Word BiLSTM` has been benchmarked as a subword neural baseline, pretrained static embeddings (e.g., fastText) were not used in the recurrent baselines.
3. Unidecode artifacts, expanded lexicon coverage (`70.6%–98.4%`), and single-annotator human validation (`n = 90`, `4.29 / 5.0` semantic preservation, `87.5%` Phonetic Romanization agreement vs. `41.7%` Unidecode) are all executed; adding a second independent annotator for multi-rater kappa remains optional future work.
4. Datasets differ in domain, source, size and annotation; within-language degradation and break rates should be compared rather than cross-language clean baselines.
