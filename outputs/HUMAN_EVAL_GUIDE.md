# Native-Speaker Human Evaluation Guide

## Purpose
Verify whether our controlled Level-3 perturbations (especially Phonetic vs. Unidecode Romanization, spelling edits, character repetition, and expanded code-mixing/informal substitutions) preserve sentence sentiment and read naturally to native speakers.

## Files
- **Annotator sheet (blinded):** `outputs/human_eval_sheet.csv` — `90` paired examples (`30` English, `30` Hindi, `30` Marathi). Do **not** look at `human_eval_answer_key.csv` while scoring so `Unidecode` vs. `Phonetic` comparisons stay blinded.
- **Hidden key (for post-scoring analysis only):** `outputs/human_eval_answer_key.csv`.

## Rating Scale
1. **`semantic_preserved_1_to_5`** — Does `perturbed_text` still express the same sentiment and meaning as `original_text`?
   - `5` = Identical meaning & sentiment
   - `4` = Minor stylistic shift; sentiment unchanged
   - `3` = Partially degraded / ambiguous but recoverable
   - `2` = Hard to parse; sentiment weakened or uncertain
   - `1` = Unintelligible or sentiment reversed
2. **`naturalness_1_to_5`** — How natural does `perturbed_text` look in everyday social media / messaging?
   - `5` = Very natural (realistic Hinglish/Marathish/Twitter style)
   - `3` = Somewhat noisy but recognizable
   - `1` = Clearly synthetic / unnatural artifacts
3. **`perceived_sentiment_after_perturbation`** — Write one of: `negative`, `neutral`, or `positive` based solely on `perturbed_text`.
