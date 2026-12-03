#!/usr/bin/env python3
"""Generate a stratified, blinded 90-item Native-Speaker Human Evaluation sheet across English, Hindi, and Marathi."""
import random
from pathlib import Path

import pandas as pd

from run_classical_comparison import perturb_text
from run_demo import SEED, clean_splits, load_data
from run_lexicon_expansion_comparison import INFORMAL_EXPANDED, MIX_EXPANDED, apply_lexicon

ENGLISH_QUOTA = [
    ("spelling", 8),
    ("repetition", 8),
    ("code_mixing_expanded", 7),
    ("informal_expanded", 7),
]
INDIC_QUOTA = [
    ("romanization_phonetic", 8),
    ("romanization", 6),
    ("spelling", 4),
    ("repetition", 4),
    ("code_mixing_expanded", 4),
    ("informal_expanded", 4),
]


def apply_perturbation(text: str, mode: str, language: str, item_seed: int) -> str:
    """Apply standard, phonetic, or expanded-lexicon Level-3 perturbation deterministically."""
    if mode == "code_mixing_expanded":
        return apply_lexicon(text, MIX_EXPANDED[language], 3, item_seed)
    if mode == "informal_expanded":
        return apply_lexicon(text, INFORMAL_EXPANDED[language], 3, item_seed)
    return perturb_text(text, mode, 3, language, item_seed)


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data("data")

    sheet_rows = []
    key_rows = []
    lang_prefixes = {"English": "ENG", "Hindi": "HIN", "Marathi": "MAR"}

    for language in ("English", "Hindi", "Marathi"):
        cleaned, _ = clean_splits(data[language])
        test_df = cleaned["test"].reset_index(drop=True)
        rng = random.Random(SEED + hash(language) % 1000)

        quotas = ENGLISH_QUOTA if language == "English" else INDIC_QUOTA
        candidate_indices = list(range(len(test_df)))
        rng.shuffle(candidate_indices)
        used_rows = set()
        lang_records = []

        cursor = 0
        for mode, count in quotas:
            collected = 0
            # Scan shuffled test indices until we get `count` genuinely modified examples.
            for idx in candidate_indices[cursor:] + candidate_indices[:cursor]:
                if idx in used_rows:
                    continue
                orig_text = str(test_df.loc[idx, "text"])
                gold_label = str(test_df.loc[idx, "label"])
                item_seed = SEED + idx * 43 + 21
                pert_text = apply_perturbation(orig_text, mode, language, item_seed)
                if pert_text.strip() != orig_text.strip():
                    used_rows.add(idx)
                    lang_records.append(
                        {
                            "language": language,
                            "test_row": idx,
                            "gold_label": gold_label,
                            "perturbation": mode,
                            "severity": 3,
                            "original_text": orig_text,
                            "perturbed_text": pert_text,
                        }
                    )
                    collected += 1
                    if collected >= count:
                        break
            cursor = (cursor + count * 3) % len(candidate_indices)

        rng.shuffle(lang_records)
        prefix = lang_prefixes[language]
        for seq_idx, rec in enumerate(lang_records, start=1):
            sample_id = f"{prefix}-{seq_idx:02d}"
            sheet_rows.append(
                {
                    "sample_id": sample_id,
                    "language": rec["language"],
                    "original_text": rec["original_text"],
                    "perturbed_text": rec["perturbed_text"],
                    "semantic_preserved_1_to_5": "",
                    "naturalness_1_to_5": "",
                    "perceived_sentiment_after_perturbation": "",
                    "annotator_notes": "",
                }
            )
            key_rows.append(
                {
                    "sample_id": sample_id,
                    **rec,
                }
            )

    sheet_df = pd.DataFrame(sheet_rows)
    key_df = pd.DataFrame(key_rows)
    sheet_path = out_dir / "human_eval_sheet.csv"
    key_path = out_dir / "human_eval_answer_key.csv"
    sheet_df.to_csv(sheet_path, index=False, encoding="utf-8-sig")
    key_df.to_csv(key_path, index=False, encoding="utf-8-sig")

    guide = """# Native-Speaker Human Evaluation Guide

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
"""
    (out_dir / "HUMAN_EVAL_GUIDE.md").write_text(guide, encoding="utf-8")
    print(f"Saved blinded evaluation sheet ({len(sheet_df)} items) -> {sheet_path}")
    print(f"Saved answer key -> {key_path}")
    print(key_df.groupby(["language", "perturbation"]).size().to_string())


if __name__ == "__main__":
    main()
