#!/usr/bin/env python3
"""Compute per-class F1, class-collapse distributions, flip rates, Hindi script breakdown, and error charts."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import regex as reg
from sklearn.metrics import f1_score

from run_classical_comparison import perturb_text
from run_demo import SEED, clean_splits, load_data

PRED_FILES = [
    "outputs/logreg_english/classical_comparison_predictions.csv",
    "outputs/logreg_hindi/classical_comparison_predictions.csv",
    "outputs/logreg_marathi/classical_comparison_predictions.csv",
    "outputs/svm_english/classical_comparison_predictions.csv",
    "outputs/svm_hindi/classical_comparison_predictions.csv",
    "outputs/svm_marathi/classical_comparison_predictions.csv",
    "outputs/lstm/lstm_english_predictions.csv",
    "outputs/lstm/lstm_hindi_predictions.csv",
    "outputs/lstm/lstm_marathi_predictions.csv",
    "outputs/transformer/mbert_english_predictions.csv",
    "outputs/transformer/mbert_hindi_predictions.csv",
    "outputs/transformer/mbert_marathi_predictions.csv",
    "outputs/muril/muril_hindi_predictions.csv",
    "outputs/muril/muril_marathi_predictions.csv",
]
MODEL_ORDER = ["logreg", "svm", "bilstm", "mbert", "muril"]
CLASSES = ["negative", "neutral", "positive"]


def main():
    out = Path("outputs")
    pred_df = pd.concat([pd.read_csv(p) for p in PRED_FILES if Path(p).exists()], ignore_index=True)

    per_class_rows = []
    flip_rows = []

    for (model, lang), grp in pred_df.groupby(["model", "language"], sort=False):
        clean_grp = grp[grp["perturbation"] == "clean"].sort_values("test_row")
        clean_pred = clean_grp["prediction"].astype(str).to_numpy()
        clean_corr = clean_grp["correct"].astype(bool).to_numpy()
        n_clean_corr = int(clean_corr.sum())
        n_clean_wrong = int((~clean_corr).sum())

        for (pert, sev), cgrp in grp.groupby(["perturbation", "severity"], sort=False):
            cgrp = cgrp.sort_values("test_row")
            y_true = cgrp["gold"].astype(str).to_numpy()
            y_pred = cgrp["prediction"].astype(str).to_numpy()
            f1s = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
            n = len(y_true)
            pred_shares = {cls: float(np.mean(y_pred == cls) * 100.0) for cls in CLASSES}
            gold_shares = {cls: float(np.mean(y_true == cls) * 100.0) for cls in CLASSES}

            per_class_rows.append(
                {
                    "model": model,
                    "language": lang,
                    "perturbation": pert,
                    "severity": int(sev),
                    "f1_negative": float(f1s[0]),
                    "f1_neutral": float(f1s[1]),
                    "f1_positive": float(f1s[2]),
                    "pred_pct_negative": pred_shares["negative"],
                    "pred_pct_neutral": pred_shares["neutral"],
                    "pred_pct_positive": pred_shares["positive"],
                    "gold_pct_negative": gold_shares["negative"],
                    "gold_pct_neutral": gold_shares["neutral"],
                    "gold_pct_positive": gold_shares["positive"],
                }
            )

            if pert != "clean":
                pert_corr = cgrp["correct"].astype(bool).to_numpy()
                flipped = y_pred != clean_pred
                broke = clean_corr & (~pert_corr)
                fixed = (~clean_corr) & pert_corr
                flip_rows.append(
                    {
                        "model": model,
                        "language": lang,
                        "perturbation": pert,
                        "severity": int(sev),
                        "n_test": n,
                        "flip_rate_percent": float(np.mean(flipped) * 100.0),
                        "clean_correct_broken_count": int(broke.sum()),
                        "clean_correct_broken_percent": float(broke.sum() / n_clean_corr * 100.0) if n_clean_corr else 0.0,
                        "clean_wrong_fixed_count": int(fixed.sum()),
                        "clean_wrong_fixed_percent": float(fixed.sum() / n_clean_wrong * 100.0) if n_clean_wrong else 0.0,
                    }
                )

    per_class_df = pd.DataFrame(per_class_rows)
    flip_df = pd.DataFrame(flip_rows)
    per_class_df.to_csv(out / "per_class_f1_summary.csv", index=False)
    flip_df.to_csv(out / "prediction_flip_rates.csv", index=False)

    # Hindi script-composition breakdown (Devanagari-only vs naturally containing Latin tokens)
    all_data = load_data("data")
    hindi_test = clean_splits(all_data["Hindi"])[0]["test"]
    has_latin = np.array([bool(reg.search(r"[A-Za-z]", str(t))) for t in hindi_test["text"]])
    hindi_preds = pred_df[pred_df["language"] == "Hindi"]
    hin_rows = []
    for (model, pert, sev), cgrp in hindi_preds.groupby(["model", "perturbation", "severity"], sort=False):
        if pert != "clean" and int(sev) != 3:
            continue
        cgrp = cgrp.sort_values("test_row")
        y_true = cgrp["gold"].astype(str).to_numpy()
        y_pred = cgrp["prediction"].astype(str).to_numpy()
        for subset_name, mask in [("devanagari_only", ~has_latin), ("naturally_mixed_latin", has_latin)]:
            f1_macro = float(f1_score(y_true[mask], y_pred[mask], labels=CLASSES, average="macro", zero_division=0))
            acc = float(np.mean(y_true[mask] == y_pred[mask]))
            hin_rows.append(
                {
                    "model": model,
                    "subset": subset_name,
                    "n_examples": int(mask.sum()),
                    "perturbation": pert,
                    "severity": int(sev),
                    "macro_f1": f1_macro,
                    "accuracy": acc,
                }
            )
    pd.DataFrame(hin_rows).to_csv(out / "hindi_script_breakdown.csv", index=False)

    # Qualitative examples (clean-correct -> severe perturbed-wrong)
    qual_rows = []
    targets = [
        ("bilstm", "English", "repetition", 3),
        ("mbert", "English", "repetition", 3),
        ("logreg", "Hindi", "romanization", 3),
        ("svm", "Hindi", "romanization", 3),
        ("mbert", "Hindi", "romanization", 3),
        ("muril", "Hindi", "romanization", 3),
        ("bilstm", "Marathi", "romanization", 3),
        ("mbert", "Marathi", "romanization", 3),
        ("muril", "Marathi", "romanization", 3),
        ("svm", "Marathi", "code_mixing", 3),
    ]
    cleaned_tests = {lang: clean_splits(all_data[lang])[0]["test"]["text"].astype(str).tolist() for lang in ["English", "Hindi", "Marathi"]}
    for model, lang, pert, sev in targets:
        sub = pred_df[(pred_df["model"] == model) & (pred_df["language"] == lang)]
        clean_sub = sub[sub["perturbation"] == "clean"].sort_values("test_row")
        pert_sub = sub[(sub["perturbation"] == pert) & (sub["severity"] == sev)].sort_values("test_row")
        mask = (clean_sub["correct"].to_numpy()) & (~pert_sub["correct"].to_numpy())
        idxs = clean_sub.loc[mask, "test_row"].to_numpy()[:3]
        for idx in idxs:
            orig_t = cleaned_tests[lang][int(idx)]
            pert_t = perturb_text(orig_t, pert, sev, lang, SEED + int(idx) * 43 + sev * 7)
            qual_rows.append(
                {
                    "model": model,
                    "language": lang,
                    "perturbation": pert,
                    "severity": sev,
                    "test_row": int(idx),
                    "gold": str(clean_sub.loc[clean_sub["test_row"] == idx, "gold"].iloc[0]),
                    "clean_prediction": str(clean_sub.loc[clean_sub["test_row"] == idx, "prediction"].iloc[0]),
                    "perturbed_prediction": str(pert_sub.loc[pert_sub["test_row"] == idx, "prediction"].iloc[0]),
                    "original_text": orig_t,
                    "perturbed_text": pert_t,
                }
            )
    pd.DataFrame(qual_rows).to_csv(out / "qualitative_error_examples.csv", index=False)

    present_models = [m for m in MODEL_ORDER if m in pred_df["model"].unique()]

    # Chart 1: Romanization predicted-class collapse (Hindi & Marathi)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), sharey=True)
    for ax, lang in zip(axes, ["Hindi", "Marathi"]):
        labels_x = []
        neg_vals, neu_vals, pos_vals = [], [], []
        for m in present_models:
            for pert, tag in [("clean", "Clean"), ("romanization", "Rom-3")]:
                sev = 0 if pert == "clean" else 3
                sub = per_class_df[
                    (per_class_df["model"] == m)
                    & (per_class_df["language"] == lang)
                    & (per_class_df["perturbation"] == pert)
                    & (per_class_df["severity"] == sev)
                ]
                if sub.empty:
                    continue
                row = sub.iloc[0]
                labels_x.append(f"{m}\n{tag}")
                neg_vals.append(row["pred_pct_negative"])
                neu_vals.append(row["pred_pct_neutral"])
                pos_vals.append(row["pred_pct_positive"])
        x = np.arange(len(labels_x))
        ax.bar(x, neg_vals, label="negative")
        ax.bar(x, neu_vals, bottom=neg_vals, label="neutral")
        ax.bar(x, pos_vals, bottom=np.array(neg_vals) + np.array(neu_vals), label="positive")
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x, fontsize=7.5)
        ax.set_ylim(0, 105)
        ax.set_title(f"{lang}: Predicted Class Share (Clean vs Severe Romanization)")
        if lang == "Hindi":
            ax.set_ylabel("Predicted Share (%)")
    axes[1].legend(title="Predicted Class", loc="upper right")
    plt.tight_layout()
    plt.savefig(out / "comparison_romanization_collapse.png", dpi=150)
    plt.close()

    # Chart 2: Clean-correct -> perturbed-wrong break rate at Level 3
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    combos = [
        ("English", "spelling", "Eng\nSpell"),
        ("English", "repetition", "Eng\nRep"),
        ("English", "code_mixing", "Eng\nCM"),
        ("Hindi", "romanization", "Hin\nRom"),
        ("Marathi", "romanization", "Mar\nRom"),
        ("Marathi", "code_mixing", "Mar\nCM"),
        ("Marathi", "informal", "Mar\nInf"),
    ]
    x = np.arange(len(combos))
    w = 0.8 / max(1, len(present_models))
    for idx, m in enumerate(present_models):
        vals = []
        for lang, pert, _ in combos:
            sub = flip_df[
                (flip_df["model"] == m)
                & (flip_df["language"] == lang)
                & (flip_df["perturbation"] == pert)
                & (flip_df["severity"] == 3)
            ]
            vals.append(float(sub.iloc[0]["clean_correct_broken_percent"]) if not sub.empty else np.nan)
        offsets = x + (idx - (len(present_models) - 1) / 2.0) * w
        valid = [i for i, v in enumerate(vals) if not np.isnan(v)]
        ax.bar(offsets[valid], [vals[i] for i in valid], width=w, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in combos])
    ax.set_ylabel("Clean-Correct Predictions Broken (%)")
    ax.set_title("Clean-Correct to Perturbed-Wrong Break Rate (Level 3)")
    ax.legend(title="Model", ncol=len(present_models), fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "comparison_flip_rates.png", dpi=150)
    plt.close()

    print("Saved error analysis CSVs and charts to outputs/.")


if __name__ == "__main__":
    main()
