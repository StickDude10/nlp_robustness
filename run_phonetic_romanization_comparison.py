#!/usr/bin/env python3
"""Controlled ablation comparing Unidecode vs. schwa-aware Phonetic Romanization across all 5 models."""
import json
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from run_classical_comparison import perturb_text, score
from run_demo import SEED, clean_splits, load_data
from run_lstm_comparison import train_and_eval_bilstm
from run_multiseed_analysis import DEFAULT_SEEDS, prepare_classical_language
from run_transformer_comparison import predict

CLASSES = ["negative", "neutral", "positive"]
MODEL_ORDER = ["logreg", "svm", "bilstm", "mbert", "muril"]
MODEL_SHORT = {
    "logreg": "LogReg",
    "svm": "LinearSVC",
    "bilstm": "BiLSTM",
    "mbert": "mBERT",
    "muril": "MuRIL",
}


def build_romanization_conditions(language: str, test_texts: list[str], seed: int):
    """Build clean, Unidecode, and Phonetic Romanization test splits for one seed."""
    conditions = [("clean", "clean", 0, test_texts)]
    for rom_label, kind in [("unidecode", "romanization"), ("phonetic", "romanization_phonetic")]:
        for sev in (1, 2, 3):
            altered = [
                perturb_text(t, kind, sev, language, seed + i * 43 + sev * 7)
                for i, t in enumerate(test_texts)
            ]
            conditions.append((rom_label, kind, sev, altered))
    return conditions


def per_class_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute per-class F1 scores and predicted class share percentages."""
    f1s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)[2]
    n = len(y_pred)
    out = {}
    for idx, cls in enumerate(CLASSES):
        out[f"f1_{cls}"] = float(f1s[idx])
        out[f"pred_pct_{cls}"] = 100.0 * float(np.sum(y_pred == cls)) / n
    return out


def plot_unidecode_vs_phonetic(cmp_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Clean vs. Phonetic Level-3 vs. Unidecode Level-3 Macro-F1 across Hindi and Marathi."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    l3 = cmp_df[cmp_df["severity"] == 3].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    cond_styles = [
        ("clean_macro_f1", "Clean Baseline", "#4a5568"),
        ("phonetic_macro_f1", "Phonetic Romanization (Level 3)", "#2f855a"),
        ("unidecode_macro_f1", "Unidecode Romanization (Level 3)", "#c53030"),
    ]
    width = 0.25

    for ax, lang in zip(axes, ["Hindi", "Marathi"]):
        sub = l3[l3["language"] == lang].set_index("model")
        x = np.arange(len(MODEL_ORDER))
        for offset_idx, (col, label, color) in enumerate(cond_styles):
            vals = [float(sub.loc[m, col]) for m in MODEL_ORDER]
            xpos = x + (offset_idx - 1) * width
            bars = ax.bar(xpos, vals, width, label=label if lang == "Hindi" else None, color=color)
            for b in bars:
                h = b.get_height()
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    rotation=90,
                )
        ax.set_title(f"{lang}: Clean vs. Phonetic & Unidecode (Level 3)", fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
        ax.set_ylim(0, 0.88)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Unidecode Artifacts vs. Phonetic Schwa-Aware Romanization (All 5 Models)",
        fontsize=12.5,
        fontweight="bold",
        y=1.05,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "comparison_unidecode_vs_phonetic.png", dpi=180, bbox_inches="tight")
    plt.close()


def evaluate_all_models_seed42(data_dir: str = "data", out_dir: Path = Path("outputs")):
    """Evaluate all 5 models on Hindi and Marathi clean, Unidecode, and Phonetic Romanization."""
    data = load_data(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Evaluate saved Transformer checkpoints in FP32 to match the primary clean/Unidecode runs identically.
    amp_dtype = None

    ckpt_map = {
        ("mbert", "Hindi"): Path(out_dir) / "transformer" / "mbert_hindi_checkpoint",
        ("mbert", "Marathi"): Path(out_dir) / "transformer" / "mbert_marathi_checkpoint",
        ("muril", "Hindi"): Path(out_dir) / "muril" / "muril_hindi_checkpoint",
        ("muril", "Marathi"): Path(out_dir) / "muril" / "muril_marathi_checkpoint",
    }

    raw_rows = []
    collapse_rows = []

    for language in ("Hindi", "Marathi"):
        vec, xtrain, ytrain, xtest, test_texts, ytest = prepare_classical_language(data[language])
        cleaned, _ = clean_splits(data[language])
        labels = sorted(cleaned["train"].label.astype(str).unique())

        conds = build_romanization_conditions(language, test_texts, SEED)
        # Keyed condition list for BiLSTM runner (expects 3-tuples: name, sev, texts)
        lstm_conds = [(f"{rom}_{sev}" if rom != "clean" else "clean", sev, texts) for rom, _, sev, texts in conds]

        preds_by_model: dict[str, dict[tuple[str, int], np.ndarray]] = {m: {} for m in MODEL_ORDER}

        # 1. Classical models
        for model_name, clf in [
            (
                "logreg",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=300, class_weight="balanced", solver="liblinear", random_state=SEED)
                ),
            ),
            ("svm", LinearSVC(class_weight="balanced", random_state=SEED)),
        ]:
            clf.fit(xtrain, ytrain)
            for rom, _, sev, texts in conds:
                x = xtest if rom == "clean" else vec.transform(texts)
                preds_by_model[model_name][(rom, sev)] = clf.predict(x).astype(str)

        # 2. BiLSTM (uses existing train_and_eval_bilstm into temporary dir for row predictions)
        with tempfile.TemporaryDirectory() as tmpdir:
            train_and_eval_bilstm(
                language=language,
                data_dir=data_dir,
                epochs=12,
                patience=3,
                batch_size=256,
                max_len=64,
                emb_dim=64,
                hidden_size=64,
                seed=SEED,
                save_outputs=True,
                output_dir=tmpdir,
                conditions=lstm_conds,
            )
            lstm_preds_df = pd.read_csv(Path(tmpdir) / f"lstm_{language.lower()}_predictions.csv")
            for rom, _, sev, _ in conds:
                cond_key = f"{rom}_{sev}" if rom != "clean" else "clean"
                sub = lstm_preds_df[(lstm_preds_df["perturbation"] == cond_key) & (lstm_preds_df["severity"] == sev)]
                preds_by_model["bilstm"][(rom, sev)] = sub.sort_values("test_row")["prediction"].astype(str).to_numpy()

        # 3. Saved Transformer Checkpoints (mBERT & MuRIL)
        for tr_model in ("mbert", "muril"):
            ckpt = ckpt_map[(tr_model, language)]
            if not ckpt.exists():
                raise FileNotFoundError(f"Saved checkpoint missing: {ckpt}")
            tok = AutoTokenizer.from_pretrained(ckpt)
            mdl = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
            for rom, _, sev, texts in conds:
                pred_ids = predict(mdl, tok, texts, device, max_len=128, batch_size=64, amp_dtype=amp_dtype)
                preds_by_model[tr_model][(rom, sev)] = np.asarray([labels[i] for i in pred_ids])
            del mdl
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Aggregate metrics + collapse + clean-correct break rates
        for model_name in MODEL_ORDER:
            clean_pred = preds_by_model[model_name][("clean", 0)]
            clean_m = score(ytest, clean_pred)
            clean_correct = clean_pred == ytest
            n_clean_correct = int(clean_correct.sum())

            collapse_rows.append(
                {
                    "model": model_name,
                    "language": language,
                    "condition": "clean",
                    "severity": 0,
                    "macro_f1": clean_m["macro_f1"],
                    **per_class_stats(ytest, clean_pred),
                }
            )

            for rom in ("unidecode", "phonetic"):
                for sev in (1, 2, 3):
                    pred = preds_by_model[model_name][(rom, sev)]
                    m = score(ytest, pred)
                    broken_pct = (
                        100.0 * float(np.sum(clean_correct & (pred != ytest))) / n_clean_correct
                        if n_clean_correct
                        else 0.0
                    )
                    flip_pct = 100.0 * float(np.sum(pred != clean_pred)) / len(ytest)
                    raw_rows.append(
                        {
                            "model": model_name,
                            "language": language,
                            "romanizer": rom,
                            "severity": sev,
                            "clean_macro_f1": clean_m["macro_f1"],
                            **m,
                            "drop_from_clean": clean_m["macro_f1"] - m["macro_f1"],
                            "flip_rate_percent": flip_pct,
                            "clean_correct_broken_percent": broken_pct,
                        }
                    )
                    if sev == 3:
                        collapse_rows.append(
                            {
                                "model": model_name,
                                "language": language,
                                "condition": rom,
                                "severity": 3,
                                "macro_f1": m["macro_f1"],
                                **per_class_stats(ytest, pred),
                            }
                        )

    raw_df = pd.DataFrame(raw_rows)
    uni = raw_df[raw_df["romanizer"] == "unidecode"].set_index(["model", "language", "severity"])
    pho = raw_df[raw_df["romanizer"] == "phonetic"].set_index(["model", "language", "severity"])
    paired_rows = []
    for key in pho.index:
        u = uni.loc[key]
        p = pho.loc[key]
        paired_rows.append(
            {
                "model": key[0],
                "language": key[1],
                "severity": int(key[2]),
                "clean_macro_f1": float(p["clean_macro_f1"]),
                "unidecode_macro_f1": float(u["macro_f1"]),
                "phonetic_macro_f1": float(p["macro_f1"]),
                "gain_phonetic_minus_unidecode": float(p["macro_f1"] - u["macro_f1"]),
                "unidecode_drop": float(u["drop_from_clean"]),
                "phonetic_drop": float(p["drop_from_clean"]),
                "unidecode_broken_pct": float(u["clean_correct_broken_percent"]),
                "phonetic_broken_pct": float(p["clean_correct_broken_percent"]),
            }
        )

    return pd.DataFrame(paired_rows), pd.DataFrame(collapse_rows)


def evaluate_multiseed_classical_and_lstm(data_dir: str = "data", seeds: list[int] = DEFAULT_SEEDS) -> pd.DataFrame:
    """Compute 5-seed paired statistics comparing Unidecode vs. Phonetic Level-3 for LR, SVM, BiLSTM."""
    data = load_data(data_dir)
    raw = []
    for language in ("Hindi", "Marathi"):
        vec, xtrain, ytrain, _, test_texts, ytest = prepare_classical_language(data[language])
        for seed in seeds:
            uni_texts = [perturb_text(t, "romanization", 3, language, seed + i * 43 + 21) for i, t in enumerate(test_texts)]
            pho_texts = [
                perturb_text(t, "romanization_phonetic", 3, language, seed + i * 43 + 21)
                for i, t in enumerate(test_texts)
            ]
            conds = [("clean", 0, test_texts), ("unidecode", 3, uni_texts), ("phonetic", 3, pho_texts)]

            for model_name, clf in [
                (
                    "logreg",
                    OneVsRestClassifier(
                        LogisticRegression(max_iter=300, class_weight="balanced", solver="liblinear", random_state=seed)
                    ),
                ),
                ("svm", LinearSVC(class_weight="balanced", random_state=seed)),
            ]:
                clf.fit(xtrain, ytrain)
                rec = {"seed": seed, "model": model_name, "language": language}
                for key, _, texts in conds:
                    rec[f"{key}_f1"] = score(ytest, clf.predict(vec.transform(texts)).astype(str))["macro_f1"]
                raw.append(rec)

            lstm_rows = train_and_eval_bilstm(
                language=language,
                data_dir=data_dir,
                epochs=12,
                patience=3,
                batch_size=256,
                max_len=64,
                emb_dim=64,
                hidden_size=64,
                seed=seed,
                save_outputs=False,
                conditions=conds,
            )
            by_pert = {r["perturbation"]: float(r["macro_f1"]) for r in lstm_rows}
            raw.append(
                {
                    "seed": seed,
                    "model": "bilstm",
                    "language": language,
                    "clean_f1": by_pert["clean"],
                    "unidecode_f1": by_pert["unidecode"],
                    "phonetic_f1": by_pert["phonetic"],
                }
            )

    raw_df = pd.DataFrame(raw)
    summary = []
    for (model, lang), grp in raw_df.groupby(["model", "language"], sort=False):
        n = len(grp)
        uni = grp["unidecode_f1"].to_numpy(dtype=float)
        pho = grp["phonetic_f1"].to_numpy(dtype=float)
        cln = grp["clean_f1"].to_numpy(dtype=float)
        gain = pho - uni
        drop_pho = cln - pho
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        gain_std = float(np.std(gain, ddof=1)) if n > 1 else 0.0
        pho_std = float(np.std(pho, ddof=1)) if n > 1 else 0.0
        drop_std = float(np.std(drop_pho, ddof=1)) if n > 1 else 0.0
        if np.allclose(gain_std, 0.0):
            p_gain = 0.0 if not np.allclose(gain, 0.0) else np.nan
        else:
            p_gain = float(stats.ttest_rel(pho, uni).pvalue)
        if np.allclose(drop_std, 0.0):
            p_drop = 0.0 if not np.allclose(drop_pho, 0.0) else np.nan
        else:
            p_drop = float(stats.ttest_rel(cln, pho).pvalue)

        summary.append(
            {
                "model": model,
                "language": lang,
                "n_seeds": n,
                "clean_mean": float(np.mean(cln)),
                "unidecode_l3_mean": float(np.mean(uni)),
                "phonetic_l3_mean": float(np.mean(pho)),
                "phonetic_l3_ci95": t_crit * pho_std / np.sqrt(n),
                "gain_phonetic_vs_unidecode_mean": float(np.mean(gain)),
                "gain_ci95": t_crit * gain_std / np.sqrt(n),
                "pvalue_phonetic_vs_unidecode": p_gain,
                "phonetic_drop_mean": float(np.mean(drop_pho)),
                "pvalue_clean_vs_phonetic": p_drop,
            }
        )
    return pd.DataFrame(summary)


def main():
    started = time.time()
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmp_df, collapse_df = evaluate_all_models_seed42("data", out_dir)
    cmp_df.to_csv(out_dir / "phonetic_romanization_comparison.csv", index=False)
    collapse_df.to_csv(out_dir / "phonetic_romanization_collapse.csv", index=False)
    plot_unidecode_vs_phonetic(cmp_df, out_dir)

    ms_df = evaluate_multiseed_classical_and_lstm("data", DEFAULT_SEEDS)
    ms_df.to_csv(out_dir / "phonetic_romanization_multiseed.csv", index=False)

    meta = {
        "purpose": "Compare Unidecode Romanization proxy vs. schwa-aware emoji-preserving Phonetic Romanization",
        "seed": SEED,
        "multiseed": DEFAULT_SEEDS,
        "languages": ["Hindi", "Marathi"],
        "models_all": MODEL_ORDER,
        "models_multiseed": ["logreg", "svm", "bilstm"],
        "saved_checkpoints_used": [
            "outputs/transformer/mbert_hindi_checkpoint",
            "outputs/transformer/mbert_marathi_checkpoint",
            "outputs/muril/muril_hindi_checkpoint",
            "outputs/muril/muril_marathi_checkpoint",
        ],
        "duration_seconds": round(time.time() - started, 1),
    }
    (out_dir / "phonetic_romanization_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Level-3 Unidecode vs Phonetic Romanization (All 5 Models) ===")
    print(cmp_df[cmp_df["severity"] == 3].to_string(index=False))
    print("\n=== 5-Seed Paired Comparison (LR, SVM, BiLSTM) ===")
    print(ms_df.to_string(index=False))


if __name__ == "__main__":
    main()
