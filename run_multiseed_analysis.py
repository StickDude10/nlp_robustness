#!/usr/bin/env python3
"""Multi-seed (5 seeds) statistical uncertainty and 95% CI analysis for executed models."""
import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from run_classical_comparison import perturb_text, score
from run_demo import clean_splits, load_data
from run_lstm_comparison import train_and_eval_bilstm

DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def prepare_classical_language(splits):
    cleaned, _ = clean_splits(splits)
    train, test = cleaned["train"], cleaned["test"]
    y = train.label.astype(str).to_numpy()
    ytest = test.label.astype(str).to_numpy()
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=3000, sublinear_tf=True)
    xtrain = vec.fit_transform(train.text.astype(str))
    xtest = vec.transform(test.text.astype(str))
    return vec, xtrain, y, xtest, test.text.astype(str).tolist(), ytest


def build_conditions(language: str, test_texts: list[str], seed: int):
    """Generate clean and perturbed test-text lists once per (language, seed)."""
    conditions = [("clean", 0, test_texts)]
    kinds = ["spelling", "repetition", "code_mixing", "informal"]
    if language != "English":
        kinds.append("romanization")
    for kind in kinds:
        for sev in (1, 2, 3):
            altered = [
                perturb_text(t, kind, sev, language, seed + i * 43 + sev * 7)
                for i, t in enumerate(test_texts)
            ]
            conditions.append((kind, sev, altered))
    return conditions


def run_classical_for_seed(language: str, prepared, models: list[str], seed: int, conditions=None):
    vec, xtrain, y, xtest, test_texts, ytest = prepared

    if conditions is None:
        conditions = build_conditions(language, test_texts, seed)

    rows = []
    for model_name in models:
        if model_name == "logreg":
            clf = OneVsRestClassifier(
                LogisticRegression(
                    max_iter=300, class_weight="balanced", solver="liblinear", random_state=seed
                )
            )
        elif model_name == "svm":
            clf = LinearSVC(class_weight="balanced", random_state=seed)
        else:
            raise ValueError(f"Unsupported classical model: {model_name}")
        clf.fit(xtrain, y)
        for kind, sev, texts in conditions:
            x = xtest if kind == "clean" else vec.transform(texts)
            pred = clf.predict(x).astype(str)
            m = score(ytest, pred)
            rows.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "language": language,
                    "perturbation": kind,
                    "severity": sev,
                    **m,
                }
            )
    return rows


def summarize_multiseed(raw_df: pd.DataFrame) -> pd.DataFrame:
    # Attach per-(seed, model, language) clean baseline for paired drop stats
    clean_lookup = (
        raw_df[raw_df["perturbation"] == "clean"]
        .set_index(["seed", "model", "language"])["macro_f1"]
        .to_dict()
    )
    raw_df = raw_df.copy()
    raw_df["clean_macro_f1"] = [
        clean_lookup[(int(r.seed), r.model, r.language)] for r in raw_df.itertuples()
    ]
    raw_df["absolute_drop"] = raw_df["clean_macro_f1"] - raw_df["macro_f1"]

    summary_rows = []
    for (model, lang, pert, sev), grp in raw_df.groupby(
        ["model", "language", "perturbation", "severity"], sort=False
    ):
        n = len(grp)
        f1_vals = grp["macro_f1"].to_numpy(dtype=float)
        drop_vals = grp["absolute_drop"].to_numpy(dtype=float)
        clean_vals = grp["clean_macro_f1"].to_numpy(dtype=float)
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0

        f1_std = float(np.std(f1_vals, ddof=1)) if n > 1 else 0.0
        drop_std = float(np.std(drop_vals, ddof=1)) if n > 1 else 0.0
        f1_ci = t_crit * f1_std / np.sqrt(n) if n > 1 else 0.0
        drop_ci = t_crit * drop_std / np.sqrt(n) if n > 1 else 0.0

        if pert == "clean" or np.allclose(drop_vals, 0.0):
            pval = np.nan
        elif np.allclose(drop_std, 0.0):
            pval = 0.0
        else:
            _, pval = stats.ttest_rel(clean_vals, f1_vals)
            pval = float(pval)

        summary_rows.append(
            {
                "model": model,
                "language": lang,
                "perturbation": pert,
                "severity": int(sev),
                "n_seeds": n,
                "macro_f1_mean": float(np.mean(f1_vals)),
                "macro_f1_std": f1_std,
                "macro_f1_ci95_half": f1_ci,
                "drop_mean": float(np.mean(drop_vals)),
                "drop_std": drop_std,
                "drop_ci95_half": drop_ci,
                "paired_t_pvalue": pval,
            }
        )
    return raw_df, pd.DataFrame(summary_rows)


def plot_multiseed_ci(summary_df: pd.DataFrame, out_dir: Path) -> None:
    sev3 = summary_df[summary_df["severity"] == 3].copy()
    models = [m for m in ["logreg", "svm", "bilstm"] if m in sev3["model"].unique()]
    model_colors = {"logreg": "#2b6cb0", "svm": "#dd6b20", "bilstm": "#2f855a"}
    model_labels = {"logreg": "LogReg", "svm": "LinearSVC", "bilstm": "BiLSTM"}
    langs = ["English", "Hindi", "Marathi"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
        ax.set_axisbelow(True)

    # Left: Clean Macro-F1 with 95% CI
    clean = summary_df[summary_df["perturbation"] == "clean"]
    x = np.arange(len(langs))
    w = 0.25
    for idx, m in enumerate(models):
        sub = clean[clean["model"] == m].set_index("language").loc[langs]
        bars = axes[0].bar(
            x + (idx - (len(models) - 1) / 2) * w,
            sub["macro_f1_mean"],
            width=w,
            yerr=sub["macro_f1_ci95_half"],
            capsize=3,
            color=model_colors[m],
            label=model_labels[m],
            zorder=3,
        )
        for bar, val, ci in zip(bars, sub["macro_f1_mean"], sub["macro_f1_ci95_half"]):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + ci + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(langs)
    axes[0].set_ylim(0.0, 0.85)
    axes[0].set_ylabel("Macro-F1 (mean ± 95% CI)")
    axes[0].set_title("5-Seed Clean Macro-F1", fontweight="bold")

    # Right: Severe Level-3 key stress conditions
    targets = [
        ("English", "repetition", "Eng\nRep"),
        ("Hindi", "repetition", "Hin\nRep"),
        ("Hindi", "romanization", "Hin\nRom"),
        ("Marathi", "romanization", "Mar\nRom"),
        ("Marathi", "code_mixing", "Mar\nCM"),
    ]
    tx = np.arange(len(targets))
    for idx, m in enumerate(models):
        means, cis = [], []
        for lang, pert, _ in targets:
            row = sev3[(sev3["model"] == m) & (sev3["language"] == lang) & (sev3["perturbation"] == pert)]
            means.append(float(row["drop_mean"].iloc[0]))
            cis.append(float(row["drop_ci95_half"].iloc[0]))
        bars = axes[1].bar(
            tx + (idx - (len(models) - 1) / 2) * w,
            means,
            width=w,
            yerr=cis,
            capsize=3,
            color=model_colors[m],
            label=model_labels[m],
            zorder=3,
        )
        for bar, val, ci in zip(bars, means, cis):
            if val >= 0.03:
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2,
                    val + ci + 0.01,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    axes[1].set_xticks(tx)
    axes[1].set_xticklabels([t[2] for t in targets])
    axes[1].set_ylim(0.0, 0.63)
    axes[1].set_ylabel("Macro-F1 Drop (mean ± 95% CI)")
    axes[1].set_title("5-Seed Severe Degradation (Level 3)", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=len(models), frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_dir / "comparison_multiseed_ci.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--models", default="logreg,svm,bilstm")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    classical_models = [m for m in models if m in ("logreg", "svm")]
    run_bilstm = "bilstm" in models

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_data = load_data(args.data_dir)
    prepared_classical = (
        {lang: prepare_classical_language(all_data[lang]) for lang in ["English", "Hindi", "Marathi"]}
        if classical_models
        else {}
    )
    started = time.time()
    all_rows = []

    for seed in seeds:
        print(f"\n=== Seed {seed} ===", flush=True)
        for lang in ["English", "Hindi", "Marathi"]:
            if classical_models:
                test_texts = prepared_classical[lang][4]
            else:
                cleaned, _ = clean_splits(all_data[lang])
                test_texts = cleaned["test"].text.astype(str).tolist()
            conditions = build_conditions(lang, test_texts, seed)
            if classical_models:
                rows = run_classical_for_seed(lang, prepared_classical[lang], classical_models, seed, conditions=conditions)
                all_rows.extend(rows)
                print(f"  Classical {lang} seed={seed} done ({len(rows)} rows)", flush=True)
            if run_bilstm:
                b_rows = train_and_eval_bilstm(
                    language=lang, data_dir=args.data_dir, seed=seed, num_threads=6, save_outputs=False, conditions=conditions
                )
                for r in b_rows:
                    all_rows.append(
                        {
                            "seed": seed,
                            "model": r["model"],
                            "language": r["language"],
                            "perturbation": r["perturbation"],
                            "severity": r["severity"],
                            "accuracy": r["accuracy"],
                            "macro_precision": r["macro_precision"],
                            "macro_recall": r["macro_recall"],
                            "macro_f1": r["macro_f1"],
                        }
                    )

    raw_df, summary_df = summarize_multiseed(pd.DataFrame(all_rows))
    raw_df.to_csv(out / "multiseed_raw_results.csv", index=False)
    summary_df.to_csv(out / "multiseed_summary.csv", index=False)
    plot_multiseed_ci(summary_df, out)
    print(f"\nFinished multi-seed analysis ({len(raw_df)} rows) in {round(time.time()-started, 1)}s", flush=True)


if __name__ == "__main__":
    main()
