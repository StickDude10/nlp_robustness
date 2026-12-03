#!/usr/bin/env python3
"""Analyze scored blinded human evaluation annotations against human_eval_answer_key.csv."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


PERT_SHORT = {
    "spelling": "Spelling",
    "repetition": "Repetition",
    "code_mixing_expanded": "Code-Mix (Exp.)",
    "informal_expanded": "Informal (Exp.)",
    "romanization": "Unidecode Rom.",
    "romanization_phonetic": "Phonetic Rom.",
}


def analyze_scores(
    scored_path: Path = Path("outputs/human_eval_scored.csv"),
    key_path: Path = Path("outputs/human_eval_answer_key.csv"),
    out_dir: Path = Path("outputs"),
):
    scored = pd.read_csv(scored_path)
    key = pd.read_csv(key_path)

    # Normalize Excel case auto-formatting (e.g., MAR-01 -> Mar-01) cleanly
    scored["join_id"] = scored["sample_id"].astype(str).str.strip().str.upper()
    key["join_id"] = key["sample_id"].astype(str).str.strip().str.upper()

    merged = key.merge(
        scored[
            [
                "join_id",
                "semantic_preserved_1_to_5",
                "naturalness_1_to_5",
                "perceived_sentiment_after_perturbation",
                "annotator_notes",
            ]
        ],
        on="join_id",
        how="inner",
    )
    if len(merged) != len(key):
        raise ValueError(f"Expected {len(key)} matched rows, got {len(merged)}")

    merged["semantic_preserved_1_to_5"] = merged["semantic_preserved_1_to_5"].astype(float)
    merged["naturalness_1_to_5"] = merged["naturalness_1_to_5"].astype(float)
    merged["human_label"] = merged["perceived_sentiment_after_perturbation"].astype(str).str.strip().str.lower()
    merged["gold_label"] = merged["gold_label"].astype(str).str.strip().str.lower()
    merged["label_match"] = merged["human_label"] == merged["gold_label"]

    merged.to_csv(out_dir / "human_eval_merged.csv", index=False, encoding="utf-8-sig")

    # By Language summary
    lang_rows = []
    for lang, grp in merged.groupby("language", sort=False):
        lang_rows.append(
            {
                "language": lang,
                "n_items": len(grp),
                "mean_semantic_preserved": grp["semantic_preserved_1_to_5"].mean(),
                "pct_semantic_ge_4": 100.0 * (grp["semantic_preserved_1_to_5"] >= 4).mean(),
                "mean_naturalness": grp["naturalness_1_to_5"].mean(),
                "pct_natural_ge_4": 100.0 * (grp["naturalness_1_to_5"] >= 4).mean(),
                "gold_match_accuracy": accuracy_score(grp["gold_label"], grp["human_label"]),
                "human_vs_gold_macro_f1": f1_score(grp["gold_label"], grp["human_label"], average="macro"),
                "cohen_kappa": cohen_kappa_score(grp["gold_label"], grp["human_label"]),
            }
        )
    lang_rows.append(
        {
            "language": "All Languages",
            "n_items": len(merged),
            "mean_semantic_preserved": merged["semantic_preserved_1_to_5"].mean(),
            "pct_semantic_ge_4": 100.0 * (merged["semantic_preserved_1_to_5"] >= 4).mean(),
            "mean_naturalness": merged["naturalness_1_to_5"].mean(),
            "pct_natural_ge_4": 100.0 * (merged["naturalness_1_to_5"] >= 4).mean(),
            "gold_match_accuracy": accuracy_score(merged["gold_label"], merged["human_label"]),
            "human_vs_gold_macro_f1": f1_score(merged["gold_label"], merged["human_label"], average="macro"),
            "cohen_kappa": cohen_kappa_score(merged["gold_label"], merged["human_label"]),
        }
    )
    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(out_dir / "human_eval_by_language.csv", index=False)

    # By Perturbation (Overall & By Language)
    pert_rows = []
    for pert, grp in merged.groupby("perturbation", sort=False):
        pert_rows.append(
            {
                "perturbation": pert,
                "n_items": len(grp),
                "mean_semantic_preserved": grp["semantic_preserved_1_to_5"].mean(),
                "pct_semantic_ge_4": 100.0 * (grp["semantic_preserved_1_to_5"] >= 4).mean(),
                "mean_naturalness": grp["naturalness_1_to_5"].mean(),
                "pct_natural_ge_4": 100.0 * (grp["naturalness_1_to_5"] >= 4).mean(),
                "gold_match_accuracy": accuracy_score(grp["gold_label"], grp["human_label"]),
                "cohen_kappa": cohen_kappa_score(grp["gold_label"], grp["human_label"]),
            }
        )
    pert_df = pd.DataFrame(pert_rows)
    pert_df.to_csv(out_dir / "human_eval_by_perturbation.csv", index=False)

    # By Language x Perturbation detail
    lp_rows = []
    for (lang, pert), grp in merged.groupby(["language", "perturbation"], sort=False):
        lp_rows.append(
            {
                "language": lang,
                "perturbation": pert,
                "n_items": len(grp),
                "mean_semantic_preserved": grp["semantic_preserved_1_to_5"].mean(),
                "mean_naturalness": grp["naturalness_1_to_5"].mean(),
                "gold_match_accuracy": accuracy_score(grp["gold_label"], grp["human_label"]),
            }
        )
    lp_df = pd.DataFrame(lp_rows)
    lp_df.to_csv(out_dir / "human_eval_by_lang_pert.csv", index=False)

    # Plot summary chart
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Panel A: Perturbation quality across all 90 items
    order = [
        "spelling",
        "repetition",
        "code_mixing_expanded",
        "informal_expanded",
        "romanization_phonetic",
        "romanization",
    ]
    sub_p = pert_df.set_index("perturbation").loc[order]
    x = range(len(order))
    w = 0.36
    b1 = axes[0].bar([i - w / 2 for i in x], sub_p["mean_semantic_preserved"], w, label="Semantic Preserved (1–5)", color="#2b6cb0")
    b2 = axes[0].bar([i + w / 2 for i in x], sub_p["mean_naturalness"], w, label="Naturalness (1–5)", color="#dd6b20")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Semantic & Naturalness Ratings (1–5 Scale)", fontweight="bold", pad=24)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([PERT_SHORT[p] for p in order], rotation=18, ha="right")
    axes[0].set_ylim(0, 5.45)
    axes[0].set_ylabel("Mean Likert Score (1–5)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_axisbelow(True)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Blinded Human-Gold Sentiment Agreement (%) by Perturbation
    acc_vals = [100.0 * float(sub_p.loc[p, "gold_match_accuracy"]) for p in order]
    kappas = [float(sub_p.loc[p, "cohen_kappa"]) for p in order]
    bar_colors = ["#c53030" if p == "romanization" else ("#2f855a" if p == "romanization_phonetic" else "#4a5568") for p in order]
    bars_acc = axes[1].bar(list(x), acc_vals, width=0.56, color=bar_colors)
    overall_acc = 100.0 * float(lang_df.loc[lang_df["language"] == "All Languages", "gold_match_accuracy"].iloc[0])
    axes[1].axhline(overall_acc, color="#2b6cb0", linestyle="--", linewidth=1.3, label=f"Overall Mean ({overall_acc:.1f}%, κ=0.55)")
    for bar, acc, kap in zip(bars_acc, acc_vals, kappas):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            acc + 1.8,
            f"{acc:.1f}%\n(κ={kap:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    axes[1].set_title("Blinded Sentiment Agreement vs. Gold Label", fontweight="bold", pad=24)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([PERT_SHORT[p] for p in order], rotation=18, ha="right")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Human–Gold Agreement (%)")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].set_axisbelow(True)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(
        "Blinded Human Evaluation of Perturbed Tweets (n = 90: 30 English, 30 Hindi, 30 Marathi)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_human_eval.png", dpi=180, bbox_inches="tight")
    plt.close()

    print("=== Human Evaluation by Language ===")
    print(lang_df.round(3).to_string(index=False))
    print("\n=== Human Evaluation by Perturbation ===")
    print(pert_df.round(3).to_string(index=False))
    print("\n=== Human Evaluation by Language x Perturbation ===")
    print(lp_df.round(3).to_string(index=False))


if __name__ == "__main__":
    analyze_scores()
