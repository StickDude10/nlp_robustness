#!/usr/bin/env python3
"""Aggregate per-model experiment CSVs into summary tables, coverage metrics, and charts."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from run_demo import load_data, clean_splits, SEED
from run_classical_comparison import perturb_text

MODEL_FILES = [
    "outputs/logreg_english/classical_comparison_results.csv",
    "outputs/logreg_hindi/classical_comparison_results.csv",
    "outputs/logreg_marathi/classical_comparison_results.csv",
    "outputs/svm_english/classical_comparison_results.csv",
    "outputs/svm_hindi/classical_comparison_results.csv",
    "outputs/svm_marathi/classical_comparison_results.csv",
    "outputs/lstm/lstm_english_results.csv",
    "outputs/lstm/lstm_hindi_results.csv",
    "outputs/lstm/lstm_marathi_results.csv",
    "outputs/transformer/mbert_english_results.csv",
    "outputs/transformer/mbert_hindi_results.csv",
    "outputs/transformer/mbert_marathi_results.csv",
    "outputs/muril/muril_hindi_results.csv",
    "outputs/muril/muril_marathi_results.csv",
]
MODEL_ORDER = ["logreg", "svm", "bilstm", "mbert", "muril"]


def build_summaries(out_dir: Path, data_dir: Path) -> None:
    frames = [pd.read_csv(p) for p in MODEL_FILES if Path(p).exists()]
    results = pd.concat(frames, ignore_index=True)
    results.to_csv(out_dir / "model_comparison_results.csv", index=False)

    clean = results[results["perturbation"] == "clean"][
        ["model", "language", "n_train", "n_test", "macro_f1", "accuracy"]
    ].reset_index(drop=True)
    clean.to_csv(out_dir / "model_comparison_clean_summary.csv", index=False)

    deg_rows = []
    for (model, language), group in results.groupby(["model", "language"], sort=False):
        clean_f1 = float(group.loc[group["perturbation"] == "clean", "macro_f1"].iloc[0])
        for _, row in group[group["perturbation"] != "clean"].iterrows():
            pert_f1 = float(row["macro_f1"])
            drop = clean_f1 - pert_f1
            deg_rows.append(
                {
                    "model": model,
                    "language": language,
                    "perturbation": row["perturbation"],
                    "severity": int(row["severity"]),
                    "clean_macro_f1": clean_f1,
                    "perturbed_macro_f1": pert_f1,
                    "absolute_macro_f1_drop": drop,
                    "relative_drop_percent": 100.0 * drop / clean_f1,
                }
            )
    degradation = pd.DataFrame(deg_rows)
    degradation.to_csv(out_dir / "model_comparison_degradation.csv", index=False)

    severe = degradation[degradation["severity"] == 3].reset_index(drop=True)
    severe.to_csv(out_dir / "model_comparison_severe_summary.csv", index=False)

    all_data = load_data(data_dir)
    cov_rows = []
    for language, splits in all_data.items():
        cleaned, _ = clean_splits(splits)
        test_texts = cleaned["test"]["text"].astype(str).tolist()
        kinds = ["spelling", "repetition", "code_mixing", "informal"]
        if language != "English":
            kinds.append("romanization")
        for kind in kinds:
            for severity in (1, 2, 3):
                altered = [
                    perturb_text(t, kind, severity, language, SEED + i * 43 + severity * 7)
                    for i, t in enumerate(test_texts)
                ]
                changed = sum(a != b for a, b in zip(test_texts, altered))
                n_test = len(test_texts)
                cov_rows.append(
                    {
                        "language": language,
                        "perturbation": kind,
                        "severity": severity,
                        "n_test": n_test,
                        "n_texts_changed": changed,
                        "coverage_percent": 100.0 * changed / n_test,
                    }
                )
    coverage = pd.DataFrame(cov_rows)
    coverage.to_csv(out_dir / "perturbation_coverage.csv", index=False)

    meta = {
        "models_executed": {
            "logreg": "One-vs-Rest Logistic Regression with liblinear, class-balanced",
            "svm": "LinearSVC, class-balanced",
            "bilstm": "word-level bidirectional LSTM with packed sequences and validation early stopping (up to 12 epochs)",
            "mbert": "bert-base-multilingual-cased fine-tuned per language on CUDA GPU (2 epochs, batch_size=32, max_length=128, val Macro-F1 checkpointing)",
            "muril": "google/muril-base-cased fine-tuned on Hindi and Marathi on CUDA GPU (2 epochs, batch_size=32, max_length=128, val Macro-F1 checkpointing)",
        },
        "languages": ["English", "Hindi", "Marathi"],
        "full_cleaned_train_test_splits": True,
        "classical_features": "character TF-IDF n-grams 2-4, max_features=3000",
        "severity_levels": {"0": "clean", "1": "mild", "2": "moderate", "3": "severe"},
        "perturbations": [
            "spelling",
            "repetition",
            "code_mixing",
            "informal",
            "romanization (Hindi/Marathi only)",
        ],
        "total_results": int(len(results)),
        "clean_baselines": int(len(clean)),
        "perturbed_conditions": int(len(degradation)),
        "transformer_status": (
            "mBERT (bert-base-multilingual-cased) executed on full splits for English, Hindi, and Marathi on RTX 3060 GPU; "
            "MuRIL (google/muril-base-cased) executed on full splits for Hindi and Marathi on RTX 3060 GPU."
        ),
        "limitations": [
            "BiLSTM is scratch-trained without pretrained word embeddings.",
            "mBERT and MuRIL are fine-tuned for 2 epochs with seed 42; MuRIL is evaluated on Hindi and Marathi only (Indic pretraining).",
            "Code-mixing and informal variants use a small manual lexicon; coverage is uneven (e.g., 19.7% English informal).",
            "Romanization uses Unidecode, not native-speaker-validated transliteration.",
            "Synthetic spelling and repetition perturbations may not represent naturally occurring errors.",
            "Multi-seed CI analysis covers classical models and BiLSTM (5 seeds, 42-46); transformers use seed 42.",
            "Datasets differ in source, domain, collection and annotation; cross-language clean-score comparisons are confounded.",
        ],
    }
    (out_dir / "comparative_experiment_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    present_models = [m for m in MODEL_ORDER if m in clean["model"].unique()]
    model_colors = {
        "logreg": "#2b6cb0",
        "svm": "#dd6b20",
        "bilstm": "#2f855a",
        "mbert": "#c53030",
        "muril": "#6b46c1",
    }
    model_labels = {
        "logreg": "LogReg",
        "svm": "LinearSVC",
        "bilstm": "BiLSTM",
        "mbert": "mBERT",
        "muril": "MuRIL",
    }

    def style_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
        ax.set_axisbelow(True)

    # 1. Clean Macro-F1 chart
    pivot_clean = clean.pivot(index="language", columns="model", values="macro_f1")[
        present_models
    ].loc[["English", "Hindi", "Marathi"]]
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    pivot_clean.plot(
        kind="bar",
        ax=ax,
        ylim=(0.0, 0.92),
        width=0.76,
        color=[model_colors[m] for m in present_models],
        zorder=3,
    )
    style_ax(ax)
    ax.set_title("Clean-Test Macro-F1 by Model and Language", pad=28, fontsize=12, fontweight="bold")
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        labels = [f"{v:.2f}" if v > 0 else "" for v in container.datavalues]
        ax.bar_label(container, labels=labels, padding=2, fontsize=7.5, rotation=90)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        [model_labels[m] for m in present_models],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=len(present_models),
        frameon=False,
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_clean_macro_f1.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. Severe Romanization drop chart
    rom_pivot = severe[severe["perturbation"] == "romanization"].pivot(
        index="language", columns="model", values="absolute_macro_f1_drop"
    )
    rom_models = [m for m in MODEL_ORDER if m in rom_pivot.columns]
    rom = rom_pivot[rom_models].loc[["Hindi", "Marathi"]]
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    rom.plot(
        kind="bar",
        ax=ax,
        ylim=(0.0, 0.62),
        width=0.72,
        color=[model_colors[m] for m in rom_models],
        zorder=3,
    )
    style_ax(ax)
    ax.set_title("Severe (Level-3) Romanization: Macro-F1 Drop", pad=28, fontsize=12, fontweight="bold")
    ax.set_ylabel("Macro-F1 Drop (Clean - Perturbed)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        [model_labels[m] for m in rom_models],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=len(rom_models),
        frameon=False,
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_romanization_drop.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 3. Other Level-3 perturbations chart (1x3 panels by language, shared top legend)
    other_kinds = ["spelling", "repetition", "code_mixing", "informal"]
    kind_labels = ["Spelling", "Repetition", "Code-Mix", "Informal"]
    other = severe[severe["perturbation"].isin(other_kinds)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=True)
    legend_handles = {}
    for ax, lang in zip(axes, ["English", "Hindi", "Marathi"]):
        style_ax(ax)
        for model in present_models:
            sub = other[(other["model"] == model) & (other["language"] == lang)]
            if sub.empty:
                continue
            sub = sub.set_index("perturbation").loc[other_kinds]
            y_vals = sub["absolute_macro_f1_drop"].values
            (line,) = ax.plot(
                kind_labels,
                y_vals,
                marker="o",
                linewidth=2.0,
                markersize=5.5,
                color=model_colors[model],
                label=model_labels[model],
                zorder=3,
            )
            legend_handles[model] = line
            for xi, yv in enumerate(y_vals):
                if yv >= 0.06:
                    ax.annotate(
                        f"{yv:.2f}",
                        (xi, yv),
                        textcoords="offset points",
                        xytext=(0, 6),
                        ha="center",
                        fontsize=7.5,
                        color=model_colors[model],
                        fontweight="bold",
                    )
        ax.axhline(0.0, linewidth=0.9, color="gray", linestyle="--", zorder=1)
        ax.set_title(lang, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.03, 0.34)
        ax.tick_params(axis="x", rotation=15)
        if lang == "English":
            ax.set_ylabel("Macro-F1 Drop (Clean - Perturbed)")
    fig.legend(
        [legend_handles[m] for m in present_models if m in legend_handles],
        [model_labels[m] for m in present_models if m in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=len(present_models),
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle("Level-3 Degradation Across Non-Script Perturbations", y=1.02, fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(out_dir / "comparison_other_perturbations.png", dpi=180, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    build_summaries(Path("outputs"), Path("data"))
    print("Regenerated summary CSVs, metadata, and charts in outputs/.")
