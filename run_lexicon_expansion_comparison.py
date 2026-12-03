#!/usr/bin/env python3
"""Benchmark corpus-frequency-expanded MIX & INFORMAL lexicons vs. original manual lexicons across all 5 models."""
import json
import random
import time
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from run_classical_comparison import (
    INFORMAL,
    LEAD_PUNCT_RE,
    MIX,
    TAIL_PUNCT_RE,
    score,
    word_core,
)
from run_demo import SEED, clean_splits, load_data
from run_lstm_comparison import train_and_eval_bilstm
from run_multiseed_analysis import prepare_classical_language
from run_transformer_comparison import predict

MODEL_ORDER = ["logreg", "svm", "bilstm", "mbert", "muril"]
MODEL_SHORT = {
    "logreg": "LogReg",
    "svm": "LinearSVC",
    "bilstm": "BiLSTM",
    "mbert": "mBERT",
    "muril": "MuRIL",
}

# Corpus-frequency-informed expansions derived strictly from cleaned training splits.
MIX_EXPANDED = {
    "English": {
        **MIX["English"],
        "with": "के साथ", "for": "के लिए", "my": "मेरा", "this": "यह",
        "that": "वह", "but": "लेकिन", "will": "होगा", "just": "बस",
        "day": "दिन", "time": "समय", "night": "रात", "today": "आज",
        "tomorrow": "कल", "now": "अभी", "new": "नया", "best": "सर्वश्रेष्ठ",
        "friend": "दोस्त", "friends": "दोस्त", "life": "जिंदगी", "world": "दुनिया",
        "family": "परिवार", "home": "घर", "money": "पैसा", "problem": "समस्या",
        "help": "मदद", "win": "जीत", "first": "पहला", "always": "हमेशा",
        "never": "कभी नहीं", "see": "देखना", "like": "पसंद", "all": "सभी",
    },
    "Hindi": {
        **MIX["Hindi"],
        "भारत": "India", "मोदी": "Modi", "एक": "one", "आज": "today",
        "साथ": "with", "सभी": "all", "किया": "did", "रहा": "ongoing",
        "दिया": "given", "अब": "now", "कोई": "someone", "अपने": "our",
        "भाजपा": "BJP", "कांग्रेस": "Congress", "कश्मीर": "Kashmir", "समय": "time",
        "दिन": "day", "मदद": "help", "समस्या": "problem", "पैसा": "money",
        "दुनिया": "world", "सही": "right", "गलत": "wrong", "जरूरी": "important",
        "खुशी": "happiness", "दुख": "sorrow", "साल": "year", "नाम": "name",
        "जीत": "win", "हार": "loss", "वोट": "vote", "भारी": "heavy",
    },
    "Marathi": {
        **MIX["Marathi"],
        "अभिनंदन": "congratulations", "धन्यवाद": "thanks", "महाराष्ट्र": "Maharashtra",
        "सर": "sir", "साहेब": "sir", "एक": "one", "काही": "some",
        "सर्व": "all", "आज": "today", "कमी": "less", "जास्त": "more",
        "जय": "victory", "मग": "then", "फक्त": "only", "किती": "how much",
        "तुम्हाला": "you", "तुमच्या": "your", "आपण": "we", "होणार": "will happen",
        "होता": "was", "होती": "was", "करा": "do", "चांगले": "good",
    },
}

INFORMAL_EXPANDED = {
    "English": {
        **INFORMAL["English"],
        "to": "2", "for": "4", "with": "w/", "tomorrow": "tmrw",
        "going": "goin", "not": "nt", "night": "nite", "see": "c",
        "about": "abt", "are": "r", "just": "jst", "right": "r8",
        "what": "wht", "today": "2day", "wait": "w8", "good": "gd",
        "know": "kno", "favorite": "fav", "weekend": "wknd", "birthday": "bday",
        "sorry": "sry", "want": "wnt", "though": "tho", "never": "nvr",
        "always": "alwz", "better": "btr", "friend": "frnd", "friends": "frnds",
        "one": "1", "new": "nu", "my": "mah", "that": "dat", "this": "dis",
        "the": "da", "and": "n",
    },
    "Hindi": {
        **INFORMAL["Hindi"],
        "का": "ka", "भी": "bhi", "तो": "to", "एक": "ek",
        "यह": "yeh", "वह": "woh", "था": "tha", "थी": "thi",
        "थे": "the", "क्या": "kya", "आप": "aap", "हम": "hum",
        "सब": "sab", "सभी": "sabhi", "आज": "aaj", "अब": "ab",
        "फिर": "fir", "दिया": "diya", "कहा": "kaha", "रहे": "rahe",
        "साथ": "sath", "पर": "pr", "देश": "desh", "भारत": "bharat",
        "सरकार": "sarkar", "लोग": "log", "अच्छा": "achha", "मोदी": "modi",
    },
    "Marathi": {
        **INFORMAL["Marathi"],
        "तर": "tr", "आज": "aaj", "सर्व": "srv", "काही": "kahi",
        "एक": "ek", "होता": "hota", "होती": "hoti", "होणार": "honar",
        "म्हणजे": "mhnje", "आपल्या": "aaplya", "सर्वांना": "sarvanna",
        "तुम्हाला": "tumhala", "तुमच्या": "tumchya", "करा": "kra",
        "फक्त": "fkt", "धन्यवाद": "dhanyawad", "अभिनंदन": "abhinandan",
        "किती": "kiti", "मग": "mg", "ना": "na", "बघा": "bgha",
    },
}


def apply_lexicon(text: str, lex: dict[str, str], severity: int, seed: int) -> str:
    """Substitute lexicon words in a sentence at the target fraction while keeping punctuation/matras."""
    rng = random.Random(seed)
    words = unicodedata.normalize("NFC", str(text)).split()
    if not words:
        return str(text)
    eligible = [i for i, w in enumerate(words) if word_core(w) in lex]
    frac = {1: 0.25, 2: 0.60, 3: 1.0}[severity]
    chosen = [i for i in eligible if rng.random() < frac]
    for i in chosen:
        raw = words[i]
        core = word_core(raw)
        repl = lex[core]
        lead = LEAD_PUNCT_RE.match(raw).group(0)
        tail = TAIL_PUNCT_RE.search(raw).group(0)
        words[i] = lead + repl + tail
    return " ".join(words)


def plot_lexicon_expansion(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Original vs. Expanded lexicon Level-3 Macro-F1 drops across models and languages."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharey=True)
    langs = ["English", "Hindi", "Marathi"]
    kinds = ["code_mixing", "informal"]
    kind_titles = {"code_mixing": "Code-Mixing", "informal": "Informal Shorthand"}

    for r_idx, kind in enumerate(kinds):
        for c_idx, lang in enumerate(langs):
            ax = axes[r_idx, c_idx]
            sub = df[(df["language"] == lang) & (df["perturbation"] == kind)]
            models = [m for m in MODEL_ORDER if m in sub["model"].values]
            sub = sub.set_index("model")
            x = np.arange(len(models))
            w = 0.34
            orig_vals = [float(sub.loc[m, "original_drop"]) for m in models]
            exp_vals = [float(sub.loc[m, "expanded_drop"]) for m in models]
            orig_cov = float(sub["original_coverage_pct"].iloc[0])
            exp_cov = float(sub["expanded_coverage_pct"].iloc[0])

            b1 = ax.bar(x - w / 2, orig_vals, w, label="Original Lexicon (L3)" if (r_idx == 0 and c_idx == 0) else None, color="#718096")
            b2 = ax.bar(x + w / 2, exp_vals, w, label="Expanded Lexicon (L3)" if (r_idx == 0 and c_idx == 0) else None, color="#2b6cb0")
            for bar in list(b1) + list(b2):
                h = bar.get_height()
                va = "bottom" if h >= 0 else "top"
                y_pos = h + 0.004 if h >= 0 else h - 0.004
                disp = 0.0 if abs(h) < 0.005 else h
                ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{disp:.2f}", ha="center", va=va, fontsize=6.8)
            ax.axhline(0, color="#666666", linewidth=0.8)
            ax.set_title(
                f"{lang} {kind_titles[kind]}\n(Cov: {orig_cov:.1f}% → {exp_cov:.1f}%)",
                fontweight="bold",
                fontsize=10,
                pad=6,
            )
            ax.set_xticks(x)
            ax.set_xticklabels([MODEL_SHORT[m] for m in models])
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("Macro-F1 Drop (Clean - L3)")
    axes[1, 0].set_ylabel("Macro-F1 Drop (Clean - L3)")
    axes[0, 0].set_ylim(-0.04, 0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Limitation #5 Ablation: Original vs. Frequency-Expanded Lexicons (Level 3)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_dir / "comparison_lexicon_expansion.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    started = time.time()
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data("data")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_map = {
        ("mbert", "English"): out_dir / "transformer" / "mbert_english_checkpoint",
        ("mbert", "Hindi"): out_dir / "transformer" / "mbert_hindi_checkpoint",
        ("mbert", "Marathi"): out_dir / "transformer" / "mbert_marathi_checkpoint",
        ("muril", "Hindi"): out_dir / "muril" / "muril_hindi_checkpoint",
        ("muril", "Marathi"): out_dir / "muril" / "muril_marathi_checkpoint",
    }

    rows = []
    for language in ("English", "Hindi", "Marathi"):
        vec, xtrain, ytrain, xtest, test_texts, ytest = prepare_classical_language(data[language])
        cleaned, _ = clean_splits(data[language])
        labels = sorted(cleaned["train"].label.astype(str).unique())

        conds = [("clean", 0, test_texts)]
        cov_lookup = {}
        for kind, orig_lex, exp_lex in [
            ("code_mixing", MIX[language], MIX_EXPANDED[language]),
            ("informal", INFORMAL[language], INFORMAL_EXPANDED[language]),
        ]:
            orig_texts = [apply_lexicon(t, orig_lex, 3, SEED + i * 43 + 21) for i, t in enumerate(test_texts)]
            exp_texts = [apply_lexicon(t, exp_lex, 3, SEED + i * 43 + 21) for i, t in enumerate(test_texts)]
            cov_lookup[(kind, "original")] = 100.0 * sum(a != b for a, b in zip(test_texts, orig_texts)) / len(test_texts)
            cov_lookup[(kind, "expanded")] = 100.0 * sum(a != b for a, b in zip(test_texts, exp_texts)) / len(test_texts)
            conds.append((f"{kind}_original", 3, orig_texts))
            conds.append((f"{kind}_expanded", 3, exp_texts))

        preds: dict[str, dict[str, np.ndarray]] = {}
        for mname, clf in [
            (
                "logreg",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=300, class_weight="balanced", solver="liblinear", random_state=SEED)
                ),
            ),
            ("svm", LinearSVC(class_weight="balanced", random_state=SEED)),
        ]:
            clf.fit(xtrain, ytrain)
            preds[mname] = {
                cname: clf.predict(xtest if cname == "clean" else vec.transform(texts)).astype(str)
                for cname, _, texts in conds
            }

        lstm_rows = train_and_eval_bilstm(
            language=language,
            data_dir="data",
            epochs=12,
            patience=3,
            batch_size=256,
            max_len=64,
            emb_dim=64,
            hidden_size=64,
            seed=SEED,
            save_outputs=False,
            conditions=conds,
        )
        lstm_by_cond = {r["perturbation"]: float(r["macro_f1"]) for r in lstm_rows}

        tr_models = ["mbert"] if language == "English" else ["mbert", "muril"]
        for tr in tr_models:
            ckpt = ckpt_map[(tr, language)]
            tok = AutoTokenizer.from_pretrained(ckpt)
            mdl = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
            preds[tr] = {}
            for cname, _, texts in conds:
                pred_ids = predict(mdl, tok, texts, device, max_len=128, batch_size=64, amp_dtype=None)
                preds[tr][cname] = np.asarray([labels[i] for i in pred_ids])
            del mdl
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for kind in ("code_mixing", "informal"):
            orig_cov = cov_lookup[(kind, "original")]
            exp_cov = cov_lookup[(kind, "expanded")]
            for mname in ["logreg", "svm", "bilstm"] + tr_models:
                if mname == "bilstm":
                    cln_f1 = lstm_by_cond["clean"]
                    ori_f1 = lstm_by_cond[f"{kind}_original"]
                    exp_f1 = lstm_by_cond[f"{kind}_expanded"]
                else:
                    cln_f1 = score(ytest, preds[mname]["clean"])["macro_f1"]
                    ori_f1 = score(ytest, preds[mname][f"{kind}_original"])["macro_f1"]
                    exp_f1 = score(ytest, preds[mname][f"{kind}_expanded"])["macro_f1"]
                rows.append(
                    {
                        "language": language,
                        "perturbation": kind,
                        "model": mname,
                        "original_lexicon_size": len(MIX[language] if kind == "code_mixing" else INFORMAL[language]),
                        "expanded_lexicon_size": len(
                            MIX_EXPANDED[language] if kind == "code_mixing" else INFORMAL_EXPANDED[language]
                        ),
                        "original_coverage_pct": orig_cov,
                        "expanded_coverage_pct": exp_cov,
                        "clean_macro_f1": cln_f1,
                        "original_l3_macro_f1": ori_f1,
                        "expanded_l3_macro_f1": exp_f1,
                        "original_drop": cln_f1 - ori_f1,
                        "expanded_drop": cln_f1 - exp_f1,
                    }
                )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "lexicon_expansion_comparison.csv", index=False)
    plot_lexicon_expansion(out_df, out_dir)
    (out_dir / "lexicon_expansion_metadata.json").write_text(
        json.dumps(
            {
                "purpose": "Evaluate training-frequency-expanded MIX & INFORMAL lexicons vs. original manual lexicons",
                "seed": SEED,
                "duration_seconds": round(time.time() - started, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Lexicon Expansion Comparison (Level 3) ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
