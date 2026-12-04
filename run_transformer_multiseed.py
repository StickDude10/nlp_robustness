#!/usr/bin/env python3
"""Multi-seed (42, 43, 44) uncertainty and 95% CI evaluation for mBERT and MuRIL across all 3 languages."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from run_classical_comparison import perturb_text, score
from run_demo import clean_splits, load_data
from run_transformer_comparison import TokenDataset, make_collate_fn, predict, tokenize_texts

SEEDS_ALL = [42, 43, 44]
EXTRA_SEEDS = [43, 44]
TASKS = [
    ("mbert", "bert-base-multilingual-cased", "English"),
    ("mbert", "bert-base-multilingual-cased", "Hindi"),
    ("mbert", "bert-base-multilingual-cased", "Marathi"),
    ("muril", "google/muril-base-cased", "Hindi"),
    ("muril", "google/muril-base-cased", "Marathi"),
]
MODEL_SHORT = {"mbert": "mBERT", "muril": "MuRIL"}


def train_and_eval_one_seed(
    model_tag: str,
    model_name: str,
    language: str,
    seed: int,
    data_splits,
    epochs: int = 2,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    max_length: int = 128,
    lr: float = 2e-5,
) -> pd.DataFrame:
    """Fine-tune one Transformer seed with CUDA AMP, keep best-val state in RAM, and evaluate test conditions in FP32."""
    started = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else None
    )

    clean, _ = clean_splits(data_splits)
    train = clean["train"].reset_index(drop=True)
    val = clean["val"].reset_index(drop=True)
    test = clean["test"].reset_index(drop=True)

    labels = sorted(train.label.astype(str).unique())
    label2id = {x: i for i, x in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label={v: k for k, v in label2id.items()},
    ).to(device)

    train_enc = tokenize_texts(tokenizer, train.text.astype(str), max_length)
    y_train = [label2id[x] for x in train.label.astype(str)]
    loader = DataLoader(
        TokenDataset(train_enc, y_train),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    counts = np.bincount(np.asarray(y_train), minlength=len(labels))
    weights = torch.tensor((len(y_train) / (len(labels) * counts)).astype(np.float32), device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    sched = get_linear_schedule_with_warmup(
        opt, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_f1 = -1.0
    best_epoch = 0
    best_state_cpu = None
    val_y = val.label.astype(str).to_numpy()
    val_texts = val.text.astype(str).tolist()
    log_every = max(1, len(loader) // 4)

    print(f"[{model_tag} | {language} | seed={seed}] Training on {device} (amp={amp_dtype})...", flush=True)
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        ep_t0 = time.time()
        for step, batch in enumerate(loader, 1):
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                loss = loss_fn(logits, batch["labels"].to(device))
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            total_loss += float(loss.item())
            if step % log_every == 0 or step == len(loader):
                print(
                    f"  ep {ep+1}/{epochs} step {step}/{len(loader)} loss={total_loss/step:.4f} ({time.time()-ep_t0:.1f}s)",
                    flush=True,
                )

        val_pred_ids = predict(model, tokenizer, val_texts, device, max_length, eval_batch_size, amp_dtype=None)
        val_pred = np.asarray([labels[i] for i in val_pred_ids])
        val_m = score(val_y, val_pred)
        print(f"  ep {ep+1}/{epochs} val_Macro-F1={val_m['macro_f1']:.4f}", flush=True)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = ep + 1
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state_cpu is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})

    ytrue = test.label.astype(str).to_numpy()
    test_texts = test.text.astype(str).tolist()
    conditions = [("clean", 0, test_texts)]
    kinds = ["spelling", "repetition", "code_mixing", "informal"]
    if language != "English":
        kinds.append("romanization")
    for kind in kinds:
        for sev in (1, 2, 3):
            texts = [
                perturb_text(t, kind, sev, language, seed + i * 43 + sev * 7)
                for i, t in enumerate(test_texts)
            ]
            conditions.append((kind, sev, texts))
    if language != "English":
        phon_texts = [
            perturb_text(t, "romanization_phonetic", 3, language, seed + i * 43 + 21)
            for i, t in enumerate(test_texts)
        ]
        conditions.append(("romanization_phonetic", 3, phon_texts))

    rows = []
    for kind, sev, texts in conditions:
        pred_ids = predict(model, tokenizer, texts, device, max_length, eval_batch_size, amp_dtype=None)
        pred = np.asarray([labels[i] for i in pred_ids])
        m = score(ytrue, pred)
        rows.append(
            {
                "seed": seed,
                "model": model_tag,
                "language": language,
                "perturbation": kind,
                "severity": sev,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                **m,
            }
        )
        print(f"  eval {kind:22s} sev={sev} Macro-F1={m['macro_f1']:.4f}", flush=True)

    del model, best_state_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[{model_tag} | {language} | seed={seed}] Done in {time.time()-started:.1f}s", flush=True)
    return pd.DataFrame(rows)


def load_seed42_transformer_rows() -> pd.DataFrame:
    """Load verified Seed-42 results for mBERT and MuRIL (primary + phonetic Romanization L3)."""
    frames = []
    seed42_files = [
        ("mbert", "English", Path("outputs/transformer/mbert_english_results.csv")),
        ("mbert", "Hindi", Path("outputs/transformer/mbert_hindi_results.csv")),
        ("mbert", "Marathi", Path("outputs/transformer/mbert_marathi_results.csv")),
        ("muril", "Hindi", Path("outputs/muril/muril_hindi_results.csv")),
        ("muril", "Marathi", Path("outputs/muril/muril_marathi_results.csv")),
    ]
    for mtag, lang, p in seed42_files:
        df = pd.read_csv(p)
        meta_p = p.parent / f"{mtag}_{lang.lower()}_metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        df["seed"] = 42
        df["best_epoch"] = int(meta.get("best_epoch_by_val_macro_f1", 2))
        df["best_val_macro_f1"] = float(meta["val_history"][df["best_epoch"].iloc[0] - 1]["val_macro_f1"]) if meta.get("val_history") else np.nan
        frames.append(df[["seed", "model", "language", "perturbation", "severity", "best_epoch", "best_val_macro_f1", "accuracy", "macro_precision", "macro_recall", "macro_f1"]])

    ph_path = Path("outputs/phonetic_romanization_comparison.csv")
    if ph_path.exists():
        ph = pd.read_csv(ph_path)
        ph_tr = ph[(ph["model"].isin(["mbert", "muril"])) & (ph["severity"] == 3)].copy()
        if not ph_tr.empty:
            frames.append(
                pd.DataFrame(
                    {
                        "seed": 42,
                        "model": ph_tr["model"],
                        "language": ph_tr["language"],
                        "perturbation": "romanization_phonetic",
                        "severity": 3,
                        "best_epoch": np.nan,
                        "best_val_macro_f1": np.nan,
                        "accuracy": np.nan,
                        "macro_precision": np.nan,
                        "macro_recall": np.nan,
                        "macro_f1": ph_tr["phonetic_macro_f1"],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def summarize_transformer_multiseed(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 3-seed mean, std, 95% CI, mean drop, and paired t-test p-values across seeds."""
    clean_lookup = (
        raw_df[raw_df["perturbation"] == "clean"]
        .set_index(["seed", "model", "language"])["macro_f1"]
        .to_dict()
    )
    df = raw_df.copy()
    df["clean_macro_f1"] = [clean_lookup[(int(r.seed), r.model, r.language)] for r in df.itertuples()]
    df["absolute_drop"] = df["clean_macro_f1"] - df["macro_f1"]

    summary_rows = []
    for (model, lang, pert, sev), grp in df.groupby(["model", "language", "perturbation", "severity"], sort=False):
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
                "macro_f1_ci95": f1_ci,
                "drop_mean": float(np.mean(drop_vals)),
                "drop_std": drop_std,
                "drop_ci95": drop_ci,
                "paired_ttest_pvalue": pval,
            }
        )
    return pd.DataFrame(summary_rows)


def plot_transformer_multiseed_ci(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot 3-seed (42–44) Clean Macro-F1 and key Level-3 drops with 95% CIs for mBERT & MuRIL."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    colors = {"mbert": "#c53030", "muril": "#6b46c1"}
    labels = {"mbert": "mBERT", "muril": "MuRIL"}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1, 1.55]})

    # Panel A: Clean 3-seed Macro-F1
    langs = ["English", "Hindi", "Marathi"]
    clean = summary_df[summary_df["perturbation"] == "clean"]
    x = np.arange(len(langs))
    w = 0.30
    for idx, m in enumerate(["mbert", "muril"]):
        for l_idx, lang in enumerate(langs):
            row = clean[(clean["model"] == m) & (clean["language"] == lang)]
            if row.empty:
                continue
            mean = float(row["macro_f1_mean"].iloc[0])
            ci = float(row["macro_f1_ci95"].iloc[0])
            xpos = x[l_idx] + (idx - 0.5) * w
            bar = axes[0].bar(
                xpos,
                mean,
                w,
                yerr=ci,
                capsize=4,
                label=labels[m] if (l_idx == 1) else None,
                color=colors[m],
                error_kw={"elinewidth": 1.3},
            )
            axes[0].text(xpos, mean + ci + 0.015, f"{mean:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("3-Seed Clean Macro-F1 (Seeds 42–44)", fontweight="bold", pad=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(langs)
    axes[0].set_ylim(0, 0.88)
    axes[0].set_ylabel("Macro-F1 (mean ± 95% CI)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_axisbelow(True)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Key Level-3 Drops (mBERT & MuRIL)
    specs = [
        ("Eng\nSpell", "English", "spelling"),
        ("Eng\nRep", "English", "repetition"),
        ("Hin\nUnidec", "Hindi", "romanization"),
        ("Hin\nPhonet", "Hindi", "romanization_phonetic"),
        ("Hin\nRep", "Hindi", "repetition"),
        ("Mar\nUnidec", "Marathi", "romanization"),
        ("Mar\nPhonet", "Marathi", "romanization_phonetic"),
        ("Mar\nRep", "Marathi", "repetition"),
        ("Mar\nCM", "Marathi", "code_mixing"),
    ]
    x2 = np.arange(len(specs))
    w2 = 0.34
    for idx, m in enumerate(["mbert", "muril"]):
        for s_idx, (_, lang, pert) in enumerate(specs):
            row = summary_df[
                (summary_df["model"] == m)
                & (summary_df["language"] == lang)
                & (summary_df["perturbation"] == pert)
                & (summary_df["severity"] == 3)
            ]
            if row.empty:
                continue
            mean = float(row["drop_mean"].iloc[0])
            ci = float(row["drop_ci95"].iloc[0])
            xpos = x2[s_idx] + (idx - 0.5) * w2
            axes[1].bar(
                xpos,
                mean,
                w2,
                yerr=ci,
                capsize=3,
                color=colors[m],
                error_kw={"elinewidth": 1.2},
            )
            axes[1].text(xpos, max(0.0, mean) + ci + 0.015, f"{mean:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    axes[1].set_title("3-Seed Level-3 Drop (Seeds 42–44)", fontweight="bold", pad=12)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([s[0] for s in specs], fontsize=9)
    axes[1].set_ylim(-0.03, 0.72)
    axes[1].axhline(0, color="#666666", linewidth=0.8)
    axes[1].set_ylabel("Macro-F1 Drop (mean ± 95% CI)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].set_axisbelow(True)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "comparison_transformer_multiseed_ci.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seeds", default="43,44")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()

    started = time.time()
    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "transformer_multiseed" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    extra_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    data = load_data(args.data_dir)

    extra_frames = []
    for mtag, mname, lang in TASKS:
        for seed in extra_seeds:
            run_csv = runs_dir / f"{mtag}_{lang.lower()}_seed{seed}.csv"
            if run_csv.exists():
                print(f"Resuming cached run: {run_csv}", flush=True)
                extra_frames.append(pd.read_csv(run_csv))
            elif not args.aggregate_only:
                df = train_and_eval_one_seed(mtag, mname, lang, seed, data[lang])
                df.to_csv(run_csv, index=False)
                extra_frames.append(df)

    s42_df = load_seed42_transformer_rows()
    raw_df = pd.concat([s42_df] + extra_frames, ignore_index=True)
    raw_df.to_csv(out_dir / "transformer_multiseed_raw.csv", index=False)

    summary_df = summarize_transformer_multiseed(raw_df)
    summary_df.to_csv(out_dir / "transformer_multiseed_summary.csv", index=False)
    plot_transformer_multiseed_ci(summary_df, out_dir)

    meta = {
        "purpose": "3-seed (42, 43, 44) uncertainty and 95% CI evaluation for mBERT and MuRIL",
        "seeds": sorted(raw_df["seed"].unique().astype(int).tolist()),
        "models": ["mbert", "muril"],
        "includes_phonetic_romanization_level3": True,
        "duration_seconds": round(time.time() - started, 1),
    }
    (out_dir / "transformer_multiseed_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Transformer 3-Seed Clean & Level-3 Summary ===")
    key = summary_df[(summary_df["perturbation"] == "clean") | (summary_df["severity"] == 3)]
    print(key[["model", "language", "perturbation", "n_seeds", "macro_f1_mean", "macro_f1_ci95", "drop_mean", "drop_ci95", "paired_ttest_pvalue"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
