#!/usr/bin/env python3
"""Fine-tune a multilingual Transformer separately per language and evaluate robustness.
Requires: transformers, sentencepiece, torch, scikit-learn, pandas, regex, Unidecode.
Run one language at a time. Default model: bert-base-multilingual-cased.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from run_classical_comparison import perturb_text
from run_demo import SEED, clean_splits, load_data


def score(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y, p),
        "macro_precision": pr,
        "macro_recall": rc,
        "macro_f1": f1,
    }


class TokenDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(pad_token_id: int):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, item in enumerate(batch):
            seq = item["input_ids"]
            L = len(seq)
            ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        out = {"input_ids": ids, "attention_mask": mask}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out

    return collate


def tokenize_texts(tokenizer, texts, max_len: int):
    return tokenizer(list(texts), truncation=True, max_length=max_len)


def predict(model, tokenizer, texts, device, max_len: int, batch_size: int, amp_dtype=None):
    enc = tokenize_texts(tokenizer, texts, max_len)
    # Sort by length for faster inference with dynamic padding, then restore original order.
    order = sorted(range(len(texts)), key=lambda i: len(enc["input_ids"][i]))
    sorted_enc = {
        "input_ids": [enc["input_ids"][i] for i in order],
        "attention_mask": [enc["attention_mask"][i] for i in order],
    }
    loader = DataLoader(
        TokenDataset(sorted_enc),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )
    sorted_preds = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
            sorted_preds.extend(logits.argmax(1).cpu().numpy().tolist())
    out = np.empty(len(texts), dtype=np.int64)
    for orig_idx, pred_id in zip(order, sorted_preds):
        out[orig_idx] = pred_id
    return out


def maybe_stratified_cap(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if max_rows > 0 and len(df) > max_rows:
        sub, _ = train_test_split(
            df, train_size=max_rows, random_state=seed, stratify=df["label"]
        )
        return sub.reset_index(drop=True)
    return df.reset_index(drop=True)


def infer_model_tag(model_name: str, explicit_tag: str | None = None) -> str:
    """Return a clean short identifier for output filenames and result rows."""
    if explicit_tag:
        return explicit_tag.strip()
    lower = model_name.lower()
    if "bert-base-multilingual" in lower or lower == "mbert":
        return "mbert"
    if "muril" in lower:
        return "muril"
    if "indic-bert" in lower or "indicbert" in lower:
        return "indicbert"
    return model_name.split("/")[-1].replace("-", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--output_dir", default="outputs/transformer")
    ap.add_argument("--language", required=True, choices=["English", "Hindi", "Marathi"])
    ap.add_argument("--model_name", default="bert-base-multilingual-cased")
    ap.add_argument("--model_tag", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--num_threads", type=int, default=6)
    ap.add_argument("--max_train_samples", type=int, default=0)
    ap.add_argument("--max_test_samples", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--no_amp", action="store_true", help="Disable CUDA automatic mixed precision")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    amp_dtype = None
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model_tag = infer_model_tag(args.model_name, args.model_tag)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / f"{model_tag}_{args.language.lower()}_checkpoint"

    print(
        f"Device: {device} | Threads: {torch.get_num_threads()} | Model: {args.model_name} ({model_tag}) | Lang: {args.language}",
        flush=True,
    )
    splits = load_data(args.data_dir)[args.language]
    clean, _ = clean_splits(splits)
    train = maybe_stratified_cap(clean["train"], args.max_train_samples, args.seed)
    val = clean["val"].reset_index(drop=True)
    test = maybe_stratified_cap(clean["test"], args.max_test_samples, args.seed)

    labels = sorted(train.label.astype(str).unique())
    label2id = {x: i for i, x in enumerate(labels)}

    started = time.time()
    val_history = []
    best_epoch = 0

    if args.eval_only:
        if not model_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found for --eval_only: {model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=len(labels),
            label2id=label2id,
            id2label={v: k for k, v in label2id.items()},
        ).to(device)

        train_enc = tokenize_texts(tokenizer, train.text.astype(str), args.max_length)
        y_train = [label2id[x] for x in train.label.astype(str)]
        loader = DataLoader(
            TokenDataset(train_enc, y_train),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=make_collate_fn(tokenizer.pad_token_id),
        )

        counts = np.bincount(np.asarray(y_train), minlength=len(labels))
        weights = torch.tensor((len(y_train) / (len(labels) * counts)).astype(np.float32), device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = len(loader) * args.epochs
        sched = get_linear_schedule_with_warmup(
            opt, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        best_val_f1 = -1.0
        val_y = val.label.astype(str).to_numpy()
        val_texts = val.text.astype(str).tolist()
        log_every = max(1, len(loader) // 5)

        for ep in range(args.epochs):
            model.train()
            total_loss = 0.0
            ep_start = time.time()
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
                        f"  Epoch {ep+1}/{args.epochs} step {step}/{len(loader)} "
                        f"avg_loss={total_loss/step:.4f} elapsed={time.time()-ep_start:.1f}s",
                        flush=True,
                    )

            val_pred_ids = predict(model, tokenizer, val_texts, device, args.max_length, args.eval_batch_size, amp_dtype=amp_dtype)
            val_pred = np.asarray([labels[i] for i in val_pred_ids])
            val_m = score(val_y, val_pred)
            val_history.append({"epoch": ep + 1, "val_macro_f1": val_m["macro_f1"], "val_accuracy": val_m["accuracy"]})
            print(
                f"Epoch {ep+1}/{args.epochs} val_Macro-F1={val_m['macro_f1']:.4f} val_acc={val_m['accuracy']:.4f}",
                flush=True,
            )
            if val_m["macro_f1"] > best_val_f1:
                best_val_f1 = val_m["macro_f1"]
                best_epoch = ep + 1
                model.save_pretrained(model_dir)
                tokenizer.save_pretrained(model_dir)
                print(f"  Saved best checkpoint (epoch {best_epoch}) to {model_dir}", flush=True)

        # Reload best validation checkpoint for test evaluation
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)

    ytrue = test.label.astype(str).to_numpy()
    conditions = [("clean", 0, test.text.astype(str).tolist())]
    kinds = ["spelling", "repetition", "code_mixing", "informal"]
    if args.language != "English":
        kinds.append("romanization")
    for kind in kinds:
        for sev in (1, 2, 3):
            texts = [
                perturb_text(t, kind, sev, args.language, args.seed + i * 43 + sev * 7)
                for i, t in enumerate(test.text.astype(str))
            ]
            conditions.append((kind, sev, texts))

    rows = []
    predrows = []
    for kind, sev, texts in conditions:
        pred_ids = predict(model, tokenizer, texts, device, args.max_length, args.eval_batch_size, amp_dtype=amp_dtype)
        pred = np.asarray([labels[i] for i in pred_ids])
        m = score(ytrue, pred)
        rows.append(
            {
                "model": model_tag,
                "language": args.language,
                "perturbation": kind,
                "severity": sev,
                "n_train": len(train),
                "n_test": len(test),
                **m,
            }
        )
        for i, (gold, pr) in enumerate(zip(ytrue, pred)):
            predrows.append(
                {
                    "model": model_tag,
                    "language": args.language,
                    "perturbation": kind,
                    "severity": sev,
                    "test_row": i,
                    "gold": gold,
                    "prediction": pr,
                    "correct": bool(gold == pr),
                }
            )
        print(f"{kind:12s} severity={sev} Macro-F1={m['macro_f1']:.4f}", flush=True)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out / f"{model_tag}_{args.language.lower()}_results.csv", index=False)
    pd.DataFrame(predrows).to_csv(out / f"{model_tag}_{args.language.lower()}_predictions.csv", index=False)

    clean_f1 = float(res_df.loc[res_df["perturbation"] == "clean", "macro_f1"].iloc[0])
    deg_rows = []
    for _, r in res_df[res_df["perturbation"] != "clean"].iterrows():
        pf1 = float(r["macro_f1"])
        drop = clean_f1 - pf1
        deg_rows.append(
            {
                "model": model_tag,
                "language": args.language,
                "perturbation": r["perturbation"],
                "severity": int(r["severity"]),
                "clean_macro_f1": clean_f1,
                "perturbed_macro_f1": pf1,
                "absolute_macro_f1_drop": drop,
                "relative_drop_percent": 100.0 * drop / clean_f1 if clean_f1 else 0.0,
            }
        )
    pd.DataFrame(deg_rows).to_csv(out / f"{model_tag}_{args.language.lower()}_degradation.csv", index=False)

    meta = {
        "model_name": args.model_name,
        "model_tag": model_tag,
        "language": args.language,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "max_length": args.max_length,
        "learning_rate": args.lr,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "num_threads": torch.get_num_threads(),
        "train_examples": len(train),
        "val_examples": len(val),
        "test_examples": len(test),
        "full_cleaned_splits": args.max_train_samples == 0 and args.max_test_samples == 0,
        "best_epoch_by_val_macro_f1": best_epoch,
        "val_history": val_history,
        "seed": args.seed,
        "duration_seconds": round(time.time() - started, 1),
    }
    (out / f"{model_tag}_{args.language.lower()}_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Finished {len(res_df)} conditions in {round(time.time()-started, 1)}s", flush=True)


if __name__ == "__main__":
    main()
