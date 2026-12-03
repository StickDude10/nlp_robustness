#!/usr/bin/env python3
"""Word-level BiLSTM full-split robustness comparison with packed sequences and validation early stopping."""
import argparse
import copy
import json
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import regex as reg
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_classical_comparison import perturb_text
from run_demo import SEED, clean_splits, load_data


TOKEN_RE = reg.compile(r"[\p{L}\p{M}\p{N}_]+|[^\s\p{L}\p{M}\p{N}_]")


def tokenize(s):
    """Tokenize text while keeping Unicode combining marks attached to base letters."""
    return TOKEN_RE.findall(unicodedata.normalize("NFC", str(s)).lower())


def build_vocab(texts, max_vocab=40000):
    c = Counter()
    for t in texts:
        c.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, _ in c.most_common(max_vocab - 2):
        vocab[w] = len(vocab)
    return vocab


def encode(texts, vocab, max_len=64):
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(t)[:max_len]]
        if ids:
            arr[i, : len(ids)] = ids
    return arr


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, n_classes, emb_dim=64, hidden_size=64, dropout=0.35):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_size, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        lengths = (x != 0).sum(1).clamp(min=1).cpu()
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            e, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        z = torch.cat([h[-2], h[-1]], dim=1)
        return self.fc(self.drop(z))


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y, p),
        "macro_precision": pr,
        "macro_recall": rc,
        "macro_f1": f1,
    }


def train_and_eval_bilstm(
    language: str,
    data_dir: str = "data",
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 256,
    max_len: int = 64,
    emb_dim: int = 64,
    hidden_size: int = 64,
    lr: float = 0.002,
    seed: int = SEED,
    num_threads: int = 4,
    save_outputs: bool = True,
    output_dir: str = "outputs/lstm",
    conditions=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and num_threads > 0:
        torch.set_num_threads(num_threads)

    ds = load_data(data_dir)[language]
    clean, _ = clean_splits(ds)
    train, val, test = clean["train"], clean["val"], clean["test"]
    labels = sorted(train.label.astype(str).unique())
    lab2id = {v: i for i, v in enumerate(labels)}

    vocab = build_vocab(train.text.astype(str))
    xtr = encode(train.text.astype(str).tolist(), vocab, max_len=max_len)
    xva = encode(val.text.astype(str).tolist(), vocab, max_len=max_len)
    ytr = np.array([lab2id[v] for v in train.label.astype(str)])
    yva = val.label.astype(str).to_numpy()

    counts = np.bincount(ytr, minlength=len(labels))
    weights = (len(ytr) / (len(labels) * counts)).astype(np.float32)

    model = BiLSTM(len(vocab), len(labels), emb_dim=emb_dim, hidden_size=hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    loader = DataLoader(
        TensorDataset(torch.tensor(xtr), torch.tensor(ytr)),
        batch_size=batch_size,
        shuffle=True,
    )

    def predict_encoded(arr):
        preds = []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(arr), 1024):
                xb = torch.tensor(arr[start : start + 1024], device=device)
                logits = model(xb)
                preds.extend(logits.argmax(1).cpu().numpy().tolist())
        return np.array([labels[i] for i in preds])

    started = time.time()
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    val_history = []

    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()

        val_pred = predict_encoded(xva)
        val_m = metrics(yva, val_pred)
        val_history.append({"epoch": ep + 1, "val_macro_f1": val_m["macro_f1"], "loss": total / len(loader)})
        print(
            f"{language} seed={seed} epoch {ep+1}/{epochs} "
            f"loss={total/len(loader):.4f} val_Macro-F1={val_m['macro_f1']:.4f}",
            flush=True,
        )
        if val_m["macro_f1"] > best_val_f1 + 1e-4:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = ep + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"{language} seed={seed} early stopping at epoch {ep+1} (best={best_epoch})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    if conditions is None:
        conditions = [("clean", 0, test.text.astype(str).tolist())]
        kinds = ["spelling", "repetition", "code_mixing", "informal"]
        if language != "English":
            kinds.append("romanization")
        for kind in kinds:
            for sev in (1, 2, 3):
                texts = [
                    perturb_text(t, kind, sev, language, seed + i * 43 + sev * 7)
                    for i, t in enumerate(test.text.astype(str))
                ]
                conditions.append((kind, sev, texts))

    rows = []
    pred_rows = []
    ytrue = test.label.astype(str).to_numpy()
    for kind, sev, texts in conditions:
        pred = predict_encoded(encode(texts, vocab, max_len=max_len))
        m = metrics(ytrue, pred)
        rows.append(
            {
                "model": "bilstm",
                "language": language,
                "perturbation": kind,
                "severity": sev,
                "n_train": len(train),
                "n_test": len(test),
                **m,
            }
        )
        if save_outputs:
            for i, (gold, pr) in enumerate(zip(ytrue, pred)):
                pred_rows.append(
                    {
                        "model": "bilstm",
                        "language": language,
                        "perturbation": kind,
                        "severity": sev,
                        "test_row": i,
                        "gold": gold,
                        "prediction": pr,
                        "correct": bool(gold == pr),
                    }
                )
        print(f"{kind:12s} severity={sev} Macro-F1={m['macro_f1']:.4f}", flush=True)

    if save_outputs:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / f"lstm_{language.lower()}_results.csv", index=False)
        pd.DataFrame(pred_rows).to_csv(out / f"lstm_{language.lower()}_predictions.csv", index=False)
        (out / f"lstm_{language.lower()}_metadata.json").write_text(
            json.dumps(
                {
                    "model": "word-level bidirectional LSTM (pack_padded_sequence + val early stopping)",
                    "max_epochs": epochs,
                    "patience": patience,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "val_history": val_history,
                    "batch_size": batch_size,
                    "embedding_dim": emb_dim,
                    "hidden_size_per_direction": hidden_size,
                    "max_sequence_length": max_len,
                    "vocabulary_size": len(vocab),
                    "train_examples": len(train),
                    "val_examples": len(val),
                    "test_examples": len(test),
                    "device": str(device),
                    "seed": seed,
                    "duration_seconds": round(time.time() - started, 1),
                    "limitations": [
                        "Scratch-trained word-level BiLSTM without pretrained word embeddings.",
                        "Early stopping uses validation Macro-F1 with fixed architecture capacity.",
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Total seconds ({language}, seed={seed}): {round(time.time()-started, 1)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--output_dir", default="outputs/lstm")
    ap.add_argument("--language", default="English")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    train_and_eval_bilstm(
        language=args.language,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        max_len=args.max_len,
        emb_dim=args.emb_dim,
        hidden_size=args.hidden_size,
        seed=args.seed,
        save_outputs=True,
    )


if __name__ == "__main__":
    main()
