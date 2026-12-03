#!/usr/bin/env python3
"""Subword-aware Char-CNN + Word Hybrid BiLSTM ablation (addressing Limitation #2) vs. word-only BiLSTM."""
import copy
import json
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_classical_comparison import perturb_text
from run_demo import SEED, clean_splits, load_data
from run_lstm_comparison import build_vocab, encode, metrics, tokenize


def build_char_vocab(texts, max_chars: int = 400):
    """Build character vocabulary over NFC-normalized tokens for subword Char-CNN."""
    counts = Counter()
    for t in texts:
        for tok in tokenize(t):
            counts.update(tok)
    vocab = {"<pad>": 0, "<unk>": 1}
    for ch, _ in counts.most_common(max_chars - 2):
        vocab[ch] = len(vocab)
    return vocab


def encode_chars(texts, char_vocab: dict[str, int], max_len: int = 64, max_char_len: int = 20):
    """Encode each sentence into shape (N, max_len, max_char_len) of character IDs."""
    arr = np.zeros((len(texts), max_len, max_char_len), dtype=np.int64)
    for i, t in enumerate(texts):
        for j, tok in enumerate(tokenize(t)[:max_len]):
            cids = [char_vocab.get(ch, 1) for ch in tok[:max_char_len]]
            if cids:
                arr[i, j, : len(cids)] = cids
    return arr


class CharWordBiLSTM(nn.Module):
    """Bidirectional LSTM over concatenated word embeddings and multi-kernel 1D Char-CNN features."""

    def __init__(
        self,
        word_vocab_size: int,
        char_vocab_size: int,
        n_classes: int,
        word_emb_dim: int = 48,
        char_emb_dim: int = 24,
        char_filters: int = 16,
        hidden_size: int = 64,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.word_emb = nn.Embedding(word_vocab_size, word_emb_dim, padding_idx=0)
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(char_emb_dim, char_filters, kernel_size=k, padding=k // 2) for k in (2, 3, 4)]
        )
        token_dim = word_emb_dim + char_filters * len(self.convs)
        self.lstm = nn.LSTM(token_dim, hidden_size, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, word_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, char_len = char_ids.shape
        lengths = (word_ids != 0).sum(1).clamp(min=1).cpu()

        w_feat = self.word_emb(word_ids)
        c_flat = self.char_emb(char_ids.view(bsz * seq_len, char_len)).transpose(1, 2)
        c_pools = [torch.relu(conv(c_flat)).amax(dim=-1) for conv in self.convs]
        c_feat = torch.cat(c_pools, dim=-1).view(bsz, seq_len, -1)

        tok_repr = self.drop(torch.cat([w_feat, c_feat], dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(
            tok_repr, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        z = torch.cat([h[-2], h[-1]], dim=1)
        return self.fc(self.drop(z))


def train_eval_language(
    language: str,
    data_dir: str = "data",
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 256,
    max_len: int = 64,
    max_char_len: int = 20,
    seed: int = SEED,
):
    """Train CharWordBiLSTM on one language and evaluate clean + all Level-3 perturbations."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_data(data_dir)[language]
    clean, _ = clean_splits(ds)
    train, val, test = clean["train"], clean["val"], clean["test"]
    labels = sorted(train.label.astype(str).unique())
    lab2id = {v: i for i, v in enumerate(labels)}

    train_texts = train.text.astype(str).tolist()
    val_texts = val.text.astype(str).tolist()
    test_texts = test.text.astype(str).tolist()

    word_vocab = build_vocab(train_texts)
    char_vocab = build_char_vocab(train_texts)

    xtr_w = encode(train_texts, word_vocab, max_len=max_len)
    xtr_c = encode_chars(train_texts, char_vocab, max_len=max_len, max_char_len=max_char_len)
    xva_w = encode(val_texts, word_vocab, max_len=max_len)
    xva_c = encode_chars(val_texts, char_vocab, max_len=max_len, max_char_len=max_char_len)

    ytr = np.array([lab2id[v] for v in train.label.astype(str)])
    yva = val.label.astype(str).to_numpy()
    yte = test.label.astype(str).to_numpy()

    counts = np.bincount(ytr, minlength=len(labels))
    weights = torch.tensor((len(ytr) / (len(labels) * counts)).astype(np.float32), device=device)

    model = CharWordBiLSTM(len(word_vocab), len(char_vocab), len(labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(
        TensorDataset(torch.tensor(xtr_w), torch.tensor(xtr_c), torch.tensor(ytr)),
        batch_size=batch_size,
        shuffle=True,
    )

    def predict_texts(texts):
        w_arr = encode(texts, word_vocab, max_len=max_len)
        c_arr = encode_chars(texts, char_vocab, max_len=max_len, max_char_len=max_char_len)
        preds = []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(w_arr), 1024):
                wb = torch.tensor(w_arr[start : start + 1024], device=device)
                cb = torch.tensor(c_arr[start : start + 1024], device=device)
                preds.extend(model(wb, cb).argmax(1).cpu().numpy().tolist())
        return np.array([labels[i] for i in preds])

    started = time.time()
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for wb, cb, yb in loader:
            wb, cb, yb = wb.to(device), cb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(wb, cb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())

        val_pred = predict_texts(val_texts)
        val_f1 = metrics(yva, val_pred)["macro_f1"]
        print(
            f"CharWord {language} ep {ep+1}/{epochs} loss={total_loss/len(loader):.4f} val_Macro-F1={val_f1:.4f}",
            flush=True,
        )
        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = ep + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"CharWord {language} early stopping at ep {ep+1} (best={best_epoch})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    clean_pred = predict_texts(test_texts)
    clean_m = metrics(yte, clean_pred)

    rows = [
        {
            "model": "char_word_bilstm",
            "language": language,
            "perturbation": "clean",
            "severity": 0,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
            **clean_m,
        }
    ]
    kinds = ["spelling", "repetition", "code_mixing", "informal"]
    if language != "English":
        kinds.extend(["romanization", "romanization_phonetic"])
    for kind in kinds:
        for sev in (1, 2, 3):
            altered = [perturb_text(t, kind, sev, language, seed + i * 43 + sev * 7) for i, t in enumerate(test_texts)]
            pred = predict_texts(altered)
            m = metrics(yte, pred)
            rows.append(
                {
                    "model": "char_word_bilstm",
                    "language": language,
                    "perturbation": kind,
                    "severity": sev,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    **m,
                }
            )
    print(f"CharWord {language} finished in {time.time()-started:.1f}s (clean={clean_m['macro_f1']:.4f})", flush=True)
    return rows


def plot_word_vs_charword(cmp_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot clean & Level-3 Macro-F1 comparison: Word-only BiLSTM vs. Char-CNN + Word BiLSTM."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    sub_df = cmp_df[(cmp_df["severity"].isin([0, 3])) & (cmp_df["perturbation"] != "romanization_phonetic")].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), sharey=True)
    short_p = {
        "clean": "Clean",
        "spelling": "Spelling",
        "repetition": "Repetition",
        "code_mixing": "Code-Mix",
        "informal": "Informal",
        "romanization": "Romanization",
    }

    for ax, lang in zip(axes, ["English", "Hindi", "Marathi"]):
        sub = sub_df[sub_df["language"] == lang]
        perts = [p for p in ["clean", "spelling", "repetition", "code_mixing", "informal", "romanization"] if p in sub["perturbation"].values]
        sub = sub.set_index("perturbation")
        x = np.arange(len(perts))
        w = 0.36
        w_vals = [float(sub.loc[p, "word_bilstm_macro_f1"]) for p in perts]
        cw_vals = [float(sub.loc[p, "char_word_bilstm_macro_f1"]) for p in perts]

        b1 = ax.bar(x - w / 2, w_vals, w, label="Word-Only BiLSTM" if lang == "English" else None, color="#718096")
        b2 = ax.bar(x + w / 2, cw_vals, w, label="Char-CNN + Word BiLSTM" if lang == "English" else None, color="#2f855a")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_title(lang, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([short_p[p] for p in perts], rotation=22, ha="right")
        ax.set_ylim(0, 0.82)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Macro-F1 (Higher is Better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Limitation #2 Ablation: Word-Only BiLSTM vs. Char-CNN + Word Hybrid BiLSTM (Clean & Level 3)",
        fontsize=12.5,
        fontweight="bold",
        y=1.05,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "comparison_word_vs_charword_bilstm.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    started = time.time()
    out_dir = Path("outputs")
    cw_dir = out_dir / "char_word_bilstm"
    cw_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for lang in ("English", "Hindi", "Marathi"):
        all_rows.extend(train_eval_language(lang))
    cw_df = pd.DataFrame(all_rows)
    cw_df.to_csv(cw_dir / "char_word_bilstm_results.csv", index=False)

    # Pair against verified word-only BiLSTM results (and phonetic comparison where applicable)
    base_res = pd.read_csv(out_dir / "model_comparison_results.csv")
    word_df = base_res[base_res["model"] == "bilstm"].copy()
    if (out_dir / "phonetic_romanization_comparison.csv").exists():
        ph = pd.read_csv(out_dir / "phonetic_romanization_comparison.csv")
        ph_bi = ph[ph["model"] == "bilstm"].copy()
        ph_rows = pd.DataFrame(
            {
                "model": "bilstm",
                "language": ph_bi["language"],
                "perturbation": "romanization_phonetic",
                "severity": ph_bi["severity"],
                "macro_f1": ph_bi["phonetic_macro_f1"],
            }
        )
        word_df = pd.concat([word_df, ph_rows], ignore_index=True)

    word_map = word_df.set_index(["language", "perturbation", "severity"])["macro_f1"].to_dict()
    cmp_rows = []
    for _, r in cw_df.iterrows():
        key = (r["language"], r["perturbation"], int(r["severity"]))
        wf1 = float(word_map.get(key, np.nan))
        cf1 = float(r["macro_f1"])
        cmp_rows.append(
            {
                "language": r["language"],
                "perturbation": r["perturbation"],
                "severity": int(r["severity"]),
                "word_bilstm_macro_f1": wf1,
                "char_word_bilstm_macro_f1": cf1,
                "gain_charword_minus_word": cf1 - wf1 if not np.isnan(wf1) else np.nan,
            }
        )
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(out_dir / "char_word_bilstm_comparison.csv", index=False)
    plot_word_vs_charword(cmp_df, out_dir)

    (cw_dir / "char_word_bilstm_metadata.json").write_text(
        json.dumps(
            {
                "architecture": "Char-CNN (kernels 2,3,4 x 16 filters, char_emb=24) + Word (emb=48) BiLSTM (hidden=64/dir)",
                "seed": SEED,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "duration_seconds": round(time.time() - started, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Clean & Level-3 Word BiLSTM vs Char+Word BiLSTM ===")
    print(cmp_df[cmp_df["severity"].isin([0, 3])].to_string(index=False))


if __name__ == "__main__":
    main()
