"""Train a bidirectional RNN, GRU or LSTM. The epoch with the best validation QWK is kept."""
import argparse
import gzip
import time
from pathlib import Path

import numpy as np
import torch

from aes.config import MODEL_DIR, SEED
from aes.data import TargetScaler, load_split
from aes.features import FEATURES, feature_frame
from aes.metrics import mean_qwk, to_scores
from aes.recurrent import (CELLS, FeatureScaler, RecurrentPredictor, RecurrentScorer, batches,
                           build_vocab, encode, pad)


def load_glove(path, vocab, dim=100):
    """Start from pretrained GloVe vectors where the word is known."""
    table = np.random.default_rng(SEED).normal(0, 0.1, (len(vocab), dim)).astype("float32")
    table[0], found = 0, 0
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            word, _, rest = line.partition(" ")
            if word in vocab and rest.count(" ") >= dim - 1:
                table[vocab[word]] = np.fromstring(rest, sep=" ", dtype="float32")
                found += 1
    print(f"GloVe covers {found} of {len(vocab)} words")
    return torch.from_numpy(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=CELLS, default="lstm")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--glove", type=Path, default=Path("data/glove-wiki-gigaword-100.gz"))
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--text-only", action="store_true", help="leave out handcrafted features")
    ap.add_argument("--dropout", type=float, default=0.4)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, _ = load_split()
    vocab = build_vocab(train["text"])
    targets, scaler, extra = TargetScaler.fit(train), None, None
    if not args.text_only:
        raw = feature_frame(train["text"])
        scaler = FeatureScaler.fit(raw, train["essay_set"])
        extra = scaler.transform(raw, train["essay_set"])
    model = RecurrentScorer(len(vocab), args.cell, dropout=args.dropout,
                            n_features=0 if args.text_only else len(FEATURES)).to(device)
    if args.glove.exists():
        model.embed.weight.data.copy_(load_glove(args.glove, vocab))
    else:
        print("GloVe file not found, starting from random word vectors")
    seqs = [encode(t, vocab) for t in train["text"]]
    topics = torch.tensor(train["essay_set"].to_numpy())
    target = torch.tensor(targets.transform(train["target"], train["essay_set"]),
                          dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    MODEL_DIR.mkdir(exist_ok=True)
    out = MODEL_DIR / f"{args.cell}{'_text' if args.text_only else ''}.pt"
    best, stale = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for rows in batches([len(s) for s in seqs], 32, rng):
            pred = model(pad([seqs[i] for i in rows]).to(device), topics[rows].to(device),
                         None if extra is None else extra[rows].to(device))
            loss = torch.nn.functional.mse_loss(pred, target[rows].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(rows)
        candidate = out.with_suffix(".tmp")
        torch.save({"vocab": vocab, "settings": model.settings,
                    "targets": (targets.mean, targets.std),
                    "features": (scaler.mean, scaler.std) if scaler else None,
                    "state": {k: v.cpu() for k, v in model.state_dict().items()}}, candidate)
        pred = RecurrentPredictor(candidate).predict(val["text"], val["essay_set"])
        score = mean_qwk(val["score"], to_scores(pred, val["essay_set"]), val["essay_set"])
        print(f"epoch {epoch}: train loss {total / len(seqs):.4f}, val QWK {score:.3f}, "
              f"{time.time() - start:.0f}s", flush=True)
        if score > best:
            best, stale = score, 0
            candidate.replace(out)
        else:
            stale += 1
            candidate.unlink()
            if stale >= args.patience:
                break
    print(f"best val QWK {best:.3f}")


if __name__ == "__main__":
    main()
