"""Fine-tune a transformer. The epoch with the best validation QWK is kept.

Uses a GPU when there is one. --freeze N keeps the embeddings and the first N
layers at their pretrained values, which makes CPU training affordable.
"""
import argparse
import time

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from aes.config import MODEL_DIR, SEED
from aes.data import TargetScaler, load_split
from aes.recurrent import batches
from aes.metrics import mean_qwk, to_scores
from aes.transformer import TransformerPredictor, autocast, collate, encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=16,
                    help="essays held in memory at once; lower it if memory runs out")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--freeze", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, _ = load_split()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    if args.freeze:
        for p in model.base_model.embeddings.parameters():
            p.requires_grad = False
        body = getattr(model.base_model, "transformer", None) or model.base_model.encoder
        for layer in body.layer[:args.freeze]:
            for p in layer.parameters():
                p.requires_grad = False
    seqs = encode(tokenizer, train["text"], train["essay_set"])
    targets = TargetScaler.fit(train)
    model.config.target_scaler = {"mean": targets.mean, "std": targets.std}
    target = torch.tensor(targets.transform(train["target"], train["essay_set"]),
                          dtype=torch.float32)
    lengths = [len(s) for s in seqs]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(batches(lengths, args.batch))
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    out, best = MODEL_DIR / "transformer", -1.0
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for step, rows in enumerate(batches(lengths, args.batch, rng), 1):
            optimizer.zero_grad()
            # Gradients add up over the micro-batches, so the step equals one full batch.
            for i in range(0, len(rows), args.micro):
                part = rows[i:i + args.micro]
                with autocast(device):
                    logits = model(**collate(tokenizer, [seqs[j] for j in part], device)).logits
                loss = torch.nn.functional.mse_loss(logits.squeeze(-1).float(),
                                                    target[part].to(device), reduction="sum")
                scaler.scale(loss / len(rows)).backward()
                total += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            if step % 100 == 0:
                print(f"  step {step}: loss {total / step / args.batch:.4f}, "
                      f"{time.time() - start:.0f}s", flush=True)
        predictor = TransformerPredictor.__new__(TransformerPredictor)
        predictor.targets = targets
        predictor.device, predictor.tokenizer, predictor.model = device, tokenizer, model.eval()
        pred = predictor.predict(val["text"], val["essay_set"])
        score = mean_qwk(val["score"], to_scores(pred, val["essay_set"]), val["essay_set"])
        print(f"epoch {epoch}: train loss {total / len(seqs):.4f}, val QWK {score:.3f}, "
              f"{time.time() - start:.0f}s", flush=True)
        if score > best:
            best = score
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
    print(f"best val QWK {best:.3f}")


if __name__ == "__main__":
    main()
