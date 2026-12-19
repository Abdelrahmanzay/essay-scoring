"""Fine-tuned transformer (DistilBERT by default) with a one-number output."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import TOPIC
from .data import TargetScaler
from .recurrent import batches

MAX_TOKENS = 512  # the limit of BERT-style models


def autocast(device):
    """Half precision where the hardware makes it faster."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    fast_cpu = getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=fast_cpu)


def encode(tokenizer, texts, sets):
    """Encode topic and essay as a pair, so one model can serve all topics."""
    return tokenizer([TOPIC[int(p)] for p in sets], list(texts),
                     truncation="only_second", max_length=MAX_TOKENS)["input_ids"]


def collate(tokenizer, sequences, device):
    batch = tokenizer.pad({"input_ids": sequences}, return_tensors="pt",
                          pad_to_multiple_of=64)  # few distinct shapes keep memory flat
    return {"input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device)}


class TransformerPredictor:
    def __init__(self, path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32).to(self.device).eval()
        self.targets = TargetScaler(**self.model.config.target_scaler)

    @torch.inference_mode()
    def predict(self, texts, sets):
        seqs, out = encode(self.tokenizer, texts, sets), np.zeros(len(texts))
        for rows in batches([len(s) for s in seqs], 16):
            batch = collate(self.tokenizer, [seqs[i] for i in rows], self.device)
            with autocast(self.device):
                logits = self.model(**batch).logits
            out[rows] = logits.squeeze(-1).float().cpu().numpy()
        return self.targets.inverse(out, sets)
