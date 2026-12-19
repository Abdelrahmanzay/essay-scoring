"""Bidirectional RNN, GRU or LSTM with attention. One network scores all topics.

The three architectures share every other part, so a comparison between them
measures the recurrent layer alone.

With n_features > 0 the network also receives the handcrafted features, so it
combines what it reads in the text with measures such as length and spelling.
"""
import re
from collections import Counter

import numpy as np
import torch
from torch import nn

from .data import TargetScaler
from .features import feature_frame

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:\"]")
PAD, UNK, MAX_LEN = 0, 1, 700


def tokenize(text):
    return TOKEN.findall(text.lower())


def build_vocab(texts, min_count=2):
    """Built from training essays only."""
    counts = Counter(t for text in texts for t in tokenize(text))
    words = sorted(w for w, c in counts.items() if c >= min_count)
    return {"<pad>": PAD, "<unk>": UNK, **{w: i + 2 for i, w in enumerate(words)}}


def encode(text, vocab):
    return [vocab.get(t, UNK) for t in tokenize(text)[:MAX_LEN]] or [UNK]


def reverse(x, mask):
    """Reverse each sequence but leave its padding at the end."""
    steps = torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1)
    index = torch.where(mask, mask.sum(1, keepdim=True) - 1 - steps, steps)
    return x.gather(1, index.unsqueeze(-1).expand_as(x))


CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class RecurrentScorer(nn.Module):
    def __init__(self, vocab_size, cell="lstm", embed_dim=100, hidden=96, topic_dim=16,
                 dropout=0.4, n_features=0):
        super().__init__()
        self.settings = dict(vocab_size=vocab_size, cell=cell, embed_dim=embed_dim, hidden=hidden,
                             topic_dim=topic_dim, dropout=dropout, n_features=n_features)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.topic = nn.Embedding(9, topic_dim)  # topics are numbered 1..8
        # Two one-way layers make a bidirectional one. Keeping them separate lets us
        # reverse each essay without its padding (and trains 10x faster than packing).
        self.forward_rnn = CELLS[cell](embed_dim, hidden, batch_first=True)
        self.backward_rnn = CELLS[cell](embed_dim, hidden, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(4 * hidden + topic_dim + n_features, 64),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 9))

    def forward(self, ids, topics, features=None, return_attention=False):
        mask = ids != PAD
        words = self.drop(self.embed(ids))
        left_to_right, _ = self.forward_rnn(words)
        right_to_left, _ = self.backward_rnn(reverse(words, mask))
        states = torch.cat([left_to_right, reverse(right_to_left, mask)], dim=2)
        # Attention: one weight per word, summing to 1 over the real words.
        weights = self.attention(states).squeeze(-1).masked_fill(~mask, -1e9).softmax(1)
        attended = (weights.unsqueeze(-1) * states).sum(1)
        average = (states * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        summary = self.drop(torch.cat([attended, average, self.topic(topics)], dim=1))
        if features is not None:
            summary = torch.cat([summary, features], dim=1)
        # One output per topic; pick the one that belongs to each essay.
        score = self.head(summary).gather(1, topics.unsqueeze(1)).squeeze(1)
        return (score, weights) if return_attention else score


def pad(sequences):
    out = torch.full((len(sequences), max(map(len, sequences))), PAD, dtype=torch.long)
    for i, seq in enumerate(sequences):
        out[i, :len(seq)] = torch.tensor(seq)
    return out


def batches(lengths, size, rng=None):
    """Group essays of similar length so little time goes to padding."""
    noise = rng.uniform(0.9, 1.1, len(lengths)) if rng is not None else 1.0
    order = np.argsort(np.asarray(lengths) * noise)
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


class FeatureScaler:
    """Standardise features within each topic, using training essays only."""

    def __init__(self, mean, std):
        self.mean, self.std = torch.as_tensor(mean), torch.as_tensor(std)

    @classmethod
    def fit(cls, features, sets):
        groups = features.groupby(np.asarray(sets))
        blank = np.zeros((1, features.shape[1]))
        mean = np.vstack([blank, groups.mean().to_numpy()])
        std = np.vstack([blank + 1, groups.std().to_numpy() + 1e-6])
        return cls(mean.astype("float32"), std.astype("float32"))

    def transform(self, features, sets):
        x = torch.tensor(features.to_numpy(dtype="float32"))
        sets = torch.as_tensor(np.asarray(sets))
        return ((x - self.mean[sets]) / self.std[sets]).clamp(-4, 4)


class RecurrentPredictor:
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.vocab = saved["vocab"]
        self.model = RecurrentScorer(**saved["settings"])
        self.model.load_state_dict(saved["state"])
        self.model.eval()
        self.targets = TargetScaler(*saved["targets"])
        self.features = FeatureScaler(*saved["features"]) if saved["features"] else None

    @torch.inference_mode()
    def predict(self, texts, sets):
        seqs = [encode(t, self.vocab) for t in texts]
        sets, out = np.asarray(sets), np.zeros(len(seqs))
        extra = self.features.transform(feature_frame(texts), sets) if self.features else None
        for rows in batches([len(s) for s in seqs], 64):
            out[rows] = self.model(pad([seqs[i] for i in rows]), torch.tensor(sets[rows]),
                                   None if extra is None else extra[rows]).numpy()
        return self.targets.inverse(out, sets)
