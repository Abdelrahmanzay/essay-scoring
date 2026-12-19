"""Essay scoring with hidden Markov models.

An HMM models word sequences, it does not output a score. So for each topic we
group essays into score bands and train one HMM per band. A new essay is run
through every HMM of its topic, and Bayes' rule turns the likelihoods into the
probability of each band. The prediction is the probability-weighted band score.

An HMM has no notion of how long an essay should be, so each band also gets a
normal distribution over log essay length: P(essay) = P(length) * P(words | HMM).
"""
from collections import Counter

import numpy as np

from .config import SEED
from .recurrent import MAX_LEN, tokenize

UNK, PAD = 0, -1


def build_vocab(texts, min_count):
    counts = Counter(t for text in texts for t in tokenize(text))
    return {w: i + 1 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= min_count))}


def encode(texts, vocab):
    """Padded matrix of word numbers. Rare words and most typos become UNK."""
    seqs = [[vocab.get(t, UNK) for t in tokenize(x)[:MAX_LEN]] or [UNK] for x in texts]
    out = np.full((len(seqs), max(map(len, seqs))), PAD)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


class HMM:
    """Discrete HMM trained with Baum-Welch (EM)."""

    def __init__(self, start, trans, emit):
        self.start, self.trans, self.emit = start, trans, emit

    @classmethod
    def fit(cls, obs, background, states, smoothing, rounds=12, seed=SEED):
        """background: word probabilities of the whole topic, used to smooth rare words."""
        rng = np.random.default_rng(seed)
        words = np.bincount(obs[obs >= 0], minlength=len(background)) + smoothing * background
        # Random changes make the states start out different from each other.
        emit = words * rng.uniform(0.5, 1.5, (states, len(background)))
        model = cls(rng.dirichlet(np.full(states, 5.0)), rng.dirichlet(np.full(states, 5.0), states),
                    emit / emit.sum(1, keepdims=True))
        for _ in range(rounds):
            start, trans, emit = model._expected_counts(obs)
            emit = emit + smoothing * background
            start, trans = start + 1, trans + 1
            model = cls(start / start.sum(), trans / trans.sum(1, keepdims=True),
                        emit / emit.sum(1, keepdims=True))
        return model

    def _forward(self, obs):
        """Scaled forward pass: state probabilities and the scale at every word."""
        mask = obs >= 0
        seen = self.emit.T[np.where(mask, obs, 0)]  # essays x words x states
        alpha, scale = np.zeros_like(seen), np.ones(obs.shape)
        for t in range(obs.shape[1]):
            now = (self.start if t == 0 else alpha[:, t - 1] @ self.trans) * seen[:, t]
            total = now.sum(1)
            scale[:, t] = np.where(mask[:, t], total, 1.0)
            alpha[:, t] = np.where(mask[:, t, None], now / total[:, None],
                                   alpha[:, t - 1] if t else 0)
        return mask, seen, alpha, scale

    def log_likelihood(self, obs):
        return np.log(self._forward(obs)[3]).sum(1)

    def _expected_counts(self, obs):
        """Backward pass plus the counts Baum-Welch needs."""
        mask, seen, alpha, scale = self._forward(obs)
        beta, trans = np.ones_like(alpha[:, 0]), np.zeros_like(self.trans)
        gamma = np.zeros_like(alpha)
        gamma[:, -1] = alpha[:, -1]
        for t in range(obs.shape[1] - 2, -1, -1):
            live = mask[:, t + 1, None]
            ahead = np.where(live, seen[:, t + 1] * beta / scale[:, t + 1, None], 0)
            trans += self.trans * (alpha[:, t].T @ ahead)
            beta = np.where(live, ahead @ self.trans.T, 1.0)
            gamma[:, t] = alpha[:, t] * beta
        emit = np.stack([np.bincount(obs[mask], gamma[..., k][mask], self.emit.shape[1])
                         for k in range(len(self.start))])
        return gamma[:, 0].sum(0), trans, emit


def make_bands(scores, smallest):
    """Join neighbouring scores until every band has enough essays to learn from."""
    bands, current = [], []
    for s in np.unique(scores):
        current.append(s)
        if np.isin(scores, current).sum() >= smallest:
            bands.append(current)
            current = []
    if current:
        bands[-1].extend(current)
    return bands


class HMMScorer:
    def __init__(self, states=4, smoothing=1000, temperature=10.0, smallest_band=60, min_count=5,
                 use_length=True):
        self.states, self.smoothing, self.temperature = states, smoothing, temperature
        self.smallest_band, self.min_count = smallest_band, min_count
        self.use_length = use_length

    def fit(self, frame):
        self.vocab = build_vocab(frame["text"], self.min_count)
        self.topics = {}
        for p, group in frame.groupby("essay_set"):
            obs, scores = encode(group["text"], self.vocab), group["score"].to_numpy()
            counts = np.bincount(obs[obs >= 0], minlength=len(self.vocab) + 1) + 0.01
            background = counts / counts.sum()
            size = np.log((obs >= 0).sum(1))
            models, values, prior, lengths = [], [], [], []
            for band in make_bands(scores, self.smallest_band):
                rows = np.isin(scores, band)
                models.append(HMM.fit(obs[rows], background, self.states, self.smoothing))
                values.append(group["target"].to_numpy()[rows].mean())
                prior.append(rows.mean())
                lengths.append((size[rows].mean(), size[rows].std() + 0.05))
            self.topics[int(p)] = (models, np.array(values), np.log(prior), np.array(lengths))
        return self

    def log_likelihoods(self, texts, sets):
        """Topic -> (row numbers, log essay lengths, essays x bands matrix)."""
        texts, sets, out = np.asarray(texts, dtype=object), np.asarray(sets), {}
        for p in np.unique(sets):
            rows = np.flatnonzero(sets == p)
            obs = encode(texts[rows], self.vocab)
            words = np.stack([m.log_likelihood(obs) for m in self.topics[int(p)][0]], 1)
            out[int(p)] = rows, np.log((obs >= 0).sum(1)), words
        return out

    def combine(self, likelihoods, size):
        """Bayes' rule. Words are not independent, so raw likelihoods are far too
        confident; dividing by a temperature corrects that."""
        out = np.zeros(size)
        for p, (rows, size, ll) in likelihoods.items():
            _, values, prior, lengths = self.topics[p]
            logits = ll / self.temperature + prior
            if self.use_length:
                mean, std = lengths.T
                logits += -0.5 * ((size[:, None] - mean) / std) ** 2 - np.log(std)
            prob = np.exp(logits - logits.max(1, keepdims=True))
            out[rows] = (prob / prob.sum(1, keepdims=True)) @ values
        return out

    def predict(self, texts, sets):
        return self.combine(self.log_likelihoods(texts, sets), len(texts))
