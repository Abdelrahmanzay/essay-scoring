"""Change test essays in ways a human grader would notice and see how scores move.

Values are the mean change in predicted score, in percent of the full scale.
"""
import json

import numpy as np

from aes.config import ROOT, SEED
from aes.data import load_split
from aes.features import split_sentences
from aes.predictors import LABELS, available, load


def shuffle_words(text, rng):
    words = text.split()
    rng.shuffle(words)
    return " ".join(words)


def shuffle_sentences(text, rng):
    parts = split_sentences(text)
    rng.shuffle(parts)
    return " ".join(parts)


def main():
    _, _, test = load_split()
    test = test.groupby("essay_set").sample(40, random_state=SEED).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    sets = test["essay_set"].to_numpy()
    halves = [" ".join(t.split()[:len(t.split()) // 2]) for t in test["text"]]
    # Same score range, different topic: 1<->2 is not used because their ranges differ.
    swapped = np.array([{3: 4, 4: 3, 5: 6, 6: 5}.get(p, 0) for p in sets])
    edits = {
        "Words in random order": [shuffle_words(t, rng) for t in test["text"]],
        "Sentences in random order": [shuffle_sentences(t, rng) for t in test["text"]],
        "Second half deleted": halves,
        "First half pasted twice": [f"{h} {h}" for h in halves],
    }
    table = {}
    for name in available():
        model = load(name)
        base = model.predict(test["text"], sets)
        row = {k: float(100 * (model.predict(v, sets) - base).mean()) for k, v in edits.items()}
        rows = swapped > 0
        off = model.predict(test["text"][rows].tolist(), swapped[rows])
        row["Answer to a different topic (3-6)"] = float(100 * (off - base[rows]).mean())
        table[name] = row
        print(LABELS[name], {k: round(v, 1) for k, v in row.items()}, flush=True)
    (ROOT / "reports" / "robustness.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
