"""Score the test set with every trained model, then write tables and figures."""
import json

import matplotlib
import numpy as np
import pandas as pd

from aes.config import FIG_DIR, PRED_DIR, ROOT, SCORE_RANGE, SEED
from aes.data import load_split
from aes.metrics import mean_qwk, per_topic, to_scores
from aes.predictors import ARCHITECTURES, LABELS, available, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"hmm": "#eda100", "rnn": "#e87ba4", "gru": "#4a3aa7", "lstm": "#1baf7a",
          "transformer": "#2a78d6"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def interval(test, pred, rounds=500):
    """95% bootstrap interval for mean QWK, resampling essays within each topic."""
    rng = np.random.default_rng(SEED)
    true, sets = test["score"].to_numpy(), test["essay_set"].to_numpy()
    groups = [np.flatnonzero(sets == p) for p in np.unique(sets)]
    scores = []
    for _ in range(rounds):
        rows = np.concatenate([rng.choice(g, len(g)) for g in groups])
        scores.append(mean_qwk(true[rows], pred[rows], sets[rows]))
    return [float(x) for x in np.percentile(scores, [2.5, 97.5])]


def plot_overall(results):
    names = sorted(results, key=lambda n: results[n]["qwk"])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 0.8))
    for i, name in enumerate(names):
        r = results[name]
        low, high = r["qwk_95"]
        ax.barh(i, r["qwk"], color=COLORS.get(name, "#b4b2a9"), height=0.7)
        ax.plot([low, high], [i, i], color="#333333", lw=1.2)
        ax.text(max(high, r["qwk"]) + 0.01, i, f"{r['qwk']:.3f}", va="center")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Average QWK on the test set (line: 95% interval)")
    fig.savefig(FIG_DIR / "qwk_overall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_topics(results):
    results = {n: results[n] for n in ARCHITECTURES if n in results}
    if not results:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / len(results)
    for i, (name, r) in enumerate(results.items()):
        x = np.arange(8) + (i - (len(results) - 1) / 2) * width
        ax.bar(x, [r["per_topic"][p]["qwk"] for p in range(1, 9)], width * 0.92,
               color=COLORS[name], label=LABELS[name])
    ax.set_xticks(range(8), [f"Topic {p}" for p in range(1, 9)])
    ax.set_ylabel("QWK on the test set")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncols=len(results), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(FIG_DIR / "qwk_by_topic.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(name, test, pred):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    true, sets = test["score"].to_numpy(), test["essay_set"].to_numpy()
    for p, ax in zip(range(1, 9), axes.flat):
        t, y = true[sets == p], pred[sets == p]
        low, high = SCORE_RANGE[p]
        step = {7: 5, 8: 10}.get(p, 1)  # wide scales are grouped into bands
        n = int(np.ceil((high - low + (step == 1)) / step))
        grid = np.zeros((n, n), int)
        np.add.at(grid, (np.minimum((t - low) // step, n - 1), np.minimum((y - low) // step, n - 1)), 1)
        share = grid / np.maximum(grid.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        names = [str(low + i) if step == 1 else
                 f"{low + i * step}-{high if i == n - 1 else low + (i + 1) * step - 1}" for i in range(n)]
        ax.set_xticks(range(n), names, fontsize=7, rotation=45 if step > 1 else 0)
        ax.set_yticks(range(n), names, fontsize=7)
        for i, j in zip(*np.nonzero(grid)):
            ax.text(j, i, grid[i, j], ha="center", va="center", fontsize=7,
                    color="white" if share[i, j] > 0.55 else "black")
        ax.set_title(f"Topic {p}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Human")
    fig.suptitle(f"{LABELS[name]}: confusion matrices (counts, shaded by row share)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"confusion_{name}.png", dpi=140)
    plt.close(fig)


def main():
    _, _, test = load_split()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in available():
        raw = load(name).predict(test["text"], test["essay_set"])
        pred = to_scores(raw, test["essay_set"])
        pd.DataFrame({"essay_id": test["essay_id"], "essay_set": test["essay_set"],
                      "human": test["score"], "predicted": pred, "raw": raw.round(4)}
                     ).to_csv(PRED_DIR / f"{name}.csv", index=False)
        topics = per_topic(test["score"], pred, test["essay_set"])
        avg = {m: float(np.mean([t[m] for t in topics.values()])) for m in topics[1]}
        results[name] = {**avg, "qwk_95": interval(test, pred), "per_topic": topics}
        plot_confusion(name, test, pred)
        low, high = results[name]["qwk_95"]
        print(f"{LABELS[name]:22} QWK {avg['qwk']:.3f} [{low:.3f}, {high:.3f}]  "
              f"accuracy {avg['accuracy']:.3f}  within 1 {avg['within_1']:.3f}", flush=True)
    plot_overall(results)
    plot_topics(results)
    (ROOT / "reports" / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
