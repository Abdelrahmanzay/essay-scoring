"""Train the HMM scorer. Settings are chosen on the validation set."""
import time

import joblib

from aes.config import MODEL_DIR
from aes.data import load_split
from aes.hmm import HMMScorer
from aes.metrics import mean_qwk, to_scores


TEMPERATURES = (0.5, 1, 2, 3, 5, 10, 20, 50)


def main():
    train, val, _ = load_split()
    best = None
    for states in (1, 2, 4, 8):
        for smoothing in (1000, 3000, 10000, 30000):
            start = time.time()
            model = HMMScorer(states, smoothing).fit(train)
            ll = model.log_likelihoods(val["text"], val["essay_set"])
            model.use_length = False
            words_only = max(mean_qwk(val["score"], to_scores(model.combine(ll, len(val)),
                                                              val["essay_set"]), val["essay_set"])
                             for model.temperature in TEMPERATURES)
            model.use_length, top = True, (-1, None)
            for model.temperature in TEMPERATURES:
                pred = to_scores(model.combine(ll, len(val)), val["essay_set"])
                top = max(top, (mean_qwk(val["score"], pred, val["essay_set"]), model.temperature))
            score, model.temperature = top
            print(f"{states} states, smoothing {smoothing}: val QWK {score:.3f} "
                  f"(temperature {model.temperature}), without length {words_only:.3f}, "
                  f"{time.time() - start:.0f}s", flush=True)
            # One state ignores word order, so it is only a reference point.
            if states > 1 and (best is None or score > best[0]):
                best = (score, model)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best[1], MODEL_DIR / "hmm.joblib")
    print(f"kept {best[1].states} states, smoothing {best[1].smoothing}, "
          f"temperature {best[1].temperature}, val QWK {best[0]:.3f}")


if __name__ == "__main__":
    main()
