"""Fit both baselines. Settings are chosen on the validation set."""
import joblib

from aes.baseline import PerTopicModel
from aes.config import MODEL_DIR
from aes.data import load_split
from aes.features import feature_frame
from aes.metrics import mean_qwk, to_scores


def main():
    train, val, _ = load_split()
    print("sizes:", len(train), len(val), len(_))
    f_train, f_val = feature_frame(train["text"]), feature_frame(val["text"])

    def val_qwk(model):
        pred = to_scores(model.predict(val["text"], val["essay_set"], f_val), val["essay_set"])
        return mean_qwk(val["score"], pred, val["essay_set"])

    MODEL_DIR.mkdir(exist_ok=True)
    length = PerTopicModel("length").fit(train, f_train)
    print(f"length only: val QWK {val_qwk(length):.3f}")
    joblib.dump(length, MODEL_DIR / "length.joblib")

    best = None
    for depth in (2, 3, 4):
        for trees in (100, 200, 400):
            model = PerTopicModel("features", max_depth=depth, n_estimators=trees,
                                  learning_rate=0.05, min_samples_leaf=10).fit(train, f_train)
            score = val_qwk(model)
            print(f"features, depth {depth}, {trees} trees: val QWK {score:.3f}")
            if best is None or score > best[0]:
                best = (score, model)
    joblib.dump(best[1], MODEL_DIR / "features.joblib")
    print(f"kept {best[1].params}, val QWK {best[0]:.3f}")


if __name__ == "__main__":
    main()
