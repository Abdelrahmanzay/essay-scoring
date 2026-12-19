"""One loader for every trained model. All have .predict(texts, sets) -> 0..1."""
import joblib

from .config import MODEL_DIR

LABELS = {"length": "Length only", "features": "Handcrafted features", "hmm": "HMM",
          "rnn_text": "BiRNN (text only)", "gru_text": "BiGRU (text only)",
          "lstm_text": "BiLSTM (text only)", "rnn": "BiRNN + features",
          "gru": "BiGRU + features", "lstm": "BiLSTM + features", "transformer": "DistilBERT"}

# The five architectures named in the project brief, each in its best version.
ARCHITECTURES = ["hmm", "rnn", "gru", "lstm", "transformer"]


def model_path(name):
    if name in ("length", "features", "hmm"):
        return MODEL_DIR / f"{name}.joblib"
    return MODEL_DIR / name if name == "transformer" else MODEL_DIR / f"{name}.pt"


def available():
    def exists(name):
        path = model_path(name)
        return (path / "config.json" if name == "transformer" else path).exists()
    return [name for name in LABELS if exists(name)]


def load(name):
    path = model_path(name)
    if path.suffix == ".joblib":
        return joblib.load(path)
    if path.suffix == ".pt":
        from .recurrent import RecurrentPredictor
        return RecurrentPredictor(path)
    from .transformer import TransformerPredictor
    return TransformerPredictor(path)
