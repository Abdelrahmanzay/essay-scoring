"""Load ASAP, clean the text, scale the scores and create a fixed split."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RAW_FILE, SCORE_RANGE, SEED, SPLIT_FILE


def clean_text(text):
    """Undo the anonymisation tags (@PERSON1 -> person), straighten quotes, tidy spaces."""
    text = str(text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'})
    text = re.sub(r"@([A-Za-z]+)\d*", lambda m: m.group(1).lower(), text)
    return re.sub(r"\s+", " ", text).strip()


def scale(score, set_id):
    """Rubric score -> 0..1, so all eight topics share one target."""
    low, high = SCORE_RANGE[int(set_id)]
    return (score - low) / (high - low)


def unscale(value, set_id):
    """0..1 -> nearest whole rubric score, clipped to the valid range."""
    low, high = SCORE_RANGE[int(set_id)]
    return int(min(high, max(low, int(low + float(value) * (high - low) + 0.5))))


def load_essays(path=RAW_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m scripts.download_data")
    df = pd.read_csv(path, sep="\t", encoding="cp1252", encoding_errors="replace")
    df = df.dropna(subset=["essay", "domain1_score"])
    df = df.rename(columns={"domain1_score": "score"})
    # The same essay in both train and test would leak the answer.
    df = df.drop_duplicates(subset=["essay"])
    df["text"] = df["essay"].map(clean_text)
    df["score"] = df["score"].astype(int)
    df["target"] = [scale(s, p) for s, p in zip(df["score"], df["essay_set"])]
    return df[["essay_id", "essay_set", "text", "score", "target"]].reset_index(drop=True)


def make_split(df):
    """70% train, 15% validation, 15% test, balanced by topic and score level."""
    strata = df["essay_set"].astype(str) + "_" + (df["target"] * 3).round().astype(int).astype(str)
    counts = strata.value_counts()
    strata = strata.where(strata.map(counts) >= 10, df["essay_set"].astype(str) + "_rare")
    strata = strata.where(strata.map(strata.value_counts()) >= 10, "rare")
    train, rest = train_test_split(df.index, test_size=0.30, random_state=SEED, stratify=strata)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=strata[rest])
    split = pd.Series("train", index=df.index)
    split[val], split[test] = "val", "test"
    return split


def load_split():
    """Return train, val and test frames. The split is saved so all models share it."""
    df = load_essays()
    if SPLIT_FILE.exists():
        saved = pd.read_csv(SPLIT_FILE).set_index("essay_id")["split"]
        df["split"] = df["essay_id"].map(saved)
        if df["split"].isna().any():
            raise ValueError("data/splits.csv does not match the data file")
    else:
        df["split"] = make_split(df)
        df[["essay_id", "split"]].to_csv(SPLIT_FILE, index=False)
    return tuple(df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))


class TargetScaler:
    """Standardise targets within each topic, using training essays only.

    Topic 8 scores sit in a narrow band of 0-60 while topic 3 uses all of 0-3.
    Without this step the loss would mostly ignore the narrow topics.
    """

    def __init__(self, mean, std):
        self.mean, self.std = mean, std  # lists indexed by topic number

    @classmethod
    def fit(cls, train):
        stats = train.groupby("essay_set")["target"].agg(["mean", "std"])
        return cls([0.0] + stats["mean"].tolist(), [1.0] + stats["std"].tolist())

    def transform(self, target, sets):
        sets = np.asarray(sets)
        return (np.asarray(target) - np.array(self.mean)[sets]) / np.array(self.std)[sets]

    def inverse(self, values, sets):
        sets = np.asarray(sets)
        return (values * np.array(self.std)[sets] + np.array(self.mean)[sets]).clip(0, 1)
