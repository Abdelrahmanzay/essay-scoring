"""Two baselines, each fitted separately per topic.

length   : linear regression on essay length only
features : gradient boosting on all handcrafted features
"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .config import SEED
from .features import FEATURES, feature_frame

COLUMNS = {"length": ["log_words"], "features": FEATURES}


class PerTopicModel:
    def __init__(self, kind, **params):
        self.kind, self.params, self.models = kind, params, {}

    def _new(self):
        if self.kind == "length":
            return LinearRegression()
        return GradientBoostingRegressor(random_state=SEED, subsample=0.7, **self.params)

    def fit(self, frame, features=None):
        features = feature_frame(frame["text"]) if features is None else features
        sets = frame["essay_set"].to_numpy()
        for p in np.unique(sets):
            rows = sets == p
            self.models[int(p)] = self._new().fit(
                features.loc[rows, COLUMNS[self.kind]], frame["target"].to_numpy()[rows])
        return self

    def predict(self, texts, sets, features=None):
        """Predicted scores on the 0..1 scale."""
        features = feature_frame(texts) if features is None else features
        sets, out = np.asarray(sets), np.zeros(len(features))
        for p in np.unique(sets):
            rows = sets == p
            out[rows] = self.models[int(p)].predict(features.loc[rows, COLUMNS[self.kind]])
        return out.clip(0, 1)
