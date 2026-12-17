"""The trained model as a small JSON file.

A logistic regression is just one weight per feature plus an intercept, so
the weights are stored as plain numbers. Unlike a pickle, the file works with
any scikit-learn version and every retrain shows up as a readable diff.

The same log-odds also give a predicted winning margin: each unit is worth
`points_per_logit` points. That scores as well as a separate margin model
and can't contradict the win probability.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "model.json"


@dataclass
class LinearModel:
    features: list[str]
    weights: list[float]        # on raw (unscaled) feature values
    intercept: float
    points_per_logit: float
    trained_through: str        # date of the last game in the training data
    games: int

    @classmethod
    def from_pipeline(cls, pipe, features: list[str], train: pd.DataFrame) -> LinearModel:
        """Unpack a fitted StandardScaler + LogisticRegression pipeline."""
        scaler, lr = pipe[0], pipe[-1]
        w = lr.coef_[0] / scaler.scale_
        return cls(features=list(features), weights=[float(v) for v in w],
                   intercept=float(lr.intercept_[0] - np.dot(w, scaler.mean_)),
                   points_per_logit=points_per_logit(pipe.decision_function(train[features]),
                                                     train["home_pts"] - train["away_pts"]),
                   trained_through=str(train["date"].max().date()), games=len(train))

    def logit(self, df: pd.DataFrame) -> np.ndarray:
        return (df[self.features].to_numpy(dtype=float) * np.array(self.weights)).sum(axis=1) + self.intercept

    def p_home(self, df: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self.logit(df)))

    def margin(self, df: pd.DataFrame) -> np.ndarray:
        """Expected home margin in points (negative means the away team wins)."""
        return self.points_per_logit * self.logit(df)

    def save(self, path: Path = MODEL_FILE) -> None:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> LinearModel:
        return cls(**json.loads(path.read_text()))


def points_per_logit(logits, margins) -> float:
    """Least-squares slope (through zero) of the final margin on the log-odds."""
    z, m = np.asarray(logits, dtype=float), np.asarray(margins, dtype=float)
    return float(z @ m / (z @ z))
