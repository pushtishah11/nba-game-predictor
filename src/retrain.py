"""Refit the live model on every finished game.

Usage:
    python src/retrain.py                 # refit now
    python src/retrain.py --max-age 7     # only if the model is over 7 days old

The daily job runs this with --max-age 7, so the model is refit about once a
week. Only the weights change; the features and the walk-forward results in
results/ come from train.py. If the new weights look wrong the old model is
kept, because nobody is watching when this runs.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from features import FEATURES, build
from model import MODEL_FILE, LinearModel
from train import FIRST_TRAIN_SEASON, logistic

warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

MAX_SHIFT = 0.05   # largest believable average change in win probability from one refit
CHECK_GAMES = 500  # recent games used to compare the old and new models


def fit(df: pd.DataFrame) -> LinearModel:
    train = df[df["played"] & (df["season"] >= FIRST_TRAIN_SEASON)]
    return LinearModel.from_pipeline(logistic().fit(train[FEATURES], train["home_win"]), FEATURES, train)


def is_stale(model: LinearModel, df: pd.DataFrame, max_age: int) -> bool:
    """Has it been at least max_age days of basketball since the last refit?"""
    latest = df.loc[df["played"], "date"].max()
    return model.features != FEATURES or (latest - pd.Timestamp(model.trained_through)).days >= max_age


def problem(old: LinearModel, new: LinearModel, df: pd.DataFrame) -> str | None:
    """A reason not to trust the new model, or None if it looks fine."""
    if not np.isfinite([*new.weights, new.intercept, new.points_per_logit]).all():
        return "weights are not finite"
    if new.games < old.games:
        return f"trained on fewer games than before ({new.games} vs {old.games})"
    recent = df[df["played"]].tail(CHECK_GAMES)
    if old.features == new.features:
        shift = float(np.abs(new.p_home(recent) - old.p_home(recent)).mean())
        if shift > MAX_SHIFT:
            return f"predictions moved by {shift:.1%} on average"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Refit the live model")
    ap.add_argument("--max-age", type=int, default=0, help="skip if the model is newer than this many days")
    args = ap.parse_args()

    df = build()
    old = LinearModel.load() if MODEL_FILE.exists() else None
    if old and not is_stale(old, df, args.max_age):
        print(f"Model is recent enough (trained through {old.trained_through})")
        return
    new = fit(df)
    why = problem(old, new, df) if old else None
    if why:
        # "::warning::" makes it show up on the GitHub Actions run page.
        print(f"::warning::Kept the old model: {why}")
        return
    new.save()
    print(f"Retrained on {new.games} games through {new.trained_through}"
          + (f" (was {old.trained_through})" if old else ""))


if __name__ == "__main__":
    main()
