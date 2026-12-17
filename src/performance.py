"""How the live picks are doing: running accuracy, calibration, and margin error.

Takes the scored prediction log (one row per finished game) and returns the
numbers behind the charts on the site's Results tab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_GAMES = 20  # running accuracy is mostly noise before this many games
BINS = [0.5, 0.6, 0.7, 0.8, 1.0]


def log_loss(p: pd.Series, won: pd.Series) -> float:
    p = p.clip(0.001, 0.999)
    return float(-np.log(np.where(won, p, 1 - p)).mean())


def timeline(scored: pd.DataFrame) -> list[dict]:
    """Running record after each day, model and market on the same games."""
    d = scored[scored["p_market"].notna()].sort_values("date")
    daily = d.groupby("date").agg(games=("correct", "size"), model=("correct", "sum"),
                                  market=("market_correct", "sum")).cumsum()
    return [{"date": str(day.date()), "games": int(r.games), "model": int(r.model), "market": int(r.market)}
            for day, r in daily.iterrows() if r.games >= MIN_GAMES]


def calibration(scored: pd.DataFrame) -> list[dict]:
    """Group picks by confidence: how often should they have won, and how often did they?"""
    conf = scored["p_home"].where(scored["p_home"] >= 0.5, 1 - scored["p_home"])
    out = []
    for lo, hi in zip(BINS, BINS[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            out.append({"from": lo, "to": hi, "games": int(m.sum()), "expected": round(float(conf[m].mean()), 4),
                        "won": round(float(scored.loc[m, "correct"].mean()), 4)})
    return out


def margin_miss(scored: pd.DataFrame) -> dict | None:
    """Average miss in points, on games with both a logged margin and a betting spread."""
    d = scored[scored["margin"].notna() & scored["spread"].notna()]
    if d.empty:
        return None
    actual = d["home_pts"] - d["away_pts"]
    return {"games": len(d), "model": round(float((d["margin"] - actual).abs().mean()), 1),
            "market": round(float((-d["spread"] - actual).abs().mean()), 1)}


def summarize(scored: pd.DataFrame) -> dict | None:
    if scored.empty:
        return None
    both = scored[scored["p_market"].notna()]
    return {"timeline": timeline(scored), "calibration": calibration(scored), "margin": margin_miss(scored),
            "log_loss": {"model": round(log_loss(both["p_home"], both["home_won"]), 4),
                         "market": round(log_loss(both["p_market"], both["home_won"]), 4)} if len(both) else None}
