import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import load_games  # noqa: E402

TEAMS = ["Boston Celtics", "Los Angeles Lakers", "Miami Heat", "Utah Jazz"]


@pytest.fixture
def games(tmp_path):
    """60 made-up games between four teams; the last four haven't been played."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        home, away = rng.choice(TEAMS, 2, replace=False)
        rows.append({"season": 2026 if i < 30 else 2027,
                     "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i + (200 if i >= 30 else 0)),
                     "start_et": "7:00p", "away": away, "away_pts": rng.integers(90, 110), "home": home,
                     "home_pts": rng.integers(110, 130) if i % 3 else rng.integers(70, 90),
                     "ot": None, "notes": None, "playoffs": False})
    df = pd.DataFrame(rows).astype({"home_pts": float, "away_pts": float})
    df.loc[df.index[-4:], ["home_pts", "away_pts"]] = np.nan
    path = tmp_path / "games.csv"
    df.to_csv(path, index=False)
    return load_games(path)


@pytest.fixture
def box(games):
    """Ten players per team per played game."""
    rng = np.random.default_rng(1)
    rows = []
    for g in games[games["played"]].itertuples():
        for team, opp in ((g.home, g.away), (g.away, g.home)):
            for n in range(10):
                rows.append({"season": g.season, "date": g.date, "espn_id": str(g.game_id), "team": team, "opp": opp,
                             "player_id": f"{team}-{n}", "player": f"{team} {n}", "starter": n < 5, "dnp": False,
                             "reason": None, "min": 24, "pts": 10, "gmsc": float(rng.normal(10 - n, 2)),
                             "pm": int(rng.normal(0, 8))})
    return pd.DataFrame(rows)


@pytest.fixture
def features(games, box):
    from availability import add_availability
    from features import add_elo, add_form
    return add_availability(add_form(add_elo(games.copy())), box)
