"""Features may only use what was known before tip-off."""

import numpy as np
import pandas as pd

from availability import add_availability, player_values
from features import ELO_START, FEATURES, add_elo, add_form


def build(games, box):
    return add_availability(add_form(add_elo(games.copy())), box)


def test_no_peeking_at_the_result_or_the_future(games, box):
    """Rewriting a game and everything after it must not change that game's features."""
    cut = 40
    before = build(games, box)
    g2, day = games.copy(), games.loc[cut, "date"]
    later = g2.index >= cut
    g2.loc[later & g2["played"], "home_pts"] = 200.0
    g2.loc[later & g2["played"], "away_pts"] = 50.0
    g2.loc[later & g2["played"], "home_win"] = 1.0
    b2 = box.copy()
    b2.loc[b2["date"] >= day, ["gmsc", "pm"]] = 99
    after = build(g2, b2)
    pd.testing.assert_frame_equal(before.loc[:cut, FEATURES], after.loc[:cut, FEATURES])
    # ...and the change does show up later, so the check above means something.
    assert not np.allclose(before.loc[cut + 5:, "elo_diff"], after.loc[cut + 5:, "elo_diff"])


def test_every_feature_is_filled_in_for_upcoming_games(features):
    upcoming = features[~features["played"]]
    assert len(upcoming) == 4
    assert upcoming[FEATURES].notna().all().all()


def test_elo_is_zero_sum_within_a_season(games):
    one = games[games["season"] == 2026].copy()
    g = add_elo(one)
    assert g.loc[0, "home_elo"] == ELO_START
    ratings = {}
    for r in g.itertuples():
        ratings[r.home], ratings[r.away] = r.home_elo, r.away_elo
    # Each game moves one team up exactly as much as the other goes down, so
    # pre-game ratings can only be off from the total by the last game's update.
    assert abs(np.mean(list(ratings.values())) - ELO_START) < 15


def test_back_to_back(games):
    g = add_form(games.copy())
    for side in ("home", "away"):
        assert ((g[f"{side}_rest"] == 0) == (g[f"{side}_b2b"] == 1)).all()


def test_player_value_before_a_game_ignores_that_game(box):
    p = player_values(box)
    first = p.groupby("player_id").head(1)
    assert (first["pre_value"] == 0).all()


def test_missing_star_lowers_the_lineup(games, box):
    last = games[games["played"]].iloc[-1]
    star = f"{last['home']}-0"
    sat = box[~((box["player_id"] == star) & (box["date"] == last["date"]))]
    full, short = build(games, box).loc[last.name], build(games, sat).loc[last.name]
    assert short["home_lineup"] < full["home_lineup"]
    assert short["lineup_change_diff"] < full["lineup_change_diff"]
