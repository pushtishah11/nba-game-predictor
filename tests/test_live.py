"""The live record: picks are frozen once a game is over, and graded correctly."""

import pandas as pd
import pytest

import export
from injuries import lineup, play_prob
from performance import calibration, margin_miss, timeline

DAY = pd.Timestamp("2026-12-16")


def pick(p_home, p_market=None):
    return pd.DataFrame([{"date": DAY, "away": "Utah Jazz", "home": "Miami Heat", "p_home": p_home,
                          "p_market": float("nan") if p_market is None else p_market, "margin": 1.0}])


@pytest.fixture(autouse=True)
def log_file(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "LOG_FILE", tmp_path / "log.csv")


def test_pick_updates_until_the_game_is_over_then_freezes():
    key = export.game_key(pick(0.6))[0]
    export.update_log(pick(0.60, 0.7), set(), "t1")
    log = export.update_log(pick(0.65), set(), "t2")
    assert log["p_home"].tolist() == [0.65]
    assert log["p_market"].tolist() == [0.7]  # a line we've seen isn't lost
    log = export.update_log(pick(0.99), {key}, "t3")
    assert log["p_home"].tolist() == [0.65] and log["predicted_at"].tolist() == ["t2"]


def test_old_logs_without_new_columns_still_load():
    export.LOG_FILE.write_text("key,date,away,home,p_home,predicted_at\nk,2026-11-15,A,B,0.5,t0\n")
    log = export.update_log(pick(0.6), set(), "t1")
    assert len(log) == 2 and list(log.columns) == export.LOG_COLS


def test_tipoff_handles_time_zones():
    df = pd.DataFrame({"date": [DAY, pd.Timestamp("2026-04-01"), DAY], "start_et": ["7:30p", "7:30p", None]})
    assert export.tipoff_utc(df).dt.strftime("%Y-%m-%d %H:%M").tolist() == [
        "2026-12-17 00:30", "2026-04-01 23:30", "2026-12-16 17:00"]


def injury(status, back=None):
    return pd.Series({"status": status, "return_date": pd.Timestamp(back) if back else pd.NaT})


def test_play_probability():
    day = pd.Timedelta(days=1)
    assert play_prob(None, DAY, DAY) == 1
    assert play_prob(injury("Out"), DAY, DAY) == 0
    assert play_prob(injury("Out", "2026-12-15"), DAY, DAY) == 1  # due back already
    assert play_prob(injury("Day-To-Day"), DAY, DAY) == 0.5
    assert play_prob(injury("Day-To-Day"), DAY + 5 * day, DAY) == 1


def test_injured_star_is_replaced_by_the_bench():
    ids = [str(i) for i in range(10)]
    values = pd.DataFrame({"player": ids, "team": "Miami Heat", "date": DAY, "value": [20.0] + [5.0] * 9}, index=ids)
    report = pd.DataFrame([{"team": "Miami Heat", "player_id": "0", "player": "Star", "status": "Out",
                            "injury": "Knee", "return_date": pd.NaT}])
    total, missing = lineup("Miami Heat", DAY, DAY, {"Miami Heat": ids}, report, values, {"Miami Heat": DAY})
    assert total == 8 * 5.0
    assert [m["player"] for m in missing] == ["Star"] and missing[0]["new"]


def scored(n=40):
    df = pd.DataFrame({"date": [DAY + pd.Timedelta(days=i // 10) for i in range(n)],
                       "p_home": [0.75, 0.25] * (n // 2), "p_market": [0.6] * n, "margin": [8.0, -8.0] * (n // 2),
                       "spread": [-3.0] * n, "home_pts": [110.0] * n, "away_pts": [100.0] * n})
    df["home_won"] = df["home_pts"] > df["away_pts"]
    df["correct"] = (df["p_home"] >= 0.5) == df["home_won"]
    df["market_correct"] = (df["p_market"] >= 0.5) == df["home_won"]
    return df


def test_performance_numbers():
    t = timeline(scored())
    assert [r["games"] for r in t] == [20, 30, 40]
    assert (t[-1]["model"], t[-1]["market"]) == (20, 40)
    (b,) = calibration(scored())  # away picks count by the away team's chance
    assert (b["from"], b["games"], b["expected"], b["won"]) == (0.7, 40, 0.75, 0.5)
    assert margin_miss(scored()) == {"games": 40, "model": 10.0, "market": 7.0}
