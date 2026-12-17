import pytest

import odds


def test_implied_probability():
    assert odds.implied(-200) == pytest.approx(2 / 3)
    assert odds.implied(+200) == pytest.approx(1 / 3)


@pytest.mark.parametrize("ml", [-500, -116, 100, 105, 400])
def test_american_odds_round_trip(ml):
    assert odds.implied(odds.to_american(odds.implied(ml))) == pytest.approx(odds.implied(ml), abs=1e-3)


def fake_books(monkeypatch, books):
    items = [{"provider": {"name": name}, "homeTeamOdds": {"moneyLine": h}, "awayTeamOdds": {"moneyLine": a}, "spread": s}
             for name, h, a, s in books]

    class Resp:
        def json(self):
            return {"items": items}
    monkeypatch.setattr(odds.requests, "get", lambda *a, **k: Resp())


def test_books_on_both_sides_of_even_money(monkeypatch):
    """The bug that once faked a 5% profit: -116 and +100 used to average out to -1 or so."""
    fake_books(monkeypatch, [("A", -116, -104, -1), ("B", 100, -120, 1)])
    row = odds.game_odds("1")
    assert abs(row["home_ml"]) >= 100 and abs(row["away_ml"]) >= 100
    assert row["p_market"] == pytest.approx(0.5, abs=0.03)
    assert row["books"] == 2


def test_live_odds_and_broken_lines_are_skipped(monkeypatch):
    fake_books(monkeypatch, [("Good Book", -150, 130, -3), ("Good Book - Live Odds", -5000, 2000, -20),
                             ("Broken", 300, 300, 0)])
    row = odds.game_odds("1")
    assert row["books"] == 1 and row["spread"] == -3
