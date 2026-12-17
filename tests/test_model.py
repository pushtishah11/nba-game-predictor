import numpy as np
import pytest

from explain import explain
from features import FEATURES
from model import LinearModel
from retrain import fit, is_stale, problem
from train import logistic


@pytest.fixture
def model(features):
    return fit(features)


def test_json_model_matches_scikit_learn(features, model, tmp_path):
    played = features[features["played"]]
    sk = logistic().fit(played[FEATURES], played["home_win"])
    model.save(tmp_path / "m.json")
    loaded = LinearModel.load(tmp_path / "m.json")
    np.testing.assert_allclose(loaded.p_home(features), sk.predict_proba(features[FEATURES])[:, 1])


def test_margin_never_contradicts_the_pick(features, model):
    assert model.points_per_logit > 0
    assert ((model.margin(features) > 0) == (model.p_home(features) > 0.5)).all()


def test_explanation_adds_up_to_the_prediction(features, model):
    for i, row in features[~features["played"]].iterrows():
        e = explain(row, model)
        p = model.p_home(features.loc[[i]])[0]
        assert e["final"] == pytest.approx(p, abs=1e-3)
        assert e["base"] + sum(s["delta"] for s in e["steps"]) == pytest.approx(p, abs=1e-3)


def test_retrains_only_when_old_enough(features, model):
    assert not is_stale(model, features, 7)
    model.trained_through = "2026-01-01"
    assert is_stale(model, features, 7)


def test_bad_retrain_is_rejected(features, model):
    assert problem(model, fit(features), features) is None
    broken = fit(features)
    broken.weights[0] = float("nan")
    assert "finite" in problem(model, broken, features)
    flipped = fit(features)
    flipped.weights = [-w for w in flipped.weights]
    flipped.intercept *= -1
    assert "moved" in problem(model, flipped, features)
    fewer = fit(features)
    fewer.games -= 1
    assert "fewer" in problem(model, fewer, features)
