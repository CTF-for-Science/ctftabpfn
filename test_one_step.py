"""Run with: python -m pytest -c /dev/null -p no:cacheprovider test_one_step.py

A stub takes the place of TabPFN, so these tests need no GPU, weights or token.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import one_step
from features import COVARIATES, DAY, TARGET
from one_step import NAME, OneStepTabPFN, make_table, model_class

HERE = Path(__file__).parent


class StubRegressor:
    """Answers with a fixed nonlinear function of the row and its table, and records what it was given."""

    def __init__(self):
        self.asked = []

    def fit(self, rows, answers):
        self.rows, self.answers = rows, answers
        weights = np.random.default_rng(rows.shape[1]).normal(size=rows.shape[1])
        self.weights = weights / np.abs(weights).sum()
        return self

    def predict(self, rows, output_type):
        assert output_type == "median"
        self.asked.append(rows.copy())
        return self.answers.mean() + 5 * np.sin(rows @ self.weights)


@pytest.fixture
def fits(monkeypatch):
    """The stubs made during a test, one per table that was read."""
    made = []

    def make_stub(settings, **overrides):
        made.append(StubRegressor())
        made[-1].settings, made[-1].overrides = settings, overrides
        return made[-1]

    monkeypatch.setattr(one_step, "make_regressor", make_stub)
    return made


def random_series(rows, buildings=3, seed=0):
    data = np.random.default_rng(seed).uniform(0, 1, (rows, buildings, 5)).astype(np.float32)
    data[..., TARGET] += 290
    return data


def make_model(horizon, targets):
    model = OneStepTabPFN({"model": {"name": NAME}}, SimpleNamespace(horizon=horizon, few_shot=True))
    model.fit([None, targets])
    return model


def windows(data, first, horizon):
    lookback = np.stack([data[f - DAY : f] for f in first])
    covariates = np.stack([data[f : f + horizon][..., COVARIATES] for f in first]) if horizon > 1 else None
    return lookback, covariates


@pytest.mark.parametrize("with_covariates", [False, True])
def test_table_matches_the_data(with_covariates):
    data = random_series(8_832, 1)[:, 0]
    rows, answers = make_table(data, with_covariates)
    assert rows.shape == (8_736, 484 if with_covariates else 480)
    for i in (0, 1, 4_000, 8_735):
        step = i + 96
        for back in (1, 2, 95, 96):  # steps before the predicted one
            for channel in range(5):
                assert rows[i, (96 - back) * 5 + channel] == data[step - back, channel]
        if with_covariates:
            assert list(rows[i, 480:]) == [data[step, c] for c in (0, 1, 2, 4)]
        assert answers[i] == data[step, 3]


def test_one_step_forecast_asks_with_the_raw_day(fits):
    data = random_series(700)
    lookback, _ = windows(data, [400, 500], 1)
    forecast = make_model(1, data[:300]).predict(lookback, None, np.arange(3))
    assert forecast.shape == (2, 1, 3)
    for b, stub in enumerate(fits):
        np.testing.assert_array_equal(stub.rows, make_table(data[:300, b], False)[0])
        np.testing.assert_array_equal(stub.asked[0], lookback[:, :, b].reshape(2, 480))


def test_day_ahead_forecast_rolls_over_its_own_predictions(fits):
    data = random_series(700)
    lookback, covariates = windows(data[:, [1]], [400], DAY)
    forecast = make_model(DAY, data[:300]).predict(lookback, covariates, np.array([1]))
    asked = fits[0].asked
    assert len(asked) == DAY
    known = data[304:496, 1].copy()  # the day before the forecast and the day to forecast
    known[DAY:, TARGET] = forecast[0, :, 0]
    for step in range(DAY):
        np.testing.assert_array_equal(asked[step][0, :480], known[step : step + DAY].ravel())
        np.testing.assert_array_equal(asked[step][0, 480:], covariates[0, step, 0])


def test_forecast_does_not_use_later_covariates(fits):
    data = random_series(700)
    lookback, covariates = windows(data, [400], DAY)
    changed = covariates.copy()
    changed[:, 40:] += 1
    model = make_model(DAY, data[:300])
    before, after = (model.predict(lookback, c, np.arange(3)) for c in (covariates, changed))
    np.testing.assert_array_equal(before[:, :40], after[:, :40])
    assert np.all(before[:, 40] != after[:, 40])


@pytest.mark.parametrize("horizon", [1, DAY])
def test_forecast_does_not_depend_on_batching(fits, horizon):
    data = random_series(700)
    lookback, covariates = windows(data, [400, 433, 500], horizon)
    whole = make_model(horizon, data[:300]).predict(lookback, covariates, np.arange(3))
    for w in range(3):
        for b in range(3):
            some = None if covariates is None else covariates[w : w + 1, :, b : b + 1]
            # A shard holds only its own buildings, under local indices
            alone = make_model(horizon, data[:300, b : b + 1]).predict(lookback[w : w + 1, :, b : b + 1], some, [0])
            np.testing.assert_allclose(alone[0, :, 0], whole[w, :, b], atol=1e-3)


def test_exact_and_noisy_weather_share_a_table(fits):
    data = random_series(700)
    lookback, exact = windows(data[:, [2]], [400, 500], DAY)
    noisy = exact + np.array([0.1, 0.1, 0.1, 0], dtype=np.float32)
    model = make_model(DAY, data[:300])
    together = model.predict(lookback, [exact, noisy], np.array([2]))
    apart = [model.predict(lookback, c, np.array([2])) for c in (exact, noisy)]
    assert len(fits) == 1
    assert np.abs(apart[0] - apart[1]).max() > 1e-3
    for a, b in zip(together, apart, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-3)


def test_a_table_is_read_once_per_building(fits):
    data = random_series(700)
    model = make_model(1, data[:300])
    for building in range(3):  # the runner's order with predict_buildings: 1
        for first in ([400, 401], [402, 403]):
            model.predict(windows(data, first, 1)[0][:, :, [building]], None, np.array([building]))
    assert len(fits) == 3


def test_inputs_are_not_modified(fits):
    data = random_series(700)
    lookback, covariates = windows(data, [400], DAY)
    copies = data.copy(), lookback.copy(), covariates.copy()
    for array in (data, lookback, covariates):
        array.flags.writeable = False
    make_model(DAY, data[:300]).predict(lookback, covariates, np.arange(3))
    for array, copy in zip((data, lookback, covariates), copies, strict=True):
        np.testing.assert_array_equal(array, copy)


def test_config_settings_reach_the_regressor(fits):
    wanted = {"version": "v2", "n_estimators": 3, "device": "cpu", "seed": 7}
    data = random_series(300)
    model = OneStepTabPFN({"model": {"name": NAME, **wanted}}, SimpleNamespace(horizon=1, few_shot=True))
    model.fit([None, data])
    model.predict(windows(data, [200], 1)[0], None, np.array([0]))
    assert fits[0].settings == wanted
    assert fits[0].overrides == {"fit_mode": "fit_with_cache", "ignore_pretraining_limits": False}


def test_zero_shot_groups_are_refused():
    with pytest.raises(ValueError, match="zero-shot"):
        OneStepTabPFN({"model": {"name": NAME}}, SimpleNamespace(horizon=1, few_shot=False))


@pytest.mark.parametrize("folder", ["config", "tuning_config"])
def test_configs_choose_the_right_model(folder):
    paths = sorted((HERE / folder).glob("config_buildings_*.yaml"))
    assert len(paths) == 6
    for path in paths:
        few_shot = "_fs_" in path.name
        assert (model_class(path) is OneStepTabPFN) == few_shot
        if few_shot:
            assert yaml.safe_load(path.read_text())["model"]["predict_buildings"] == 1
