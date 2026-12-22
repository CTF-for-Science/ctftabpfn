"""Run in a Slurm job: sbatch gpu_job.sh -m pytest -c /dev/null -p no:cacheprovider test_tabpfn_ts.py

`-c /dev/null` skips the repository settings, which turn a deprecation warning inside tabpfn into an error.

The feature and leakage tests need no weights. The model tests use a GPU and the
weights named by TABPFN_TEST_VERSION (default v2).
"""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import tabpfn_ts
from features import COVARIATES, DAY, TARGET, segment_features, seasonal_periods
from tabpfn_ts import OCTDEC_START, TabPFNTS, build_tables


def synthetic(rows, buildings=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(rows)[:, None]
    day = np.sin(2 * np.pi * t / DAY + rng.uniform(0, 1, buildings))
    data = np.empty((rows, buildings, 5), dtype=np.float32)
    data[..., 0] = 80 * np.clip(day, 0, None)
    data[..., 1] = 200 * np.clip(day, 0, None) ** 2
    data[..., 2] = 278 + 4 * day + rng.normal(0, 0.3, data.shape[:2])
    data[..., 4] = np.repeat(rng.uniform(0, 1, (rows // 16 + 1, buildings)), 16, axis=0)[:rows]
    temperature = np.full(buildings, 293.0)
    for i in range(rows):
        temperature += 0.01 * (data[i, :, 2] - temperature) + 0.4 * data[i, :, 4]
        data[i, :, 3] = temperature
    return data


def group(horizon, few_shot):
    return SimpleNamespace(horizon=horizon, few_shot=few_shot)


def cut(data, first, horizon):
    back = np.stack([data[f - DAY : f] for f in first])
    cov = np.stack([data[f : f + horizon][..., COVARIATES] for f in first]) if horizon > 1 else None
    return back, cov


@pytest.mark.parametrize("rows", [DAY, 960])
def test_features_match_the_package(rows):
    from tabpfn_time_series.features import (
        AutoSeasonalFeature, CalendarFeature, FeatureTransformer, KnownCovariateLagFeature, RunningIndexFeature,
    )
    from tabpfn_time_series import TimeSeriesDataFrame

    data = synthetic(rows + DAY, 1)[:, 0]
    first = 40  # start inside a day
    steps = OCTDEC_START + first + np.arange(rows + DAY)
    names = ["dif", "dir", "out", "u"]
    # Any non-leap year works: weekday features are switched off.
    time = pd.Timestamp("2023-01-01") + pd.to_timedelta(steps * 15, unit="min")
    frame = pd.DataFrame(data[:, COVARIATES].astype(float), columns=names)
    frame["timestamp"], frame["item_id"], frame["target"] = time, 0, data[:, TARGET].astype(float)
    past, future = frame[:rows].copy(), frame[rows:].copy()
    future["target"] = np.nan
    calendar = CalendarFeature(
        components=["year"], seasonal_features={"minute_of_hour": [60], "hour_of_day": [24], "day_of_year": [365]}
    )
    transform = FeatureTransformer([KnownCovariateLagFeature(), RunningIndexFeature(), calendar, AutoSeasonalFeature()])
    a, b = transform.transform(
        TimeSeriesDataFrame.from_data_frame(past), TimeSeriesDataFrame.from_data_frame(future)
    )
    drop = ["target", "year"]
    expected = np.concatenate([a.drop(columns=drop).to_numpy(float), b.drop(columns=drop).to_numpy(float)])
    periods = seasonal_periods(data[None, :rows, TARGET])
    ours = segment_features(data[None][..., COVARIATES], steps[None], steps[:1], periods, False)[0]
    assert ours.shape == expected.shape
    np.testing.assert_allclose(ours, expected, atol=2e-3, rtol=1e-4)


@pytest.mark.parametrize("few_shot", [False, True])
@pytest.mark.parametrize("horizon", [1, DAY])
def test_tables_hold_only_what_is_known(few_shot, horizon):
    data = synthetic(8_832)
    model = TabPFNTS({"model": {"max_context": 5_000}}, group(horizon, few_shot))
    fit_rows = 6_144
    model.fit([None, data[:fit_rows]])
    first = np.array([fit_rows + DAY, fit_rows + 1_000])
    back, cov = cut(data, first, horizon)
    building = np.array([2, 0])
    args = (model.settings, model.history, back[[0, 1], :, building],
            None if cov is None else cov[[0, 1], :, building][:, None], OCTDEC_START + first, building)
    contexts, targets, queries = build_tables(*args)
    for i in range(2):
        assert len(contexts[i]) == len(targets[i]) == (5_000 if few_shot else DAY)
        assert queries[i].shape == (horizon, contexts[i].shape[1])
        np.testing.assert_array_equal(targets[i][-DAY:], back[i, :, building[i], TARGET])
        if few_shot:
            np.testing.assert_array_equal(targets[i][:-DAY], data[fit_rows - 4_904 : fit_rows, building[i], TARGET])
    if horizon == 1:  # lag 1 of the covariates is the last observed row
        np.testing.assert_allclose(queries[0][0, :4], back[0, -1, 2, COVARIATES], rtol=1e-6)


VERSION = os.environ.get("TABPFN_TEST_VERSION", "v2")


@pytest.mark.parametrize("few_shot", [False, True])
@pytest.mark.parametrize("horizon", [1, DAY])
def test_prediction_does_not_depend_on_batching(few_shot, horizon):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    data = synthetic(3_000)
    first = np.array([2_200, 2_301, 2_500, 2_777])
    back, cov = cut(data, first, horizon)
    starts, ids = OCTDEC_START + first, np.arange(3)
    results = []
    for batch in (5, 1):
        config = {"model": {"version": VERSION, "n_estimators": 2, "batch_windows": batch, "max_context": 1_000}}
        model = TabPFNTS(config, group(horizon, few_shot))
        model.fit([None, data[:2_000]])
        results.append(model.predict(back, cov, ids, starts=starts))
    assert results[0].shape == (4, horizon, 3)
    alone = model.predict(back[2:3, :, 1:2], None if cov is None else cov[2:3, :, 1:2], ids[1:2], starts=starts[2:3])
    spread = np.abs(results[0] - results[1]).max(), np.abs(alone[0, :, 0] - results[0][2, :, 1]).max()
    print("largest difference [K]", spread)
    # Fused forward passes round differently on the GPU; indoor temperature varies by several K.
    assert max(spread) < 5e-2
    truth = np.stack([data[f : f + horizon, :, TARGET] for f in first])
    assert np.abs(results[0] - truth).mean() < 3


@pytest.mark.parametrize("few_shot", [False, True])
def test_forecast_equals_the_plain_package(few_shot):
    """Weights kept in memory and `predict_batched` must not change the forecast."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    data = synthetic(3_000)
    first = np.array([2_200, 2_301])
    back, cov = cut(data, first, DAY)
    model = TabPFNTS({"model": {"version": VERSION, "batch_windows": 1, "max_context": 500}}, group(DAY, few_shot))
    model.fit([None, data[:2_000]])
    ours = model.predict(back, cov, np.arange(3), starts=OCTDEC_START + first)

    building = np.array([1, 1])
    contexts, targets, queries = build_tables(
        model.settings, model.history, back[:, :, 1], cov[:, None, :, 1], OCTDEC_START + first, building
    )
    for i in range(2):
        plain = TabPFNRegressor.create_default_for_version(ModelVersion(VERSION), device="cuda:0", random_state=0)
        expected = plain.fit(contexts[i], targets[i]).predict(queries[i], output_type="median")
        np.testing.assert_allclose(ours[i, :, 1], expected, atol=5e-2)


@pytest.mark.parametrize("few_shot", [False, True])
def test_covariate_scenarios_share_a_fit(few_shot):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    data = synthetic(3_000)
    first = np.array([2_200, 2_301])
    back, cov = cut(data, first, DAY)
    noisy = cov + np.random.default_rng(1).normal(0, 0.1, cov.shape).astype(np.float32)
    settings = {"version": VERSION, "batch_windows": 4, "max_context": 500}
    model = TabPFNTS({"model": settings}, group(DAY, few_shot))
    model.fit([None, data[:2_000]])
    args = {"buildings": np.arange(3), "starts": OCTDEC_START + first}
    together = model.predict(back, [cov, noisy], **args)
    apart = [model.predict(back, c, **args) for c in (cov, noisy)]
    assert np.abs(apart[0] - apart[1]).max() > 1e-2
    gap = max(np.abs(a - b).max() for a, b in zip(together, apart))
    print("largest difference [K]", gap)
    assert gap < 5e-2


def test_client_mode_is_never_imported():
    assert "tabpfn_client" not in open(tabpfn_ts.__file__).read()
