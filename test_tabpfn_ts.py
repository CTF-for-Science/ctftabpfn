"""Run in a Slurm job: sbatch gpu_job.sh -m pytest -c /dev/null -p no:cacheprovider test_tabpfn_ts.py

`-c /dev/null` skips the repository settings, which turn a deprecation warning inside tabpfn into an error.

The feature and leakage tests need no weights. The model tests use a GPU and the
weights named by TABPFN_TEST_VERSION (default v3.5).
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import backbone
import tabpfn_ts
from buildings import model_class
from features import (
    COVARIATES,
    DAY,
    OCTDEC_START,
    TARGET,
    YEAR_DAYS,
    periodic_calendar,
    segment_features,
    seasonal_periods,
)
from tabpfn_ts import TabPFNTS, archive_rows, build_tables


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
    pytest.importorskip("tabpfn_time_series.features")
    from tabpfn_time_series.features import (
        AutoSeasonalFeature,
        FeatureTransformer,
        KnownCovariateLagFeature,
        RunningIndexFeature,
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
    transform = FeatureTransformer([KnownCovariateLagFeature(), RunningIndexFeature(), AutoSeasonalFeature()])
    a, b = transform.transform(TimeSeriesDataFrame.from_data_frame(past), TimeSeriesDataFrame.from_data_frame(future))
    drop = ["target"]
    expected = np.concatenate([a.drop(columns=drop).to_numpy(float), b.drop(columns=drop).to_numpy(float)])
    periods = seasonal_periods(data[None, :rows, TARGET])
    ours = segment_features(data[None][..., COVARIATES], steps[None], steps[:1], periods, False)[0]
    calendar_start = 4 * len(COVARIATES) + 1  # covariate features, then the running index
    noncalendar = np.concatenate([ours[:, :calendar_start], ours[:, calendar_start + 6 :]], axis=1)
    assert noncalendar.shape == expected.shape
    np.testing.assert_allclose(noncalendar, expected, atol=2e-3, rtol=1e-4)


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
    args = (
        model.settings,
        model.history,
        back[[0, 1], :, building],
        None if cov is None else cov[[0, 1], :, building],
        OCTDEC_START + first,
        building,
    )
    contexts, targets, queries = build_tables(*args)
    for i in range(2):
        assert len(contexts[i]) == len(targets[i]) == (5_000 if few_shot else DAY)
        assert queries[i].shape == (horizon, contexts[i].shape[1])
        np.testing.assert_array_equal(targets[i][-DAY:], back[i, :, building[i], TARGET])
        if few_shot:
            chosen = archive_rows(fit_rows, 4_904, model.settings["seed"])
            np.testing.assert_array_equal(targets[i][:-DAY], data[chosen, building[i], TARGET])
    if horizon == 1:  # lag 1 of the covariates is the last observed row
        np.testing.assert_allclose(queries[0][0, :4], back[0, -1, 2, COVARIATES], rtol=1e-6)


@pytest.mark.parametrize("horizon", [1, DAY])
@pytest.mark.parametrize("archive_cutoff", [-20, 0, 250, 900])
def test_archive_never_uses_rows_at_or_after_the_lookback(horizon, archive_cutoff):
    archive = synthetic(700, 1)
    eligible = max(0, min(archive_cutoff, len(archive)))
    changed = archive.copy()
    changed[eligible:] += 20
    changed[eligible:, 0, TARGET] += 40 * np.sin(np.arange(len(archive) - eligible) / 3)
    live = synthetic(2 * DAY, 1, seed=101)
    lookback = live[:DAY, 0][None]
    future = live[DAY:, 0][None, :, COVARIATES] if horizon > 1 else None
    start = OCTDEC_START + DAY + archive_cutoff
    common = dict(max_context=DAY + 32, seed=33)
    tables = []
    for data in (archive, changed, archive[:eligible] if eligible else None):
        model = TabPFNTS({"model": common}, group(horizon, data is not None))
        model.fit([None, data])
        tables.append(build_tables(model.settings, model.history, lookback, future, np.array([start]), [0]))
    reference, modified, truncated = tables
    for given in (modified, truncated):
        for expected, actual in zip(reference, given, strict=True):
            np.testing.assert_array_equal(expected, actual)
    assert len(reference[1][0]) == min(eligible, 32) + DAY


def test_archive_sampling_covers_the_available_months():
    samples = archive_rows(8_832, 384, seed=0)
    assert len(samples) == len(np.unique(samples)) == 384
    assert np.all(np.diff(samples) > 0)
    assert samples[0] < DAY and samples[-1] >= 8_832 - DAY
    assert len(set(samples % DAY)) > DAY // 2


def test_periodic_calendar_uses_exact_cycles():
    daily = periodic_calendar(np.arange(DAY + 1))[:, 2:4]
    np.testing.assert_array_equal(daily[0], daily[DAY])
    assert len(np.unique(daily[:DAY], axis=0)) == DAY
    dates = np.arange(YEAR_DAYS + 1) * DAY
    annual = periodic_calendar(dates)[:, 4:6]
    np.testing.assert_array_equal(annual[0], annual[YEAR_DAYS])
    assert len(np.unique(annual[:YEAR_DAYS], axis=0)) == YEAR_DAYS


@pytest.mark.parametrize("folder", ["config", "tuning_config"])
def test_timeseries_buildings_presets(folder):
    base = Path(__file__).parent / folder
    direct_paths = sorted(base.glob("config_buildings_*.yaml"))
    assert len(direct_paths) == 6
    covered = []
    for direct_path in direct_paths:
        path = base / "ts" / direct_path.name
        model = model_class(path)
        assert model is TabPFNTS
        assert model.fit_each_pair
        config = yaml.safe_load(path.read_text())
        direct = yaml.safe_load(direct_path.read_text())
        assert config["dataset"] == direct["dataset"]
        assert config["model"]["version"] == direct["model"]["version"] == "v3.5"
        assert config["model"]["validation_stride"] == direct["model"]["validation_stride"]
        assert config["model"]["max_context"] == (480 if "_fs_" in path.stem else DAY)
        if folder == "config":
            assert config["model"]["test_stride"] == direct["model"]["test_stride"] == 35
        covered.extend(config["dataset"]["pair_id"])
    if folder == "config":
        assert sorted(covered) == list(range(1, 13))


@pytest.mark.parametrize("horizon", [1, DAY])
@pytest.mark.parametrize("few_shot", [False, True])
def test_batched_regression_preserves_window_and_building_identity(monkeypatch, horizon, few_shot):
    batches = []
    loaders = []

    class StubRegressor:
        def predict_batched(self, contexts, targets, queries, *, output_type):
            assert output_type == "median"
            assert len({x.shape for x in contexts}) == 1
            batches.append(len(contexts))
            return [y[-1] + 0.00001 * np.nansum(x[:, :4], axis=1) for y, x in zip(targets, queries, strict=True)]

    def make_regressor(settings, **kwargs):
        loaders.append(settings["version"])
        return StubRegressor()

    monkeypatch.setattr(tabpfn_ts, "make_regressor", make_regressor)
    data = synthetic(725, 2)
    first = np.array([150, 450, 475])
    back, cov = cut(data, first, horizon)
    back.flags.writeable = False
    if cov is not None:
        cov.flags.writeable = False
    model = TabPFNTS({"model": {"batch_windows": 2, "max_context": 140}}, group(horizon, few_shot))
    model.fit([None, data[:350]])
    buildings = np.array([0, 1])
    starts = OCTDEC_START + first
    actual = model.predict(back, cov, buildings, starts)
    for column in range(2):
        for window in range(3):
            w, b = slice(window, window + 1), slice(column, column + 1)
            inputs = None if cov is None else cov[w, :, b]
            expected = model.predict(back[w, :, b], inputs, buildings[b], starts[w])
            np.testing.assert_array_equal(actual[w, :, b], expected)
    assert actual.shape == (3, horizon, 2)
    assert max(batches) == 2
    assert loaders == ["v3.5"]


VERSION = os.environ.get("TABPFN_TEST_VERSION", "v3.5")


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
        model.settings, model.history, back[:, :, 1], cov[:, :, 1], OCTDEC_START + first, building
    )
    for i in range(2):
        plain = TabPFNRegressor.create_default_for_version(ModelVersion(VERSION), device="cuda:0", random_state=0)
        expected = plain.fit(contexts[i], targets[i]).predict(queries[i], output_type="median")
        np.testing.assert_allclose(ours[i, :, 1], expected, atol=5e-2)


def test_noisy_future_weather_changes_only_later_query_rows():
    data = synthetic(700, 1)
    first = np.array([500])
    back, cov = cut(data, first, DAY)
    noisy = cov.copy()
    noisy[:, 40:, :, :3] += 1
    model = TabPFNTS({"model": {}}, group(DAY, True))
    model.fit([None, data[:350]])
    settings, history = model.settings, model.history
    starts, buildings = OCTDEC_START + first, [0]
    x_clean, y_clean, q_clean = build_tables(settings, history, back[:, :, 0], cov[:, :, 0], starts, buildings)
    x_noisy, y_noisy, q_noisy = build_tables(settings, history, back[:, :, 0], noisy[:, :, 0], starts, buildings)
    np.testing.assert_array_equal(x_clean, x_noisy)
    np.testing.assert_array_equal(y_clean, y_noisy)
    np.testing.assert_array_equal(q_clean[0][:40], q_noisy[0][:40])
    assert np.any(q_clean[0][40:] != q_noisy[0][40:])


def test_client_mode_is_never_imported():
    assert "tabpfn_client" not in Path(backbone.__file__).read_text()
