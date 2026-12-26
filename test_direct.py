"""Checks for the shared forecasting path, with optional CUDA parity coverage."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import direct
from buildings import model_class
from direct import NAME, DirectTabPFN, context_table
from features import COVARIATES, DAY, TARGET
from tabpfn_ts import TabPFNTS

HERE = Path(__file__).parent
FUTURE_WIDTH = 2 * len(COVARIATES)
FUTURE_FLAG = -FUTURE_WIDTH - 1
LEAD = FUTURE_FLAG - 3


@pytest.fixture
def runs(monkeypatch):
    record = SimpleNamespace(loads=[], fits=[], queries=[])

    class StubRegressor:
        def get_params(self, *, deep):
            assert not deep
            return {}

        def fit(self, x, y):
            record.fits.append((x.copy(), y.copy()))
            self.offset = y.mean()
            return self

        def predict(self, x, output_type):
            assert output_type == "median"
            record.queries.append(x.copy())
            return self.offset + 0.01 * np.nansum(x[:, LEAD:], axis=1)

    def make_regressor(settings, **options):
        record.loads.append((settings, options))
        return StubRegressor()

    monkeypatch.setattr(direct, "make_regressor", make_regressor)
    return record


def series(rows, buildings, seed):
    data = np.random.default_rng(seed).random((rows, buildings, 5), dtype=np.float32)
    data[..., TARGET] += 290
    data[..., 0] = np.arange(rows)[:, None] + np.arange(buildings) * rows
    return data


def model(horizon, sources, targets=None):
    result = DirectTabPFN({"model": {"name": NAME}}, SimpleNamespace(horizon=horizon, few_shot=targets is not None))
    result.fit([sources] if targets is None else [sources, targets])
    return result


def windows(data, first, horizon):
    first = np.asarray(first)
    back = data[first[:, None] + np.arange(-DAY, 0)]
    future = data[first[:, None] + np.arange(horizon)][..., COVARIATES] if horizon > 1 else None
    return back, future, first


def test_context_rows_use_allowed_labels_and_both_input_layouts():
    data = series(600, 5, seed=0)
    data.flags.writeable = False
    rows, labels = context_table(data, first_step=1, max_rows=384, seed=0)
    known = rows[:, FUTURE_FLAG].astype(bool)
    past_time = rows[:, 10].astype(int)  # Last observed value of covariate 0 encodes time and series.
    lead = rows[:, LEAD].astype(int)
    column, origin = np.divmod(past_time, len(data))
    assert set(column) == set(range(data.shape[1]))
    assert min(origin) < 110 and max(origin) > 550
    assert set(lead[known]) == set(range(1, DAY + 1))
    assert np.all(lead[~known] == 1)
    assert np.all(np.isnan(rows[~known, -FUTURE_WIDTH:]))
    np.testing.assert_array_equal(labels, data[origin + lead, column, TARGET] - rows[:, 0])
    np.testing.assert_array_equal(rows[known, -FUTURE_WIDTH], past_time[known] + lead[known])
    np.testing.assert_allclose(rows[known, -len(COVARIATES)], past_time[known] + (lead[known] + 1) / 2)


@pytest.mark.parametrize("horizon", [1, DAY])
def test_forecasts_use_one_unchanged_source_table_and_add_back_temperature(runs, horizon):
    sources = series(400, 5, seed=0)
    lookback, future, starts = windows(series(400, 3, seed=1), [180, 240], horizon)
    lookback.flags.writeable = False
    if future is not None:
        future.flags.writeable = False
    source_only = model(horizon, sources)
    assert source_only.predict(lookback, future, [0, 1, 2], starts).shape == (2, horizon, 3)
    assert len(runs.loads) == 1
    assert runs.loads[0][0]["version"] == "v3.5"
    assert runs.loads[0][1]["fit_mode"] == "fit_with_cache"
    assert len(runs.fits) == 1
    assert len(runs.queries) == 3
    common = context_table(sources, direct.SOURCE_START, direct.SOURCE_ROWS, 0)
    np.testing.assert_array_equal(runs.fits[0][0], common[0])
    recent = series(300, 3, seed=2)
    few_shot = model(horizon, sources, recent)
    prediction = few_shot.predict(lookback[:, :, 1:2], None if future is None else future[:, :, 1:2], [1], starts)
    assert len(runs.fits) == 2
    fit_x, fit_y = runs.fits[-1]
    np.testing.assert_array_equal(fit_x[: len(common[0])], common[0])
    np.testing.assert_array_equal(fit_y[: len(common[1])], common[1])
    target = context_table(recent[:, 1:2], direct.OCTDEC_START, direct.TARGET_ROWS, 1)
    np.testing.assert_array_equal(fit_x[len(common[0]) :], target[0])
    np.testing.assert_array_equal(fit_y[len(common[1]) :], target[1])
    query = runs.queries[-1]
    assert np.all(query[:, FUTURE_FLAG] == (horizon > 1))
    expected = fit_y.mean() + 0.01 * np.nansum(query[:, LEAD:], axis=1)
    np.testing.assert_allclose(prediction[..., 0], expected.reshape(2, horizon) + lookback[:, -1:, 1, TARGET])


def test_query_features_use_weather_only_through_each_lead(runs):
    data = series(500, 1, seed=1)
    back, exact, starts = windows(data, [180, 390], DAY)
    noisy = exact.copy()
    noisy[:, 40:, :, :3] += 1
    forecaster = model(DAY, series(300, 5, seed=0), data[:150])
    clean_pred = forecaster.predict(back, exact, [0], starts)
    noisy_pred = forecaster.predict(back, noisy, [0], starts)
    assert len(runs.fits) == 1
    np.testing.assert_array_equal(clean_pred[:, :40], noisy_pred[:, :40])
    assert np.all(clean_pred[:, 40:] != noisy_pred[:, 40:])

    hidden = data.copy()
    hidden[180:276, :, TARGET] = np.nan
    hidden[390:486, :, TARGET] = np.nan
    for scenario, expected in zip((exact, noisy), (clean_pred, noisy_pred), strict=True):
        np.testing.assert_array_equal(forecaster.predict(back, scenario, [0], starts), expected)
    hidden_back, hidden_future, _ = windows(hidden, starts, DAY)
    np.testing.assert_array_equal(forecaster.predict(hidden_back, hidden_future, [0], starts), clean_pred)
    assert len(runs.fits) == 1


def test_few_shot_is_independent_of_shards_and_window_chunks(runs):
    sources = series(300, 4, seed=0)
    archive = series(350, 2, seed=1)
    back, future, starts = windows(series(400, 2, seed=2), [180, 240], DAY)
    forecast = model(DAY, sources, archive).predict(back, future, [0, 1], starts)
    assert len(runs.loads) == 1
    assert len(runs.fits) == 2
    for building in (1, 0):
        own = slice(building, building + 1)
        shard = model(DAY, sources, archive[:, own])
        for window in (slice(1, 2), slice(0, 1)):
            prediction = shard.predict(back[window, :, own], future[window, :, own], [0], starts[window])
            np.testing.assert_array_equal(prediction, forecast[window, :, own])
    assert len(runs.fits) == 4


@pytest.mark.parametrize("folder", ["config", "tuning_config"])
def test_buildings_configs_choose_one_model(folder):
    paths = sorted((HERE / folder).glob("config_buildings_*.yaml"))
    assert len(paths) == 6
    assert DirectTabPFN.fit_each_pair
    covered = []
    for path in paths:
        assert model_class(path) is DirectTabPFN
        config = yaml.safe_load(path.read_text())
        covered.extend(config["dataset"]["pair_id"])
        assert config["model"]["predict_buildings"] == 1
        assert config["model"]["version"] == "v3.5"
    if folder == "config":
        assert sorted(covered) == list(range(1, 13))


def test_buildings_dispatch_rejects_unknown_models(tmp_path):
    config = tmp_path / "unknown.yaml"
    config.write_text(yaml.safe_dump({"model": {"name": "unknown"}}))
    with pytest.raises(ValueError, match="Choose one of TabPFN-Direct, TabPFN-TS"):
        model_class(config)


@pytest.mark.parametrize("folder,model_path", [("config", DirectTabPFN), ("config/ts", TabPFNTS)])
def test_run_entry_point_passes_the_selected_model(monkeypatch, folder, model_path):
    from ctf4science import windowed_runner

    # Other model tests may already have imported a different run.py as `run`.
    monkeypatch.setitem(sys.modules, "run", SimpleNamespace())
    spec = spec_from_file_location("_ctftabpfn_test_entry_point", HERE / "run.py")
    assert spec is not None and spec.loader is not None
    run = module_from_spec(spec)
    spec.loader.exec_module(run)

    calls = []
    monkeypatch.setattr(windowed_runner, "run_test", lambda path, forecaster: calls.append((path, forecaster)))
    files = sorted((HERE / folder).glob("config_buildings_*.yaml"))
    for path in files:
        run.main(str(path))
    assert calls == [(str(path), model_path) for path in files]


def test_v35_cached_forecasts_match_plain_prediction():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and cached TabPFN v3.5 weights")
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    sources = series(160, 2, seed=0)
    back, future, starts = windows(series(400, 1, seed=1), [180, 240], DAY)
    forecaster = model(DAY, sources)
    noisy = future.copy()
    noisy[..., 2] += 1
    batched = [forecaster.predict(back, covariates, [0], starts) for covariates in (future, noisy)]
    plain = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, random_state=0, device="cuda:0")
    plain.fit(*forecaster.source_table)
    row_window = np.repeat(np.arange(len(back)), DAY)
    lead = np.tile(np.arange(1, DAY + 1), len(back))
    observed = direct.observed_features(back[:, :, 0])[row_window]
    for scenario, forecast in zip((future, noisy), batched, strict=True):
        prefix = direct.future_features(scenario[:, :, 0], row_window, lead)
        query = direct.forecast_rows(observed, starts[row_window], lead, prefix)
        expected = plain.predict(query, output_type="median").reshape(len(back), DAY) + back[:, -1:, 0, TARGET]
        np.testing.assert_allclose(forecast[..., 0], expected, rtol=0, atol=0.01)
