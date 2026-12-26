"""One direct TabPFN forecaster for all CTF4Buildings tasks."""

import numpy as np

from features import COVARIATES, DAY, TARGET
from tabpfn_ts import OCTDEC_START, make_regressor

NAME = "TabPFN-Direct"
SOURCE_START = 1  # Absolute step of the first row in sources.npz.
SOURCE_ROWS = 3_072
TARGET_ROWS = 1_536
TEMPERATURE_LAGS = np.array([1, 2, 4, 8, 16, 32, 64, 95])
LOOKBACK_ROWS = np.arange(1 - DAY, 1)


def observed_features(lookback):
    """Summarize each measured day, from oldest to newest."""
    temperature = lookback[:, :, TARGET]
    last = temperature[:, -1:]
    lag_changes = temperature[:, -1 - TEMPERATURE_LAGS] - last
    daily_change = temperature.mean(axis=1, keepdims=True) - last
    covariates = lookback[..., COVARIATES]
    return np.concatenate(
        [last, lag_changes, daily_change, covariates[:, -1], covariates[:, -4:].mean(axis=1), covariates.mean(axis=1)],
        axis=1,
    )


def future_features(covariates, window, lead):
    """Covariates at the query lead and their mean from the origin to that lead."""
    step = lead - 1
    end = covariates[window, step]
    prefix_mean = np.cumsum(covariates, axis=1, dtype=np.float64)[window, step] / lead[:, None]
    return np.concatenate([end, prefix_mean], axis=1)


def forecast_rows(observed, starts, lead, future):
    """Build the same feature columns for context and query rows.

    ``starts`` is the first forecast step, so lead 1 queries that step.
    ``future`` is None when covariates after the origin are unavailable.
    """
    angle = 2 * np.pi * ((starts + lead - 1) % DAY) / DAY
    calendar = np.column_stack([np.sin(angle), np.cos(angle)])
    available = np.full((len(lead), 1), future is not None)
    if future is None:
        future = np.full((len(lead), 2 * len(COVARIATES)), np.nan)
    return np.concatenate([observed, lead[:, None], calendar, available, future], axis=1).astype(np.float32)


def context_table(data, first_step, max_rows, seed):
    """Sample labeled forecast-origin and lead pairs from one allowed training array.

    Split the row budget between the one-step and day-ahead input layouts.
    Cycle through series and valid leads within each layout, and spread the
    origins across time before gathering just the selected windows.
    """
    time, buildings, _ = data.shape
    if time <= DAY or not buildings:
        raise ValueError("TabPFN-Direct context needs a measured day and a later label")
    rows = min(max_rows, 2 * (time - DAY) * buildings)
    rng = np.random.default_rng(seed)
    tables, labels = [], []
    for with_future, count in ((False, (rows + 1) // 2), (True, rows // 2)):
        columns = np.resize(rng.permutation(buildings), count)
        rng.shuffle(columns)
        max_lead = min(DAY, time - DAY) if with_future else 1
        lead = np.resize(rng.permutation(max_lead) + 1, count)
        rng.shuffle(lead)
        fraction = (rng.permutation(count) + rng.random(count)) / count
        origin = DAY - 1 + (fraction * (time - DAY - lead + 1)).astype(int)
        label = origin + lead
        lookback = data[origin[:, None] + LOOKBACK_ROWS, columns[:, None]]
        future = None
        if with_future:
            # Rectangular batches repeat the final allowed row after each lead.
            # Only the prefix ending at the lead enters the feature builder.
            steps = np.minimum(np.arange(1, max_lead + 1), lead[:, None])
            covariates = data[origin[:, None] + steps, columns[:, None]][..., COVARIATES]
            future = future_features(covariates, np.arange(count), lead)
        tables.append(forecast_rows(observed_features(lookback), first_step + origin + 1, lead, future))
        labels.append(data[label, columns, TARGET] - lookback[:, -1, TARGET])
    return np.concatenate(tables), np.concatenate(labels)


class DirectTabPFN:
    """Predict the change from the last temperature at every requested lead."""

    setting_independent = False
    needs_starts = True
    shares_context = True

    def __init__(self, config, group):
        model = config["model"]
        self.settings = {
            "version": model.get("version", "v3.5"),
            "n_estimators": model.get("n_estimators", "auto"),
            "device": model.get("device", "auto"),
            "seed": model.get("seed", 0),
        }
        self.horizon = group.horizon
        self.few_shot = group.few_shot
        self.source_table = self.targets = None
        self.regressor = self.cached_model = self.cached_building = None

    def fit(self, train_data):
        """Build the source table once; retain the runner's target training split."""
        self.close()
        self.source_table = context_table(train_data[0], SOURCE_START, SOURCE_ROWS, self.settings["seed"])
        self.targets = train_data[1] if self.few_shot else None

    def _fitted_model(self, building):
        key = building if self.few_shot else None
        if self.cached_model is None or self.cached_building != key:
            self.cached_model = None  # Release the previous building's cache before fitting the next one.
            if self.regressor is None:
                self.regressor = make_regressor(
                    self.settings, fit_mode="fit_with_cache", ignore_pretraining_limits=False
                )
            x, y = self.source_table
            if self.few_shot:
                # The seed is independent of the building's shard-local index.
                target = self.targets[:, building : building + 1]
                target_x, target_y = context_table(target, OCTDEC_START, TARGET_ROWS, self.settings["seed"] + 1)
                x = np.concatenate([x, target_x])
                y = np.concatenate([y, target_y])
            # Pass the loaded ModelSpecs by reference to the new estimator.
            regressor = self.regressor
            self.cached_model = type(regressor)(**regressor.get_params(deep=False)).fit(x, y)
            self.cached_building = key
        return self.cached_model

    def predict(self, lookback, covariates, buildings, starts):
        """Return one (window, lead, building) forecast per weather scenario."""
        several = isinstance(covariates, (list, tuple))
        scenarios = covariates if several else [covariates]
        if any((future is None) != (self.horizon == 1) for future in scenarios):
            raise ValueError("Future covariates are required for day ahead and unavailable for one step")

        windows = len(lookback)
        row_window = np.repeat(np.arange(windows), self.horizon)
        lead = np.tile(np.arange(1, self.horizon + 1), windows)
        starts = np.asarray(starts)[row_window]
        forecasts = np.empty((len(scenarios), windows, self.horizon, len(buildings)), dtype=np.float32)
        for column, building in enumerate(buildings):
            observed = observed_features(lookback[:, :, column])[row_window]
            tables = []
            for scenario in scenarios:
                future = None if scenario is None else future_features(scenario[:, :, column], row_window, lead)
                tables.append(forecast_rows(observed, starts, lead, future))
            query = np.concatenate(tables)
            change = self._fitted_model(int(building)).predict(query, output_type="median")
            last = lookback[:, -1:, column, TARGET]
            forecasts[..., column] = change.reshape(len(scenarios), windows, self.horizon) + last
        return list(forecasts) if several else forecasts[0]

    def close(self):
        self.regressor = self.cached_model = self.cached_building = None
