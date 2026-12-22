"""Few-shot option, NOT the default: one cached TabPFN fit per building.

TabPFN-TS puts the lookback in the context, so each window needs its own fit.
Here the context is only the building's Oct-Dec data, turned into (origin, lead)
examples, and the lookback enters as features (last temperature, lagged
temperatures, daily means). All windows of a building then share one fit and one
key-value cache. This is direct forecasting with lag features, a different
method from TabPFN-TS.
"""
import numpy as np

from features import COVARIATES, DAY, TARGET, calendar
from tabpfn_ts import OCTDEC_START, TabPFNTS, make_regressor

LAGS = [1, 2, 4, 8, 16, 32, 64, 95]  # steps before the forecast origin


def example_features(y, cov, steps, row, lead, observed_only):
    """Features of forecasts for rows `row` of one contiguous series.

    y (t,), cov (t, 4), row and lead (n,). The origin (last observed row) is
    row - lead. With `observed_only` no covariate after the origin is read.
    """
    origin = row - lead
    last = y[origin]
    total_y = np.concatenate([[0.0], np.cumsum(y, dtype=np.float64)])
    total = np.concatenate([np.zeros((1, 4)), np.cumsum(cov, axis=0, dtype=np.float64)])
    parts = [lead, last]
    parts += [y[origin - k] - last for k in LAGS]
    parts += [y[row - DAY] - last, (total_y[origin + 1] - total_y[origin + 1 - DAY]) / DAY - last]
    parts = [np.asarray(p, dtype=np.float64)[:, None] for p in parts]
    parts += [cov[origin], (total[origin + 1] - total[origin + 1 - DAY]) / DAY]
    if not observed_only:
        parts += [cov[row], cov[row - 1], (total[row + 1] - total[origin + 1]) / lead[:, None]]
    parts.append(calendar(steps[row]))
    return np.concatenate(parts, axis=1).astype(np.float32), last


class SharedFitTabPFN(TabPFNTS):
    shares_context = False

    def fit(self, train_data):
        if not self.few_shot:
            raise ValueError("The shared fit needs the target building's data")
        self.data = np.array(train_data[1], dtype=np.float32)
        self.models = {}

    def _model(self, b):
        if b not in self.models:
            y, cov = self.data[:, b, TARGET], self.data[:, b][:, COVARIATES]
            horizon = self.settings["horizon"]
            rng = np.random.default_rng(self.settings["seed"])
            row = np.arange(DAY + horizon - 1, len(y))
            lead = rng.integers(1, horizon + 1, len(row))
            steps = OCTDEC_START + np.arange(len(y))
            x, last = example_features(y, cov, steps, row, lead, horizon == 1)
            self.models.clear()  # one cache in GPU memory at a time
            self.models[b] = make_regressor(self.settings, fit_mode="fit_with_cache").fit(x, y[row] - last)
        return self.models[b]

    def predict(self, lookback, covariates, buildings, starts):
        w, _, b, _ = lookback.shape
        horizon = self.settings["horizon"]
        out = np.empty((w, horizon, b), dtype=np.float32)
        lead = np.arange(1, horizon + 1)
        for j, building in enumerate(buildings):
            tables, lasts = [], []
            for i in range(w):
                y = np.concatenate([lookback[i, :, j, TARGET], np.full(horizon, np.nan, np.float32)])
                future = np.full((horizon, 4), np.nan) if covariates is None else covariates[i, :, j]
                cov = np.concatenate([lookback[i, :, j][:, COVARIATES], future])
                steps = starts[i] + np.arange(-DAY, horizon)
                x, last = example_features(y, cov, steps, DAY - 1 + lead, lead, covariates is None)
                tables.append(x)
                lasts.append(last)
            change = self._model(int(building)).predict(np.concatenate(tables), output_type="median")
            out[:, :, j] = change.reshape(w, horizon) + np.stack(lasts)
        return out

    def close(self):
        self.models.clear()
