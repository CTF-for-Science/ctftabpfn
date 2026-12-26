"""Few-shot TabPFN for the CTF4Buildings windowed runner: one table per building, one step at a time.

Every row of a building's table is one Oct-Dec time step. Its columns are the raw
readings of the 24 hours before that step and, for day-ahead forecasts, the
weather and `u` at the step itself. The answer is the indoor temperature at the step.
TabPFN reads the table once and keeps it in a cache. A longer forecast predicts one
step, appends it to the 24 hours, drops the oldest reading, and repeats.

Column order: the 96 readings from oldest to newest, each with its 5 channels in
dataset order (diffuse solar, direct solar, outdoor temperature, indoor
temperature, u); then diffuse solar, direct solar, outdoor temperature and u at
the predicted step.
"""
import numpy as np
import yaml

from features import COVARIATES, DAY, TARGET
from tabpfn_ts import DEFAULTS, TabPFNTS, make_regressor

NAME = "TabPFN-OneStep"  # model.name in the configs; also names the results folder
SETTINGS = ("version", "n_estimators", "device", "seed")


def model_class(config_path):
    """The class that a buildings config asks for with `model.name`."""
    from direct import NAME as DIRECT_NAME, DirectTabPFN

    with open(config_path, encoding="utf-8") as f:
        name = yaml.safe_load(f)["model"]["name"]
    if name == DIRECT_NAME:
        return DirectTabPFN
    return OneStepTabPFN if name == NAME else TabPFNTS


def make_rows(day, covariates=None):
    """Table rows from the 24 hours before each step (n, 96, 5) and the covariates at the step (n, 4)."""
    readings = day.reshape(len(day), -1)
    return readings if covariates is None else np.concatenate([readings, covariates], axis=1)


def make_table(series, with_covariates):
    """Rows and answers for every step of one building's series (t, 5) that has 24 hours before it."""
    days = np.lib.stride_tricks.sliding_window_view(series[:-1], DAY, axis=0).transpose(0, 2, 1)
    steps = series[DAY:]
    return make_rows(days, steps[:, COVARIATES] if with_covariates else None), steps[:, TARGET]


def roll_forward(predict_step, day, covariates):
    """Forecast the steps of `covariates` (n, h, 4) one by one, starting from `day` (n, 96, 5).

    Returns (n, h). `predict_step` turns table rows into temperatures.
    """
    day = day.copy()
    forecast = np.empty(covariates.shape[:2], dtype=np.float32)
    for step in range(covariates.shape[1]):
        now = covariates[:, step]
        forecast[:, step] = predict_step(make_rows(day, now))
        day[:, :-1] = day[:, 1:].copy()
        day[:, -1, COVARIATES] = now
        day[:, -1, TARGET] = forecast[:, step]
    return forecast


class OneStepTabPFN:
    setting_independent = False
    shares_context = True  # exact and noisy weather come in one call, so they share a building's cache

    def __init__(self, config, group):
        if not group.few_shot:
            raise ValueError(f"{NAME} needs the target building's own data, so it has no zero-shot groups")
        self.settings = {key: config["model"].get(key, DEFAULTS[key]) for key in SETTINGS}
        self.horizon = group.horizon
        self.targets = None
        self._cached_building = self._regressor = None

    def fit(self, train_data):
        """Keep the Oct-Dec data. A building's table is read when its first forecast is due."""
        self.targets = np.asarray(train_data[1], dtype=np.float32)
        self._cached_building = self._regressor = None

    def _predict_step(self, building, rows):
        if self._cached_building != building:
            self._regressor = None  # free the previous cache first: only one has to fit in GPU memory
            # Raise, rather than extrapolate silently, if the table exceeds the limits of the TabPFN version
            regressor = make_regressor(self.settings, fit_mode="fit_with_cache", ignore_pretraining_limits=False)
            self._regressor = regressor.fit(*make_table(self.targets[:, building], self.horizon > 1))
            self._cached_building = building
        return self._regressor.predict(rows, output_type="median")

    def predict(self, lookback, covariates, buildings):
        """Indoor temperature (w, horizon, b).

        `covariates` may be a list of arrays, such as exact and noisy weather for the
        same windows. The result is then a list in the same order.
        """
        several = isinstance(covariates, (list, tuple))
        scenarios = covariates if several else [covariates]
        w = len(lookback)
        forecasts = np.empty((len(scenarios), w, self.horizon, len(buildings)), dtype=np.float32)
        for b, building in enumerate(buildings):

            def predict_step(rows, building=int(building)):
                return self._predict_step(building, rows)

            if self.horizon == 1:
                forecasts[0, :, 0, b] = predict_step(make_rows(lookback[:, :, b]))
                continue
            day = np.concatenate([lookback[:, :, b]] * len(scenarios))
            future = np.concatenate([scenario[:, :, b] for scenario in scenarios])
            forecasts[..., b] = roll_forward(predict_step, day, future).reshape(len(scenarios), w, self.horizon)
        return list(forecasts) if several else forecasts[0]
