"""TabPFN-TS for the CTF4Buildings windowed runner.

Forecasting as tabular regression: the rows are time steps, the features come
from `features.py`, and TabPFN learns in context. Zero-shot context is the
lookback; few-shot context is the building's Oct-Dec data followed by it.
Inference is always local. No data leaves the machine.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from backbone import BACKBONE_DEFAULTS, make_regressor
from features import (
    COVARIATES,
    DAY,
    OCTDEC_START,
    TARGET,
    check_future_covariates,
    seasonal,
    seasonal_periods,
    segment_features,
)

NAME = "TabPFN-TS"
DEFAULTS = {
    **BACKBONE_DEFAULTS,
    "max_context": 480,  # includes 96 observed rows and at most 384 archive rows
    "batch_windows": 8,  # windows fused into one forward pass
    "workers": 1,  # processes sharing the GPU
}

_engine = None  # set in worker processes only


@lru_cache(maxsize=64)
def archive_rows(eligible, budget, seed):
    """Choose one chronologically ordered row from each bin of the eligible archive."""
    count = min(eligible, budget)
    if count == eligible or not count:
        return np.arange(count)
    edges = np.arange(count + 1) * eligible // count
    return np.random.default_rng(seed).integers(edges[:-1], edges[1:])


def build_tables(settings, history, lookback, covariates, starts, building):
    """Context features, context targets and query features of n windows.

    lookback (n, 96, 5), covariates (n, h, 4) or None, starts (n,), building (n,).
    Returns lists, because contexts can differ in length.
    """
    n, horizon = len(lookback), settings["horizon"]
    check_future_covariates(covariates, horizon)
    steps = starts[:, None] + np.arange(-DAY, horizon)
    observed_only = covariates is None
    # At horizon 1 the placeholder stays unread: every query feature uses at least lag 1.
    future = np.full((n, 1, len(COVARIATES)), np.nan) if observed_only else covariates
    cov = np.concatenate([lookback[..., COVARIATES], future], axis=1)
    y = lookback[..., TARGET]
    keep = settings["max_context"] - DAY
    eligible = np.zeros(n, dtype=int)
    if history is not None and keep:
        # Only archive rows strictly before the lookback may contribute labels or features.
        lengths = np.array([len(history[b]["y"]) for b in building])
        eligible = np.clip(steps[:, 0] - OCTDEC_START, 0, lengths)
    origin = np.where(eligible > 0, OCTDEC_START, steps[:, 0])
    periods = seasonal_periods(y)
    features = segment_features(cov, steps, origin, periods, observed_only)
    contexts, targets = list(features[:, :DAY]), list(y)
    for i in np.flatnonzero(eligible):
        past = history[building[i]]
        rows = archive_rows(int(eligible[i]), keep, settings["seed"])
        # Archive and query rows use the same seasonality derived from the measured day.
        old_features = np.concatenate([past["x"][rows], seasonal(rows[None], periods[i : i + 1])[0]], axis=1)
        contexts[i] = np.concatenate([old_features, contexts[i]])
        targets[i] = np.concatenate([past["y"][rows], targets[i]])
    return contexts, targets, list(features[:, DAY:])


class Engine:
    """A loaded regressor plus the few-shot history, in one process."""

    def __init__(self, settings, history, threads, memory_fraction):
        self.settings, self.history = settings, history
        self.model = make_regressor(settings, threads=threads, memory_fraction=memory_fraction)

    def predict(self, lookback, covariates, starts, building):
        out = np.empty((len(lookback), self.settings["horizon"]), dtype=np.float32)
        size = self.settings["batch_windows"]
        for lo in range(0, len(out), size):
            part = slice(lo, lo + size)
            contexts, targets, queries = build_tables(
                self.settings,
                self.history,
                lookback[part],
                None if covariates is None else covariates[part],
                starts[part],
                building[part],
            )
            lengths = np.array([len(c) for c in contexts])
            for length in np.unique(lengths):  # predict_batched needs equal shapes
                which = np.flatnonzero(lengths == length)
                results = self.model.predict_batched(
                    [contexts[i] for i in which],
                    [targets[i] for i in which],
                    [queries[i] for i in which],
                    output_type="median",
                )
                out[lo + which] = np.stack(results)
        return out


def _start_engine(*args):
    global _engine
    _engine = Engine(*args)


def _engine_predict(*args):
    return _engine.predict(*args)


class TabPFNTS:
    setting_independent = False
    fit_each_pair = True
    needs_starts = True

    def __init__(self, config, group):
        given = {k: v for k, v in config["model"].items() if k in DEFAULTS}
        self.settings = {**DEFAULTS, **given, "horizon": group.horizon}
        if self.settings["max_context"] < DAY:
            raise ValueError(f"TabPFN-TS max_context must admit all {DAY} lookback rows")
        if self.settings["version"] == "v2":
            self.settings["max_context"] = min(self.settings["max_context"], 4_096)
        self.few_shot = group.few_shot
        self.history = None
        self._engine = self._pool = None

    def fit(self, train_data):
        """Prepare the same-building Oct–Dec archive when the pair allows it."""
        self.close()
        self.history = None
        if not self.few_shot:
            return
        data = np.asarray(train_data[1], dtype=np.float32)
        steps = OCTDEC_START + np.arange(len(data))[None]
        observed_only = self.settings["horizon"] == 1
        self.history = []
        for b in range(data.shape[1]):
            y = data[:, b, TARGET]
            cov = data[:, b][None, :, COVARIATES]
            x = segment_features(cov, steps, steps[:, 0], None, observed_only)[0]
            self.history.append({"x": x, "y": y})

    def predict(self, lookback, covariates, buildings, starts):
        """Return indoor temperature as (window, lead, building)."""
        w, _, b, _ = lookback.shape
        # One item per (window, building).
        items = np.moveaxis(lookback, 2, 1).reshape(w * b, DAY, 5)
        future = None
        if covariates is not None:
            future = np.moveaxis(covariates, 2, 1).reshape(w * b, self.settings["horizon"], len(COVARIATES))
        when = np.repeat(np.asarray(starts, dtype=np.int64), b)
        building = np.tile(np.asarray(buildings), w)

        workers = self.settings["workers"]
        threads = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 1)) // workers)
        initargs = (self.settings, self.history, threads, 1 / workers)
        if workers == 1:
            if self._engine is None:
                self._engine = Engine(*initargs)
            flat = self._engine.predict(items, future, when, building)
        else:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _start_engine, initargs)
            size = self.settings["batch_windows"]
            chunks = [slice(i, i + size) for i in range(0, len(items), size)]
            futures = [
                self._pool.submit(
                    _engine_predict, items[c], None if future is None else future[c], when[c], building[c]
                )
                for c in chunks
            ]
            flat = np.concatenate([f.result() for f in futures])
        return flat.reshape(w, b, self.settings["horizon"]).transpose(0, 2, 1)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
        self._engine = self._pool = None
