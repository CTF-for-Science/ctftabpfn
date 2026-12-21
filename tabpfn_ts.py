"""TabPFN-TS for the CTF4Buildings windowed runner.

Forecasting as tabular regression: the rows are time steps, the features come
from `features.py`, and TabPFN learns in context. Zero-shot context is the
lookback; few-shot context is the building's Oct-Dec data followed by it.
Inference is always local. No data leaves the machine.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")

import numpy as np

from features import COVARIATES, DAY, TARGET, seasonal_periods, segment_features

OCTDEC_START = 26_208  # step of row 0 of the Oct-Dec targets

DEFAULTS = {
    "version": "v3.5",
    "n_estimators": "auto",
    "max_context": 32_768,  # package default; v2 is limited to 4,096
    "horizon1_covariates": True,  # lagged, already observed covariates at horizon 1
    "batch_windows": 64,  # windows fused into one forward pass
    "workers": 1,  # processes sharing the GPU
    "compile": False,
    "share_weights": True,  # False: the package's behaviour, slower with equal results
    "device": "auto",
    "seed": 0,
}

_engine = None  # set in worker processes only


def make_regressor(settings, **overrides):
    """A regressor that keeps its weights in memory.

    Given a checkpoint path, `fit` rebuilds the network from it and moves it to
    the GPU for every window, which costs more than the zero-shot forecast.
    """
    from tabpfn import TabPFNRegressor
    from tabpfn.base import ModelSpecs, initialize_tabpfn_model
    from tabpfn.constants import ModelVersion

    class SharedSpecs(ModelSpecs):
        def __deepcopy__(self, memo):  # sklearn's clone would copy the weights
            return self

    import torch

    device = settings["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    options = dict(
        n_estimators=settings["n_estimators"],
        random_state=settings["seed"],
        device=device,
        enable_torch_compile=settings["compile"],
        # Few-shot v2 contexts and CPU tests would otherwise raise.
        ignore_pretraining_limits=True,
    )
    options.update(overrides)
    model = TabPFNRegressor.create_default_for_version(ModelVersion(settings["version"]), **options)
    if settings["share_weights"]:
        models, configs, criterion, inference = initialize_tabpfn_model(model.model_path, "regressor")
        model.model_path = SharedSpecs(models[0].to(device), configs[0], inference, criterion)
    return model


def build_tables(settings, history, lookback, covariates, starts, building):
    """Context features, context targets and query features of n windows.

    lookback (n, 96, 5), covariates (n, s, h, 4) or None, starts (n,), building (n,).
    The s covariate scenarios (exact and noisy weather) of a window share its
    context, so their query rows are stacked behind one fit.
    Returns lists, because contexts can differ in length.
    """
    if covariates is not None and covariates.shape[1] > 1:
        tables = [
            build_tables(settings, history, lookback, covariates[:, s : s + 1], starts, building)
            for s in range(covariates.shape[1])
        ]
        contexts, targets, _ = tables[0]
        return contexts, targets, [np.concatenate(q) for q in zip(*(t[2] for t in tables))]
    n, horizon = len(lookback), settings["horizon"]
    steps = starts[:, None] + np.arange(-DAY, horizon)
    observed_only = covariates is None
    if not observed_only:
        cov = np.concatenate([lookback[..., COVARIATES], covariates[:, 0]], axis=1)
    elif settings["horizon1_covariates"]:
        # The appended rows are never read: every feature is lagged by >= 1 step.
        if horizon != 1:
            raise ValueError("Forecasts beyond one step need covariates")
        cov = np.concatenate([lookback[..., COVARIATES], np.full((n, 1, 4), np.nan)], axis=1)
    else:
        cov = None
    y = lookback[..., TARGET]

    if history is None:
        features = segment_features(cov, steps, steps[:, 0], seasonal_periods(y), observed_only)
        return list(features[:, :DAY]), list(y), list(features[:, DAY:])

    keep = settings["max_context"] - DAY
    contexts, targets, queries = [], [], []
    for i in range(n):
        past = history[building[i]]
        rows = len(past["y"])
        # Never repeat rows that the lookback already covers.
        end = min(rows, int(steps[i, 0]) - OCTDEC_START)
        begin = max(0, end - keep)
        origin = np.array([OCTDEC_START])
        now = segment_features(
            None if cov is None else cov[i : i + 1], steps[i : i + 1], origin, past["periods"], observed_only
        )[0]
        contexts.append(np.concatenate([past["x"][begin:end], now[:DAY]]))
        targets.append(np.concatenate([past["y"][begin:end], y[i]]))
        queries.append(now[DAY:])
    return contexts, targets, queries


class Engine:
    """A loaded regressor plus the few-shot history, in one process."""

    def __init__(self, settings, history, threads, memory_fraction):
        import torch

        torch.set_num_threads(threads)
        if memory_fraction < 1 and torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(memory_fraction)
        self.settings, self.history = settings, history
        self.model = make_regressor(settings)

    def predict(self, lookback, covariates, starts, building):
        scenarios = 1 if covariates is None else covariates.shape[1]
        out = np.empty((len(lookback), scenarios * self.settings["horizon"]), dtype=np.float32)
        size = self.settings["batch_windows"]
        for lo in range(0, len(out), size):
            part = slice(lo, lo + size)
            contexts, targets, queries = build_tables(
                self.settings, self.history, lookback[part],
                None if covariates is None else covariates[part], starts[part], building[part],
            )
            lengths = np.array([len(c) for c in contexts])
            for length in np.unique(lengths):  # predict_batched needs equal shapes
                which = np.flatnonzero(lengths == length)
                results = self.model.predict_batched(
                    [contexts[i] for i in which], [targets[i] for i in which], [queries[i] for i in which],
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
    needs_starts = True
    shares_context = True  # exact and noisy weather come in one call, see `predict`

    def __init__(self, config, group):
        given = {k: v for k, v in config["model"].items() if k in DEFAULTS}
        self.settings = {**DEFAULTS, **given, "horizon": group.horizon}
        if self.settings["version"] == "v2":
            self.settings["max_context"] = min(self.settings["max_context"], 4_096)
        self.few_shot = group.few_shot
        self.history = None
        self._engine = self._pool = None

    def fit(self, train_data):
        """Nothing is trained. Few-shot keeps the Oct-Dec rows of every building."""
        self.close()
        if not self.few_shot:
            return
        data = np.asarray(train_data[1], dtype=np.float32)
        steps = OCTDEC_START + np.arange(len(data))[None]
        observed_only = self.settings["horizon"] == 1
        use_covariates = not observed_only or self.settings["horizon1_covariates"]
        self.history = []
        for b in range(data.shape[1]):
            y = data[:, b, TARGET]
            periods = seasonal_periods(y[None])
            cov = data[:, b][None, :, COVARIATES] if use_covariates else None
            x = segment_features(cov, steps, steps[:, 0], periods, observed_only)[0]
            self.history.append({"x": x, "y": y, "periods": periods})

    def predict(self, lookback, covariates, buildings, starts):
        """Indoor temperature (w, horizon, b).

        `covariates` may also be a list of arrays, such as exact and noisy
        weather for the same windows. They then share one fit per window, and
        the result is a list in the same order.
        """
        several = isinstance(covariates, (list, tuple))
        w, _, b, _ = lookback.shape
        # One item per (window, building).
        items = np.moveaxis(lookback, 2, 1).reshape(w * b, DAY, 5)
        future = None
        if covariates is not None:
            future = np.stack(covariates if several else [covariates], axis=1)  # (w, s, h, b, 4)
            future = np.moveaxis(future, 3, 1).reshape(w * b, -1, self.settings["horizon"], 4)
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
                self._pool = ProcessPoolExecutor(
                    workers, multiprocessing.get_context("spawn"), _start_engine, initargs
                )
            size = self.settings["batch_windows"]
            chunks = [slice(i, i + size) for i in range(0, len(items), size)]
            futures = [
                self._pool.submit(
                    _engine_predict, items[c], None if future is None else future[c], when[c], building[c]
                )
                for c in chunks
            ]
            flat = np.concatenate([f.result() for f in futures])
        # (w, b, s, h) to s arrays of (w, h, b)
        result = flat.reshape(w, b, -1, self.settings["horizon"]).transpose(2, 0, 3, 1)
        return list(result) if several else result[0]

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
        self._engine = self._pool = None
