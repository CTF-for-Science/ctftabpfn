"""Speed and accuracy of TabPFN-TS variants on the Oct-Dec validation rows.

    python benchmark.py OUT.jsonl VARIANT [VARIANT ...]

A variant is `task[,key=value...]`, with task zs|fs|shared _ PI|RW _ 1|96, e.g.
`fs_PI_96,version=v2,n_estimators=2`. Special keys: windows, buildings (sizes),
future=exact|noisy|shuffled (covariates over the horizon), full=True (few-shot context
of all 8,832 Oct-Dec rows, as in the full run; timing only, because that context
contains the validation rows, so no scores are given), spread=True (each building
gets its own start times). Never reads year 2.

Absolute errors per forecast go to OUT_errors/SPEC.npz, for `compare.py`.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from features import COVARIATES, DAY, TARGET
from shared_fit import SharedFitTabPFN
from tabpfn_ts import OCTDEC_START, TabPFNTS

DATA = Path(__file__).resolve().parents[2] / "data/buildings/train"
VALIDATION_ROWS = 2_688


def load(name):
    with np.load(DATA / name) as f:
        return f["data"]


def windows(excitation, horizon, n_windows, n_buildings, future, full):
    data = load(f"targets_{excitation}_octdec.npz")
    if data.shape[-1] != 5:
        raise SystemExit(f"Expected 5 channels, found {data.shape[-1]}: old dataset")
    data = data[:, np.linspace(0, data.shape[1] - 1, min(n_buildings, data.shape[1])).astype(int)]
    split = len(data) - VALIDATION_ROWS
    first = np.linspace(split + DAY, len(data) - horizon, n_windows).astype(int)
    back = np.stack([data[f - DAY : f] for f in first])
    truth = np.stack([data[f : f + horizon, :, TARGET] for f in first])
    cov = None
    if horizon > 1:
        cov = np.stack([data[f : f + horizon][..., COVARIATES] for f in first])
        if future == "shuffled":
            cov = cov[np.random.default_rng(0).permutation(len(cov))]
        elif future == "noisy":
            noisy = load(f"targets_{excitation}_octdec_noisy_weather.npz")
            keep = np.linspace(0, noisy.shape[1] - 1, data.shape[1]).astype(int)
            cov[..., :3] = np.stack([noisy[f : f + horizon][:, keep] for f in first])
    if full:  # pretend the windows lie after the whole Oct-Dec block
        return data, back, cov, truth, OCTDEC_START + first + len(data)
    return data[:split], back, cov, truth, OCTDEC_START + first


def parse(spec):
    """Split `task,key=value,...` into kind, excitation, horizon and a dict of options."""
    task, *pairs = spec.split(",")
    options = {}
    for pair in pairs:
        key, value = pair.split("=")
        if value in ("True", "False"):
            options[key] = value == "True"
        else:
            options[key] = int(value) if value.isdigit() else value
    kind, excitation, horizon = task.split("_")
    return kind, excitation, int(horizon), options


def warm_up(model, kind, back, cov, starts, ids):
    """Load the weights and fill every worker once, so that this is not timed as forecasting."""
    count = 1
    if kind != "shared":  # its first call already fits every building
        count = max(1, model.settings["workers"] * model.settings["batch_windows"] // len(ids))
    rows = np.arange(count) % len(back)
    model.predict(back[rows], None if cov is None else cov[rows], ids, starts=starts[rows])


def predict_together(model, back, cov, truth, starts, ids):
    """Every building at the same start times. Returns forecast, truth and last observed temperature."""
    return model.predict(back, cov, ids, starts=starts), truth, back[:, -1:, :, TARGET]


def predict_spread(model, back, cov, truth, starts, ids):
    """Every building at its own start times: building j takes entries j, j + buildings, ... of `starts`."""
    forecasts, truths, lasts = [], [], []
    for j in ids:
        rows = np.arange(j, len(starts), len(ids))
        own = slice(j, j + 1)
        future = None if cov is None else cov[rows][:, :, own]
        forecasts.append(model.predict(back[rows][:, :, own], future, ids[own], starts=starts[rows]))
        truths.append(truth[rows][:, :, own])
        lasts.append(back[rows][:, -1:, own, TARGET])
    return tuple(np.concatenate(parts, axis=2) for parts in (forecasts, truths, lasts))


def save_errors(out, spec, errors, persistence):
    folder = out.with_name(out.stem + "_errors")
    folder.mkdir(exist_ok=True)
    np.savez(folder / f"{spec}.npz", model=errors, persistence=persistence)


def run(spec, out):
    kind, excitation, horizon, options = parse(spec)
    n_windows, n_buildings = options.pop("windows", 16), options.pop("buildings", 16)
    full, spread = options.pop("full", False), options.pop("spread", False)
    future = options.pop("future", "exact")
    if spread:
        n_windows *= n_buildings
    train, back, cov, truth, starts = windows(excitation, horizon, n_windows, n_buildings, future, full)
    ids = np.arange(truth.shape[2])

    model_class = SharedFitTabPFN if kind == "shared" else TabPFNTS
    model = model_class({"model": options}, SimpleNamespace(few_shot=kind != "zs", horizon=horizon))
    model.fit([None, train])
    begin = time.perf_counter()
    warm_up(model, kind, back, cov, starts, ids)
    startup = time.perf_counter() - begin

    torch.cuda.reset_peak_memory_stats()
    predict = predict_spread if spread else predict_together
    begin = time.perf_counter()
    forecast, truth, last = predict(model, back, cov, truth, starts, ids)
    seconds = time.perf_counter() - begin
    model.close()

    errors = np.abs(forecast - truth).mean(axis=1)  # (windows, buildings)
    persistence = np.abs(last - truth).mean(axis=1)
    row = {
        "spec": spec,
        "gpu": torch.cuda.get_device_name(0),
        "forecasts": errors.size,
        "s_per_forecast": seconds / errors.size,
        "startup_s": startup,
        "peak_gb_main_process": torch.cuda.max_memory_allocated() / 1e9,
        "persistence_mae": float(persistence.mean()),
        "mae": None,
        "mase": None,
    }
    if not full:  # the full context contains the validation rows
        save_errors(out, spec, errors, persistence)
        row["mae"] = float(errors.mean())
        row["mase"] = float(errors.mean() / persistence.mean())
    return row


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for spec in sys.argv[2:]:
        try:
            row = run(spec, out)
        except Exception as error:  # keep going: an out-of-memory variant is a result
            row = {"spec": spec, "error": f"{type(error).__name__}: {str(error)[:300]}"}
        torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
