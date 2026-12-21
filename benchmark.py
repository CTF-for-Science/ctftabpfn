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


def run(spec, out):
    task, *pairs = spec.split(",")
    options = dict(p.split("=") for p in pairs)
    for key, value in options.items():
        options[key] = {"True": True, "False": False}.get(value, int(value) if value.isdigit() else value)
    kind, excitation, horizon = task.split("_")
    horizon = int(horizon)
    n_windows, n_buildings = options.pop("windows", 16), options.pop("buildings", 16)
    full, spread = options.pop("full", False), options.pop("spread", False)
    if spread:
        n_windows *= n_buildings
    train, back, cov, truth, starts = windows(
        excitation, horizon, n_windows, n_buildings, options.pop("future", "exact"), full
    )
    group = SimpleNamespace(few_shot=kind != "zs", horizon=horizon)
    model = (SharedFitTabPFN if kind == "shared" else TabPFNTS)({"model": options}, group)
    ids = np.arange(truth.shape[2])
    begin = time.perf_counter()
    model.fit([None, train])
    fit_seconds = time.perf_counter() - begin
    # Model loading, compilation and (for `shared`) the per-building fits are
    # reported as start-up, not per forecast.
    begin = time.perf_counter()
    warm = 1 if kind == "shared" else max(1, model.settings["workers"] * model.settings["batch_windows"] // len(ids))
    warm = np.arange(warm) % len(back)
    model.predict(back[warm], None if cov is None else cov[warm], ids, starts=starts[warm])
    startup = time.perf_counter() - begin
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    if spread:
        # Window i of building j starts at entry i * buildings + j of the start times.
        pick = np.arange(len(starts)).reshape(-1, len(ids))
        pred = np.stack([
            model.predict(back[pick[:, j], :, j:j + 1], None if cov is None else cov[pick[:, j], :, j:j + 1],
                          ids[j:j + 1], starts=starts[pick[:, j]])[..., 0] for j in ids], axis=-1)
        truth = np.stack([truth[pick[:, j], :, j] for j in ids], axis=-1)
        last = np.stack([back[pick[:, j], -1, j, TARGET] for j in ids], axis=-1)[:, None]
    else:
        pred, last = model.predict(back, cov, ids, starts=starts), back[:, -1:, :, TARGET]
    seconds = time.perf_counter() - begin
    errors, naives = np.abs(pred - truth).mean(axis=1), np.abs(last - truth).mean(axis=1)  # (windows, buildings)
    if not full:
        folder = out.with_name(out.stem + "_errors")
        folder.mkdir(exist_ok=True)
        np.savez(folder / f"{spec}.npz", model=errors, persistence=naives)
    error, naive = errors.mean(), naives.mean()
    model.close() if kind != "shared" else model.models.clear()
    return {
        "spec": spec, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "forecasts": int(truth.shape[0] * truth.shape[2]), "mae": None if full else float(error), "persistence_mae": float(naive),
        "mase": None if full else float(error / naive), "s_per_forecast": seconds / (truth.shape[0] * truth.shape[2]),
        "fit_s": fit_seconds, "startup_s": startup,
        "peak_gb_main_process": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
    }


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
