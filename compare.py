"""Paired comparison of benchmark variants: python compare.py ERRORS_DIR REFERENCE VARIANT [...]

Prints the difference in MAE from the reference on the same forecasts, with a
standard error clustered by building (windows of one building are not independent).
"""
import sys
from pathlib import Path

import numpy as np


def load(folder, spec):
    with np.load(Path(folder) / f"{spec}.npz") as f:
        return f["model"].astype(float), f["persistence"].astype(float)


folder, reference, *variants = sys.argv[1:]
base, naive = load(folder, reference)
print(f"{reference}: n={base.size} buildings={base.shape[1]} MAE={base.mean():.4f} MASE={base.mean() / naive.mean():.4f}")
for spec in variants:
    error, other = load(folder, spec)
    assert np.array_equal(naive, other), "not the same forecasts"
    per_building = (error - base).mean(axis=0)
    se = per_building.std(ddof=1) / np.sqrt(len(per_building))
    print(f"{spec}: MAE={error.mean():.4f} MASE={error.mean() / naive.mean():.4f} "
          f"difference={per_building.mean():+.4f} SE={se:.4f} ({100 * per_building.mean() / base.mean():+.1f}%)")
