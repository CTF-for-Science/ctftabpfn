"""TabPFN-TS features for fixed 15-minute windows, vectorised over windows.

These are the default features of ``tabpfn-time-series`` 1.4.0 (covariates with
lags 1 and 96 and a trailing daily mean, running index, calendar, automatic
seasonal), with three deliberate differences:

* The simulated year is unknown, so everything that depends on the weekday (day
  of week, ISO week) or the year is left out. Minute of hour, hour of day and
  day of year remain.
* The running index counts real elapsed steps. It equals the package's row count
  when the context has no gap; few-shot contexts have one (December to the
  lookback), and a row count would put the seasonal features out of phase there.
* Horizon 1 has no covariates at the forecast step. Only values already observed
  in the lookback are used: the same lags, and the mean over the previous day.

`test_tabpfn_ts.py` compares these with the package's own feature generators.
"""
import numpy as np
from scipy.signal import find_peaks

COVARIATES = [0, 1, 2, 4]  # diffuse solar, direct solar, outdoor temperature, u
TARGET = 3
DAY = 96
YEAR_DAYS = 365
MAX_PERIODS = 12


def calendar(steps):
    """(..., 6) sin/cos of minute of hour, hour of day and day of year."""
    steps = np.asarray(steps)
    day, slot = steps // DAY % YEAR_DAYS, steps % DAY
    columns = []
    # The package divides by (period - 1); kept as is.
    for index, period in ((slot % 4 * 15, 59), (slot // 4, 23), (day, YEAR_DAYS - 1)):
        angle = 2 * np.pi * index / period
        columns += [np.sin(angle), np.cos(angle)]
    return np.stack(columns, axis=-1)


def seasonal_periods(y):
    """Dominant periods of each row of `y` (n, t); (n, MAX_PERIODS), NaN-padded.

    Same algorithm as the package's `AutoSeasonalFeature` with default settings.
    """
    y = np.asarray(y, dtype=np.float64)
    n, t = y.shape
    index = np.arange(t) - (t - 1) / 2
    centred = y - y.mean(axis=1, keepdims=True)
    slope = centred @ index / (index @ index)
    window = (centred - slope[:, None] * index) * np.hanning(t)
    magnitude = np.abs(np.fft.rfft(window, n=2 * t, axis=1))
    magnitude[:, 0] = 0.0
    freqs = np.fft.rfftfreq(2 * t)
    out = np.full((n, MAX_PERIODS), np.nan)
    for i, mag in enumerate(magnitude):
        peaks, _ = find_peaks(mag, height=0.05 * mag.max())
        if len(peaks) == 0:
            peaks = np.arange(len(mag))
        top = peaks[np.argsort(mag[peaks])[::-1]][:MAX_PERIODS]
        periods = np.zeros(len(top))
        positive = freqs[top] > 0
        periods[positive] = np.round(1.0 / freqs[top][positive])
        keep = periods != 0
        top, periods = top[keep], periods[keep]
        periods, first = np.unique(periods, return_index=True)
        # Stable sort by descending magnitude, as `results.sort(reverse=True)`.
        periods = periods[np.argsort(-mag[top[first]], kind="stable")]
        out[i, : len(periods)] = periods
    return out


def seasonal(position, periods):
    """(n, t, 2 * MAX_PERIODS) sin/cos of `position` (n, t) for `periods` (n, k)."""
    valid = ~np.isnan(periods)
    angle = 2 * np.pi * position[:, :, None] / np.where(valid, periods, 1.0)[:, None, :]
    pairs = np.stack([np.sin(angle), np.cos(angle)], axis=-1) * valid[:, None, :, None]
    return pairs.reshape(*position.shape, -1)


def covariate_features(cov, observed_only):
    """Covariates, lags 1 and 96, and trailing daily mean of `cov` (n, t, 4).

    With `observed_only`, row t uses nothing later than row t - 1, and the
    covariates themselves are left out (horizon 1).
    """
    n, t, k = cov.shape
    cov = cov.astype(np.float64)

    def lag(x, steps):
        out = np.full_like(x, np.nan)
        out[:, steps:] = x[:, : max(t - steps, 0)]
        return out

    total = np.concatenate([np.zeros((n, 1, k)), np.cumsum(cov, axis=1)], axis=1)
    end = np.arange(1, t + 1)
    start = np.maximum(end - DAY, 0)
    mean = (total[:, end] - total[:, start]) / (end - start)[None, :, None]
    if observed_only:
        return np.concatenate([lag(cov, 1), lag(cov, DAY), lag(mean, 1)], axis=-1)
    return np.concatenate([cov, lag(cov, 1), lag(cov, DAY), mean], axis=-1)


def segment_features(cov, steps, origin, periods, observed_only):
    """Features of n contiguous segments.

    cov (n, t, 4) or None, steps (n, t) absolute steps, origin (n,) step of the
    first context row, periods (n, k) from `seasonal_periods`.
    """
    position = steps - np.asarray(origin)[:, None]
    parts = [] if cov is None else [covariate_features(cov, observed_only)]
    parts += [position[..., None], calendar(steps), seasonal(position, periods)]
    return np.concatenate(parts, axis=-1).astype(np.float32)
