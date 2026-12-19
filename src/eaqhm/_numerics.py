"""Small numerical helpers that reproduce the reference implementation exactly.

The reference (2021) implementation relied on ``scipy.interpolate.interp1d``,
``scipy.signal.lfilter`` and a few ad hoc helpers. Their floating-point
behaviour is reproduced here with plain NumPy/SciPy calls so that results do
not depend on deprecated APIs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import make_interp_spline

FloatArray = NDArray[np.float64]


def interp_linear(x: ArrayLike, y: ArrayLike, x_new: ArrayLike) -> FloatArray:
    """Piecewise-linear interpolation along the first axis of ``y``.

    Uses the same formula as ``scipy.interpolate.interp1d(kind="linear")``,
    ``slope * (x_new - x_lo) + y_lo``, which is not bit-identical to
    :func:`numpy.interp`. Points outside ``[x[0], x[-1]]`` are extrapolated
    from the first/last segment (``interp1d`` would raise instead).
    ``x`` must be strictly increasing.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)
    idx = np.clip(np.searchsorted(x, x_new), 1, len(x) - 1)
    lo = idx - 1
    x_lo, x_hi = x[lo], x[idx]
    y_lo, y_hi = y[lo], y[idx]
    extra = (slice(None),) + (None,) * (y.ndim - 1)
    slope = (y_hi - y_lo) / (x_hi - x_lo)[extra]
    return slope * (x_new - x_lo)[extra] + y_lo


def interp_cubic(x: ArrayLike, y: ArrayLike, x_new: ArrayLike) -> FloatArray:
    """Not-a-knot cubic spline interpolation (``interp1d(kind=3)``), with extrapolation."""
    xs = np.asarray(x, dtype=np.float64)
    spline = make_interp_spline(xs, np.asarray(y, dtype=np.float64), k=3)
    return spline(np.asarray(x_new, dtype=np.float64))


def legacy_median_filter(x: ArrayLike, order: int = 5) -> FloatArray:
    """Reproduce the reference ``misc.medfilt`` exactly, including its defects.

    The reference helper was meant to be a median filter of length ``order``
    but (i) it takes the median of ``order - 1`` samples and (ii) it returns
    the filtered sequence time-reversed. Both are kept here because the
    voiced/unvoiced decision, and hence the output of the voiced-only mode,
    depends on them. Values are 0, 0.5 or 1 for boolean input.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    half = (order - 1) / 2
    if half == 0:
        return x.copy()
    pad = int(half)
    xp = np.concatenate((x[0] * np.ones(pad), x, x[n - 1] * np.ones(pad)))
    width = order - 1
    rows = np.arange(n)[:, None]
    cols = np.arange(width)[None, :]
    # toeplitz(flipud(xp[:n]), xp[n:n + width]) followed by fliplr
    idx = np.where(cols <= rows, n - 1 - rows + cols, n + cols - rows)
    windows = xp[idx][:, ::-1]
    return np.median(windows, axis=1)
