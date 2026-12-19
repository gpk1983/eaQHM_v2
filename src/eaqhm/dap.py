"""Discrete All-Pole (DAP) spectral envelope estimation.

A. El-Jaroudi and J. Makhoul, "Discrete all-pole modeling," IEEE Trans.
Signal Processing, 39(2), 1991, pp. 411-423.

Given power values ``P_m`` at a discrete set of frequencies ``w_m`` (here the
squared amplitudes of the sinusoidal components), DAP fits the all-pole model
``P(w) = 1 / |A(w)|^2``, ``A(w) = sum_k a_k exp(-j k w)``, by minimising the
discrete Itakura-Saito distance

    E_IS = 1/N sum_m [ P_m / P(w_m) - log(P_m / P(w_m)) - 1 ].

Setting the derivatives with respect to ``a_i`` to zero gives

    sum_k a_k R(i - k) = h(-i),    i = 0..p,

with ``R(i) = 1/N sum_m P_m cos(i w_m)`` and
``h(-i) = 1/N sum_m Re(exp(-j i w_m) / A(w_m))``, which is solved by the
fixed-point iteration ``a <- T(R)^-1 h(a)`` started from linear prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_toeplitz

FloatArray = NDArray[np.float64]


def dap_order(fs: float) -> int:
    """All-pole order used in the thesis (Eq. 5.16): ``fs / 1000 + 2``."""
    return int(round(fs / 1000)) + 2


@dataclass(frozen=True)
class AllPoleEnvelope:
    """All-pole power envelope ``1 / |A(w)|^2`` (coefficients ``a``, ``a[0]`` free)."""

    a: FloatArray
    fs: float

    def power(self, freqs_hz: ArrayLike) -> FloatArray:
        w = 2 * np.pi * np.asarray(freqs_hz, dtype=np.float64) / self.fs
        resp = np.exp(-1j * np.outer(w, np.arange(len(self.a)))) @ self.a
        return 1.0 / np.abs(resp) ** 2

    def amplitude(self, freqs_hz: ArrayLike) -> FloatArray:
        """Envelope in amplitude units, ``1 / |A(w)|``."""
        return np.sqrt(self.power(freqs_hz))


def _limit_pole_radius(a: FloatArray, r_max: float) -> FloatArray:
    """Scale every root of ``A(z)`` with ``|z| > r_max`` back to ``r_max``."""
    z = np.roots(a)
    big = np.abs(z) > r_max
    if not big.any():
        return a
    z[big] *= r_max / np.abs(z[big])
    return a[0] * np.real(np.poly(z))


def _is_distance(power: FloatArray, model: FloatArray) -> float:
    r = power / model
    return float(np.mean(r - np.log(r) - 1))


def dap(freqs_hz: ArrayLike, amplitudes: ArrayLike, fs: float, order: int | None = None,
        max_iter: int = 200, damping: float = 0.5, tol: float = 1e-3,
        min_bandwidth_hz: float = 50.0) -> AllPoleEnvelope:
    """Fit a DAP envelope to sinusoidal amplitudes at the given frequencies.

    Parameters
    ----------
    freqs_hz, amplitudes : array_like
        Component frequencies (Hz, in ``(0, fs/2)``) and amplitudes.
    fs : float
        Sampling rate (Hz).
    order : int, optional
        Model order; default :func:`dap_order` (``fs/1000 + 2``). Lowered to
        ``N - 1`` when fewer than ``order + 1`` components are given.
    max_iter, damping, tol
        Fixed-point iteration controls: ``a <- a + damping * (T(R)^-1 h - a)``,
        stopped when the IS distance improves by less than ``tol`` (relative)
        in one iteration. The iterate with the lowest IS distance is returned.
    min_bandwidth_hz : float
        Poles are pulled inside the radius ``exp(-pi * min_bandwidth_hz / fs)``
        after each iteration (0 disables this).

    Notes
    -----
    Run to full convergence without a bandwidth floor, the discrete IS
    criterion is minimised by moving poles onto the unit circle *between*
    the given frequencies: the IS distance improves by only a few percent
    while the envelope grows peaks between them, by a median of 11-17 dB and
    up to 73 dB above the largest data amplitude (measured on LibriTTS-R
    speech, ``f0`` 100-250 Hz). Such peaks are invisible at the
    original frequencies but are hit when the envelope is resampled at
    ``rho * f_k`` for pitch scaling. The defaults (``tol=1e-3``, 50 Hz
    floor) keep about 90 % of the IS reduction of the unconstrained solution
    while bounding the envelope. ``tol=1e-9, min_bandwidth_hz=0`` gives the
    plain El-Jaroudi & Makhoul iteration.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    power = np.asarray(amplitudes, dtype=np.float64) ** 2
    keep = (f > 0) & (f < fs / 2) & (power > 0)
    f, power = f[keep], power[keep]
    if f.size == 0:
        return AllPoleEnvelope(a=np.array([np.inf]), fs=fs)  # zero envelope
    p = dap_order(fs) if order is None else order
    p = max(0, min(p, f.size - 1))
    w = 2 * np.pi * f / fs
    lags = np.arange(p + 1)
    basis = np.exp(-1j * np.outer(w, lags))  # (N, p+1)
    r = (power[:, None] * np.cos(np.outer(w, lags))).mean(axis=0)
    r[0] *= 1 + 1e-9  # numerical safety for nearly singular spectra

    # Linear-prediction start: Yule-Walker on R, scaled so the gain is absorbed in a.
    if p > 0:
        pred = solve_toeplitz(r[:p], -r[1:p + 1])
        a = np.concatenate(([1.0], pred))
    else:
        a = np.array([1.0])
    err = float(r @ a)
    a = a / np.sqrt(max(err, 1e-300))

    r_max = np.exp(-np.pi * min_bandwidth_hz / fs) if min_bandwidth_hz > 0 else np.inf
    if p > 0 and np.isfinite(r_max):
        a = _limit_pole_radius(a, r_max)
    best_a, best_d = a, _is_distance(power, 1.0 / np.abs(basis @ a) ** 2)
    prev = best_d
    for _ in range(max_iter):
        h = np.real(basis / (basis @ a)[:, None]).mean(axis=0)
        target = solve_toeplitz(r, h)
        a = a + damping * (target - a)
        if p > 0 and np.isfinite(r_max):
            a = _limit_pole_radius(a, r_max)
        d = _is_distance(power, 1.0 / np.abs(basis @ a) ** 2)
        if d < best_d:
            best_a, best_d = a, d
        if prev - d <= tol * max(abs(prev), 1e-12):
            break
        prev = d
    return AllPoleEnvelope(a=best_a, fs=fs)
