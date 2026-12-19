"""Energy-based speech / voiced-frame detection used by eaQHM analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import bilinear_zpk, filtfilt, lp2hp_zpk, lp2lp_zpk, zpk2tf

from ._numerics import legacy_median_filter

FloatArray = NDArray[np.float64]

SPEECH_THRESHOLD_DB = -60.0
VOICED_RATIO_THRESHOLD_DB = 10.0
SMOOTHED_SPEECH_THRESHOLD_DB = -50.0


# Analog prototype ``scipy.signal.ellipap(6, 0.5, 60)`` as computed by SciPy 1.5,
# which the reference implementation ran on. Later SciPy releases compute the
# elliptic functions differently (zeros move by up to 1.5e-4); because the
# 30 Hz high-pass is badly conditioned in transfer-function form, that is
# enough to flip borderline voicing decisions. Fixing the prototype keeps the
# filters, and therefore the output, independent of the installed SciPy.
_ELLIP_Z = np.array([4.625097196791897j, 1.8275266776089152j, 1.4357537050166551j,
                     -4.625097196791897j, -1.8275266776089152j, -1.4357537050166551j])
_ELLIP_P = np.array([-0.33450707709224603 - 0.330749709251665j,
                     -0.18699708051724545 - 0.8104320356306614j,
                     -0.053063302737804595 - 1.0080072703790908j,
                     -0.33450707709224603 + 0.330749709251665j,
                     -0.18699708051724545 + 0.8104320356306614j,
                     -0.053063302737804595 + 1.0080072703790908j])
_ELLIP_K = 0.000999822813323983


def ellip_coefficients(fs: float, fc: float,
                       btype: str = "highpass") -> tuple[FloatArray, FloatArray]:
    """``scipy.signal.ellip(6, 0.5, 60, 2 * fc / fs, btype)`` with a fixed prototype."""
    if btype not in ("highpass", "lowpass"):
        raise ValueError(f"btype must be 'highpass' or 'lowpass', got {btype!r}")
    warped = 2 * 2.0 * np.tan(np.pi * (2 * fc / fs) / 2.0)
    transform = lp2hp_zpk if btype == "highpass" else lp2lp_zpk
    z, p, k = transform(_ELLIP_Z, _ELLIP_P, _ELLIP_K, wo=warped)
    z, p, k = bilinear_zpk(z, p, k, fs=2.0)
    b, a = zpk2tf(z, p, k)
    return b, a


def ellip_filter(x: ArrayLike, fs: float, fc: float, btype: str = "highpass") -> FloatArray:
    """Zero-phase 6th-order elliptic filter (0.5 dB ripple, 60 dB stop band)."""
    b, a = ellip_coefficients(fs, fc, btype)
    return filtfilt(b, a, np.asarray(x, dtype=np.float64))


@dataclass(frozen=True)
class FrameGrid:
    """Frame-level decisions on a regular grid.

    Attributes
    ----------
    centers : ndarray of int
        Frame positions, in the reference's 1-based sample convention.
    is_speech, is_voiced : ndarray of bool
        Per-frame decisions.
    step : int
        Grid spacing in samples.
    """

    centers: NDArray[np.int64]
    is_speech: NDArray[np.bool_]
    is_voiced: NDArray[np.bool_]
    step: int


def detect_voiced_frames(x: ArrayLike, fs: int, lowpass_hz: float = 1500.0) -> FrameGrid:
    """Speech / non-speech and voiced / unvoiced decisions every 5 ms.

    A 30 ms frame is speech if its level (after a 30 Hz high-pass) exceeds
    -60 dB, and voiced if, in addition, the level of its low-passed version
    (``lowpass_hz``) is above -50 dB and within 10 dB of the full-band level.
    The decisions are smoothed with the reference's median-filter helper,
    which reverses them in time (see :func:`legacy_median_filter`); this is
    kept so that results match the reference implementation.
    """
    s = ellip_filter(x, fs, 30)
    n = len(s)
    s_smooth = ellip_filter(s, fs, lowpass_hz, "lowpass")

    win_len = int(round(0.03 * fs))
    if win_len % 2 == 0:
        win_len += 1
    step = int(round(0.005 * fs))
    half = (win_len - 1) / 2
    offsets = np.arange(-half - 1, half, dtype=int)

    centers = np.arange(1, n, step)
    is_speech = np.zeros(len(centers), dtype=bool)
    is_voiced = np.zeros(len(centers), dtype=bool)
    inside = (centers > half) & (centers < n - half)
    idx = centers[inside][:, None] + offsets[None, :]
    with np.errstate(divide="ignore"):
        level = 20 * np.log10(np.std(s[idx], axis=1))
        level_smooth = 20 * np.log10(np.std(s_smooth[idx], axis=1))
    speech = level > SPEECH_THRESHOLD_DB
    voiced = speech & (level - level_smooth < VOICED_RATIO_THRESHOLD_DB) & (
        level_smooth > SMOOTHED_SPEECH_THRESHOLD_DB)
    is_speech[inside] = speech
    is_voiced[inside] = voiced

    is_speech = legacy_median_filter(is_speech, 5) != 0
    is_voiced = legacy_median_filter(is_voiced, 5) != 0
    return FrameGrid(centers=centers, is_speech=is_speech, is_voiced=is_voiced,
                     step=int(centers[1] - centers[0]))
