"""SWIPE' pitch estimator (Camacho & Harris, 2008), as used by the reference code.

This is a NumPy-only rewrite of the Python SWIPE' port bundled with the
reference implementation (itself derived from https://github.com/dishagarg/SWIPE).
It reproduces that port's output, including its departures from Camacho's
MATLAB ``swipep.m``, because eaQHM's harmonic grid at the first adaptation is
built from this f0 track:

* the strength of the highest pitch candidate of every window size is never
  computed (it stays 0);
* the prime-harmonic kernel also includes harmonic 1 and, when prime, ``n + 1``;
* the parabolic refinement is offset by one fine-grid bin (1/768 octave,
  about 1.6 cents flat);
* the spectrogram time axis is shifted by one hop (``[0, t[:-1]]``).

The spectrogram is computed exactly as ``matplotlib.mlab.specgram`` does in
PSD mode, without needing matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._numerics import interp_linear

FloatArray = NDArray[np.float64]

_DT = 0.001  # output hop (s)
_DLOG2P = 1.0 / 96.0  # pitch-candidate spacing (octaves)
_DERBS = 0.1  # spectral sampling (ERBs)
_HOP_CYCLES = 4
_K = 2  # Hann window parameter


@dataclass(frozen=True)
class PitchTrack:
    """SWIPE' output: times (s), pitch (Hz) and pitch strength."""

    times: FloatArray
    f0: FloatArray
    strength: FloatArray

    def as_array(self) -> FloatArray:
        """Return an ``(n, 3)`` array ``[t, f0, strength]`` (reference layout)."""
        return np.column_stack((self.times, self.f0, self.strength))


def hz2erbs(hz: ArrayLike) -> FloatArray:
    """Hertz to ERB-rate scale."""
    return 21.4 * np.log10(1 + np.asarray(hz, dtype=np.float64) / 229)


def erbs2hz(erbs: ArrayLike) -> FloatArray:
    """ERB-rate scale to Hertz."""
    return (np.power(10, np.divide(erbs, 21.4)) - 1) * 229


def _psd_specgram(x: FloatArray, nfft: int, fs: float, window: FloatArray,
                  noverlap: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """One-sided PSD spectrogram, identical to ``matplotlib.mlab.specgram``."""
    step = nfft - noverlap
    n_frames = (len(x) - noverlap) // step
    starts = np.arange(n_frames) * step
    frames = x[starts[None, :] + np.arange(nfft)[:, None]]
    spec = np.fft.fft(frames * window.reshape((-1, 1)), n=nfft, axis=0)[: nfft // 2 + 1, :]
    spec = np.conj(spec) * spec
    spec[slice(1, -1) if nfft % 2 == 0 else slice(1, None)] *= 2.0
    spec /= fs
    spec /= (np.abs(window) ** 2).sum()
    freqs = np.fft.fftfreq(nfft, 1 / fs)[: nfft // 2 + 1]
    if nfft % 2 == 0:
        freqs[-1] *= -1
    times = np.arange(nfft / 2, len(x) - nfft / 2 + 1, step) / fs
    return (np.asarray(spec.real, dtype=np.float64), np.asarray(freqs, dtype=np.float64),
            np.asarray(times, dtype=np.float64))


def _primes_upto(n: int) -> list[int]:
    """Integers in ``[1, n + 1]`` with no divisor in ``[2, sqrt(i)]`` (1 included)."""
    return [i for i in range(1, n + 2) if all(i % d for d in range(2, int(np.sqrt(i)) + 1))]


def _kernel(f: FloatArray, pc: float) -> FloatArray:
    """Normalised prime-harmonic cosine kernel for one pitch candidate."""
    n = np.trunc(f[-1] / pc - 0.75)
    k = np.zeros(f.size)
    q = f / pc
    for i in _primes_upto(int(n)):
        a = np.abs(q - i)
        p = a < 0.25
        k[p] = np.cos(2 * np.pi * q[p])
        v = np.logical_and(0.25 < a, a < 0.75)
        k[v] = np.cos(2 * np.pi * q[v]) / 2
    k = k * np.sqrt(np.divide(1, f))
    return k / np.linalg.norm(k[k > 0.0])


def _pitch_strength(f: FloatArray, loudness: FloatArray, pc: FloatArray) -> FloatArray:
    """Pitch strength of each candidate in ``pc`` (last candidate left at 0)."""
    norm = np.sqrt(np.sum(loudness * loudness, axis=0))
    norm[norm == 0] = np.inf
    loudness = loudness / norm[None, :]
    strength = np.zeros((len(pc), loudness.shape[1]))
    for j in range(len(pc) - 1):
        strength[j, :] = _kernel(f, pc[j]) @ loudness
    return strength


def swipep(x: ArrayLike, fs: float, f0_range: tuple[float, float]) -> PitchTrack:
    """Estimate pitch every 1 ms between ``f0_range[0]`` and ``f0_range[1]`` Hz.

    Parameters
    ----------
    x : array_like
        Mono signal.
    fs : float
        Sampling rate (Hz).
    f0_range : (float, float)
        Pitch search range (Hz).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    plim = np.asarray(f0_range, dtype=np.float64)
    t = np.arange(0, len(x) / float(fs), _DT)

    log2pc = np.arange(np.log2(plim[0]), np.log2(plim[-1]), _DLOG2P)
    pc = np.power(2, log2pc)
    S = np.zeros((len(pc), len(t)))

    log_ws = np.round(np.log2(4 * _K * (float(fs) / plim)))
    ws = np.power(2, np.arange(log_ws[0], log_ws[1] - 1, -1))
    p_opt = 4 * _K * (fs / ws)
    d = 1 + log2pc - np.log2(4 * _K * (fs / ws[0]))
    f_erbs = erbs2hz(np.arange(float(hz2erbs(pc[0] / 4)), float(hz2erbs(fs / 2)), _DERBS))

    Si = np.zeros((0, len(t)))
    for i in range(len(ws)):
        w_len = int(ws[i])
        dn = round(_HOP_CYCLES * fs / p_opt[i])
        xzp = np.concatenate((np.zeros(w_len // 2), x, np.zeros(int(dn + w_len / 2))))
        window = np.hanning(w_len)
        overlap = int(max(0, round(w_len - dn)))
        X, f, ti = _psd_specgram(xzp, w_len, fs, window, overlap)

        loudness = np.sqrt(np.maximum(0, interp_linear(f, X, f_erbs)))

        if i == len(ws) - 1:
            j = np.flatnonzero(d - (i + 1) > -1)
            k = np.flatnonzero(d[j] - (i + 1) < 0)
        elif i == 0:
            j = np.flatnonzero(d - (i + 1) < 1)
            k = np.flatnonzero(d[j] - (i + 1) > 0)
        else:
            j = np.flatnonzero(np.abs(d - (i + 1)) < 1)
            k = np.arange(len(j))
        Si = _pitch_strength(f_erbs, loudness, pc[j])

        if Si.shape[1] > 1:
            ti = np.concatenate(([0.0], ti[:-1]))
            Si = interp_linear(ti, Si.T, t).T
        else:
            Si = np.full((len(Si), len(t)), np.nan)

        mu = np.ones(j.size)
        mu[k] = 1 - np.abs(d[j[k]] - (i + 1))
        S[j, :] = S[j, :] + mu[:, None] * Si

    n_out = Si.shape[1]
    p = np.full(n_out, np.nan)
    s = np.full(n_out, np.nan)
    for col in range(n_out):
        s[col] = S[:, col].max(0)
        i_max = int(np.argmax(S[:, col]))
        if i_max == 0 or i_max == len(pc) - 1:
            p[col] = pc[0]
            continue
        idx = np.arange(i_max - 1, i_max + 2)
        tc = np.divide(1, pc[idx])
        ntc = ((tc / tc[1]) - 1) * 2 * np.pi
        c = np.polyfit(ntc, S[idx, col], 2)
        fine = np.arange(np.log2(pc[idx[0]]), np.log2(pc[idx[2]]), 0.0013021)
        ftc = np.divide(1, np.power(2, fine))
        nftc = ((ftc / tc[1]) - 1) * 2 * np.pi
        vals = np.polyval(c, nftc)
        s[col] = vals.max(0)
        p[col] = 2 ** (np.log2(pc[idx[0]]) + (int(np.argmax(vals)) - 1) / 768)
    return PitchTrack(times=t, f0=p, strength=s)
