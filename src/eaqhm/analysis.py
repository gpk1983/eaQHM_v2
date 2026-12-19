"""Full-band speech analysis and synthesis with the extended adaptive
Quasi-Harmonic Model (eaQHM).

The algorithm follows G. P. Kafentzis, O. Rosec and Y. Stylianou, "Robust
full-band adaptive sinusoidal analysis and synthesis of speech", ICASSP 2014,
as implemented in P. Antivasis's 2021 Python code. ``EaQHMConfig.legacy()``
reproduces that implementation's output (SRER and waveform) to floating-point
tolerance. The default settings correct three of its defects (see
``README.md``), which makes the adaptation work on male speech.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._numerics import interp_cubic, interp_linear
from .swipe import swipep
from .vad import detect_voiced_frames, ellip_filter

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

Gender = Literal["male", "female", "child", "other"]

#: Pitch search ranges (Hz) of the reference implementation.
LEGACY_F0_RANGES: dict[str, tuple[float, float]] = {
    "male": (70, 180),
    "female": (160, 300),
    "child": (300, 600),
    "other": (70, 500),
}

#: Default pitch search ranges (Hz). The male ceiling is raised from 180 Hz:
#: male f0 often exceeds 180 Hz on stressed syllables, and estimates clipped
#: to the ceiling (or halved) can make the first adaptation diverge.
F0_RANGES: dict[str, tuple[float, float]] = {**LEGACY_F0_RANGES, "male": (70, 250)}

_MIN_SPLINE_POINTS = 4
_AMP_EPS = 10e-5  # regulariser of the amplitude ratio in the eaQHM basis
_DYNAMIC_RANGE_DB = 150.0  # components weaker than (max - 150 dB) are dropped
_FALLBACK_FREQ = 140.0  # Hz, used when a frame has no component to adapt
_FALLBACK_AMP = 10e-4


@dataclass(frozen=True)
class EaQHMConfig:
    """Analysis settings.

    Attributes
    ----------
    step : int
        Analysis hop in samples.
    max_adaptations : int
        Maximum number of eaQHM adaptations after the initial QHM pass.
    pitch_periods : float
        Analysis window length in local pitch periods.
    analysis_window : int
        Margin, in hops, kept unanalysed at both ends of the signal.
    full_waveform : bool
        Analyse the whole waveform (True) or only the detected voiced regions.
    highpass_hz : float
        Optional high-pass pre-filter cut-off (Hz); 0 disables it.
    n_partials : int
        Maximum number of components; 0 derives it from the f0 track.
    fix_negative_frequencies : bool
        Correct a defect of the reference code in which the negative-frequency
        half of the eaQHM basis uses time-reversed amplitude and frequency
        tracks. On by default; off in :meth:`legacy`.
    fix_stale_f0 : bool
        Correct a defect of the reference code in which the frequency-mismatch
        threshold of every adaptation uses the f0 of the last analysed frame
        of the first pass instead of each frame's own f0. On by default; off
        in :meth:`legacy`.
    f0_strength_threshold : float or None
        SWIPE' estimates whose pitch strength is below this value are replaced
        by linear interpolation between the neighbouring stronger estimates
        before the harmonic grid of the first pass is built. Without it, weak
        frames between voiced segments take the bottom of the search range
        (e.g. 157 -> 71 -> 177 Hz in 15 ms), the first-pass tracks swing
        wildly there, and the first eaQHM adaptation can diverge, which stops
        the adaptation on many male utterances. ``None`` disables it, as in
        the reference code (see :meth:`legacy`).
    legacy_f0_ranges : bool
        Use the reference's pitch ranges (:data:`LEGACY_F0_RANGES`, male
        70-180 Hz) instead of :data:`F0_RANGES` (male 70-250 Hz).
    """

    step: int = 15
    max_adaptations: int = 10
    pitch_periods: float = 3
    analysis_window: int = 32
    full_waveform: bool = True
    highpass_hz: float = 0.0
    n_partials: int = 0
    fix_negative_frequencies: bool = True
    fix_stale_f0: bool = True
    f0_strength_threshold: float | None = 0.3
    legacy_f0_ranges: bool = False

    @classmethod
    def legacy(cls, **overrides: object) -> EaQHMConfig:
        """Settings that reproduce the 2021 implementation exactly."""
        base: dict[str, object] = {"fix_negative_frequencies": False, "fix_stale_f0": False,
                                   "f0_strength_threshold": None, "legacy_f0_ranges": True}
        return cls(**{**base, **overrides})  # type: ignore[arg-type]


@dataclass
class EaQHMResult:
    """Output of :func:`analyze`.

    Tracks are sample-rate arrays of shape ``(n_samples, n_components)``;
    component ``k`` (0-based) starts as harmonic ``k + 1``. The signal model is
    ``a0 + 2 * sum_k amplitudes[:, k] * cos(phases[:, k])``.

    Attributes
    ----------
    reconstruction : ndarray
        Resynthesised signal from the best adaptation.
    srer : list of float
        Signal-to-reconstruction-error ratio (dB) of every adaptation run,
        including the last one, which triggered the stop when it did not improve.
    a0, amplitudes, frequencies, phases : ndarray
        Tracks of the best adaptation (DC, instantaneous amplitude, frequency
        in Hz and phase in rad).
    frame_samples : ndarray of int
        0-based sample index of every analysis frame centre.
    frame_is_speech, frame_is_voiced : ndarray of bool
        Whether each frame was inside the analysed region / analysed.
    f0 : ndarray
        f0 (Hz) used to initialise each frame (0 where not analysed).
    fs : int
        Sampling rate.
    elapsed : float
        Wall-clock time (s).
    """

    reconstruction: FloatArray
    srer: list[float]
    a0: FloatArray
    amplitudes: FloatArray
    frequencies: FloatArray
    phases: FloatArray
    frame_samples: NDArray[np.int64]
    frame_is_speech: NDArray[np.bool_]
    frame_is_voiced: NDArray[np.bool_]
    f0: FloatArray
    fs: int
    elapsed: float = 0.0
    config: EaQHMConfig = field(default_factory=EaQHMConfig)

    @property
    def best_srer(self) -> float:
        """SRER (dB) of the returned reconstruction."""
        return float(max(self.srer))

    @property
    def n_adaptations(self) -> int:
        """Index of the adaptation whose tracks are returned (0 = initial QHM pass)."""
        return int(np.argmax(self.srer))

    def frame_components(self, i: int) -> dict[str, FloatArray | float]:
        """Parameters at analysis frame ``i`` (DC, amplitudes, frequencies, phases).

        Arrays stop at the highest active component; inactive ones are zero.
        """
        n = int(self.frame_samples[i])
        active = np.flatnonzero(self.amplitudes[n])
        last = active[-1] + 1 if active.size else 0
        return {
            "a0": float(self.a0[n]),
            "amplitudes": self.amplitudes[n, :last].copy(),
            "frequencies": self.frequencies[n, :last].copy(),
            "phases": self.phases[n, :last].copy(),
        }


def synthesize(a0: ArrayLike, amplitudes: ArrayLike, phases: ArrayLike) -> FloatArray:
    """Resynthesise ``a0 + 2 * sum_k amplitudes_k * cos(phases_k)``."""
    a0 = np.asarray(a0, dtype=np.float64)
    return a0 + 2 * np.multiply(np.asarray(amplitudes), np.cos(np.asarray(phases))).sum(axis=1)


def srer(reference: ArrayLike, estimate: ArrayLike) -> float:
    """Signal-to-reconstruction-error ratio in dB: ``20 log10(std(x) / std(x - y))``."""
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    return float(20 * np.log10(np.std(x) / np.std(x - y)))


# ----------------------------------------------------------------------------
# Least-squares estimators
# ----------------------------------------------------------------------------

def _solve_ls(basis: ComplexArray, window: FloatArray, segment: FloatArray) -> ComplexArray:
    """Weighted LS fit of ``segment`` on ``basis`` (normal equations)."""
    weighted = basis * window[:, None]
    weighted_h = np.conjugate(weighted.T)
    gram = weighted_h @ weighted
    rhs = weighted_h @ (window * segment)
    return np.linalg.solve(gram, rhs)


def qhm_ls(segment: FloatArray, freqs: FloatArray, window: FloatArray,
           fs: float) -> tuple[ComplexArray, ComplexArray]:
    """Quasi-harmonic LS fit with stationary frequencies.

    Model ``sum_k (a_k + n b_k) exp(j 2 pi f_k n / fs)`` over ``n = -N..N``.
    Returns the complex amplitudes ``a_k`` and slopes ``b_k``.
    """
    n_comp = len(freqs)
    half = (len(segment) - 1) / 2
    n = np.arange(-half, half + 1)[:, None]
    phase = (n * 2 * np.pi * freqs) / fs
    expo = np.cos(phase) + 1j * np.sin(phase)
    basis = np.concatenate((expo, n * expo), axis=1)
    coef = _solve_ls(basis, window, segment)
    return coef[:n_comp], coef[n_comp:]


def eaqhm_ls(segment: FloatArray, am: FloatArray, fm: FloatArray, window: FloatArray,
             fs: float) -> tuple[ComplexArray, ComplexArray]:
    """Extended adaptive QHM LS fit with time-varying amplitude/frequency basis.

    ``am`` and ``fm`` are ``(2N + 1, K)`` tracks; the basis phase is the
    running sum of ``fm``, referenced to the window centre, and the basis
    amplitude is ``(eps + am) / (eps + am[centre])``.
    """
    length, n_comp = fm.shape
    mid = (length - 1) // 2
    n = np.arange(-mid, mid + 1)[:, None]
    phase_track = np.cumsum(fm, axis=0)
    phase_track = phase_track - phase_track[mid]
    phase = (2 * np.pi * phase_track) / fs
    expo = np.cos(phase) + 1j * np.sin(phase)
    expo = np.divide(_AMP_EPS + am, am[mid][None, :] + _AMP_EPS) * expo
    basis = np.concatenate((expo, n * expo), axis=1)
    coef = _solve_ls(basis, window, segment)
    return coef[:n_comp], coef[n_comp:]


def frequency_mismatch(amplitudes: ComplexArray, slopes: ComplexArray, fs: float) -> FloatArray:
    """QHM frequency-mismatch estimate (Hz) from amplitudes and slopes."""
    num = amplitudes.real * slopes.imag - amplitudes.imag * slopes.real
    return fs / (2 * np.pi) * np.divide(num, np.abs(amplitudes) ** 2)


# ----------------------------------------------------------------------------
# Track handling
# ----------------------------------------------------------------------------

def _fill_track(fm: FloatArray, am: FloatArray) -> None:
    """In place: hold edge values and linearly bridge zero gaps of one track."""
    n = len(fm)
    nonzero = np.flatnonzero(fm)
    if fm[0] == 0 or fm[n - 1] == 0:
        knots = nonzero
        if fm[0] == 0:
            fm[0] = fm[nonzero[0]]
            am[0] = am[nonzero[0]]
            knots = np.insert(knots, 0, 0)
        if fm[n - 1] == 0:
            fm[n - 1] = fm[knots[-1]]
            am[n - 1] = am[knots[-1]]
            knots = np.append(knots, n - 1)
    else:
        knots = nonzero
    grid = np.arange(n)
    fm[:] = interp_linear(knots, fm[knots], grid)
    am[:] = interp_linear(knots, am[knots], grid)


def _fill_tracks(fm: FloatArray, am: FloatArray) -> None:
    """Apply :func:`_fill_track` to every column; full columns are done at once."""
    n = fm.shape[0]
    full = np.all(fm != 0, axis=0)
    if np.any(full):
        grid = np.arange(n)
        fm[:, full] = interp_linear(grid, fm[:, full], grid)
        am[:, full] = interp_linear(grid, am[:, full], grid)
    for k in np.flatnonzero(~full):
        col_f, col_a = fm[:, k].copy(), am[:, k].copy()
        _fill_track(col_f, col_a)
        fm[:, k], am[:, k] = col_f, col_a


def phase_interpolation(omega: FloatArray, phase: FloatArray,
                        knots: NDArray[np.int64]) -> FloatArray:
    """Phase track between ``knots`` by frequency integration with a smooth
    sine-shaped correction that meets the measured phases at the knots.

    ``omega`` is the instantaneous frequency in rad/sample on the full grid.
    Returns the phase on ``knots[0]..knots[-1]``.
    """
    out = np.zeros(knots[-1] - knots[0] + 1)
    lengths = np.diff(knots)
    if lengths.size and np.all(lengths == lengths[0]):
        return _phase_interp_uniform(omega, phase, knots, int(lengths[0]))
    base = knots[0]
    for a, b in zip(knots[:-1], knots[1:], strict=False):
        seg = np.cumsum(omega[a:b + 1])
        seg += phase[a] - seg[0]
        m = np.round((seg[-1] - phase[b]) / (2 * np.pi))
        err = np.pi * (seg[-1] - phase[b] - 2 * np.pi * m) / (2 * (b - a))
        t = np.arange(0, b - a + 1)
        seg -= np.cumsum(np.sin(np.pi * t / (b - a)) * err)
        out[a - base:b - base + 1] = seg
    return out


def _phase_interp_uniform(omega: FloatArray, phase: FloatArray, knots: NDArray[np.int64],
                          length: int) -> FloatArray:
    """Vectorised :func:`phase_interpolation` for equally spaced knots."""
    starts = knots[:-1]
    idx = starts[:, None] + np.arange(length + 1)[None, :]
    seg = np.cumsum(omega[idx], axis=1)
    seg += (phase[starts] - seg[:, 0])[:, None]
    ends = phase[knots[1:]]
    m = np.round((seg[:, -1] - ends) / (2 * np.pi))
    err = np.pi * (seg[:, -1] - ends - 2 * np.pi * m) / (2 * length)
    t = np.arange(0, length + 1)
    seg -= np.cumsum(np.sin(np.pi * t / length)[None, :] * err[:, None], axis=1)
    out = np.empty(knots[-1] - knots[0] + 1)
    body = seg[:, :-1].reshape(-1)
    out[: body.size] = body
    out[-1] = seg[-1, -1]
    return out


def _interpolate_tracks(am: FloatArray, fm: FloatArray, ph: FloatArray, step: int,
                        fs: float) -> tuple[FloatArray, FloatArray]:
    """Interpolate frame-rate parameters to the sample rate, in place.

    Runs of frames whose consecutive non-zero amplitudes are at most ``step``
    apart are interpolated (amplitude: linear, frequency: cubic spline,
    phase: :func:`phase_interpolation`). Returns the next adaptation's
    ``(fm_current, am_current)``, where the frequency is the derivative of the
    interpolated phase.
    """
    length, n_comp = am.shape
    fm_next = np.zeros((length, n_comp))
    for k in range(n_comp):
        nz = np.flatnonzero(am[:, k])
        gaps = np.diff(np.concatenate(([0], nz, [length - 1])))
        close = (gaps <= step).astype(int)
        change = np.diff(close)
        run_starts = np.flatnonzero(change == 1)
        run_ends = np.flatnonzero(change == -1)
        for start, stop in zip(run_starts, run_ends, strict=False):
            knots = nz[start:stop + 1]
            span = np.arange(nz[start], nz[stop] + 1)
            am[span, k] = interp_linear(knots, am[knots, k], span)
            if len(knots) >= _MIN_SPLINE_POINTS:
                fm[span, k] = interp_cubic(knots, fm[knots, k], span)
            else:
                # Reference behaviour: pad the spline with samples from the
                # start of the signal (where the frequency track is zero).
                padded = np.concatenate(
                    (np.arange(0, (_MIN_SPLINE_POINTS - len(knots)) * step, step), knots))
                fm[span, k] = interp_cubic(padded, fm[padded, k], span)
            ph[span, k] = phase_interpolation(2 * np.pi / fs * fm[:, k], ph[:, k], knots)
            fm_next[span, k] = np.concatenate(
                ([fm[span[0], k]], fs / (2 * np.pi) * np.diff(np.unwrap(ph[span, k]))))
    return fm_next, am


# ----------------------------------------------------------------------------
# f0 handling
# ----------------------------------------------------------------------------

def _f0_on_grid(track_t: FloatArray, track_f0: FloatArray, t: FloatArray) -> FloatArray:
    """Linear interpolation of the pitch track, with the reference's rounding."""
    prev = np.searchsorted(track_t, t, side="right") - 1
    out = np.empty(len(t))
    before = prev < 0
    out[before] = track_f0[0]
    ok = ~before
    p = prev[ok]
    exact = track_t[p] == t[ok]
    nxt = np.minimum(p + 1, len(track_t) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (t[ok] - track_t[p]) / (track_t[nxt] - track_t[p])
    val = track_f0[p] * (1 - g) + track_f0[nxt] * g
    val = np.where(exact | (nxt == p), track_f0[p], val)
    out[ok] = val
    return out


def gate_weak_f0(times: FloatArray, f0: FloatArray, strength: FloatArray,
                 threshold: float) -> FloatArray:
    """Replace f0 where ``strength < threshold`` by linear interpolation
    between the surrounding estimates (held constant beyond the first/last).
    Returns ``f0`` unchanged if no estimate reaches the threshold."""
    strong = np.isfinite(f0) & (strength >= threshold)
    if not np.any(strong):
        return f0.copy()
    out = f0.copy()
    out[~strong] = np.interp(times[~strong], times[strong], f0[strong])
    return out


def _resolve_f0_range(gender: str | tuple[float, float],
                      legacy: bool = False) -> tuple[float, float]:
    if isinstance(gender, tuple):
        return float(gender[0]), float(gender[1])
    ranges = LEGACY_F0_RANGES if legacy else F0_RANGES
    return ranges.get(gender, ranges["other"])


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------

def analyze(
    x: ArrayLike,
    fs: int,
    gender: str | tuple[float, float] = "other",
    config: EaQHMConfig | None = None,
    *,
    progress: Callable[[int, float], None] | None = None,
) -> EaQHMResult:
    """Decompose a speech signal into AM-FM components with eaQHM.

    Parameters
    ----------
    x : array_like
        Mono speech signal (float, nominally in [-1, 1]).
    fs : int
        Sampling rate (Hz).
    gender : {"male", "female", "child", "other"} or (f0_min, f0_max)
        Sets the pitch search range (see :data:`F0_RANGES`) and, for "male",
        the low-pass cut-off of the voicing detector (1 kHz instead of 1.5 kHz).
    config : EaQHMConfig, optional
        Analysis settings.
    progress : callable, optional
        Called as ``progress(adaptation, srer_db)`` after each adaptation.

    Returns
    -------
    EaQHMResult
    """
    cfg = config or EaQHMConfig()
    t_start = time.perf_counter()

    s = np.asarray(x, dtype=np.float64).ravel()
    length = len(s)
    if cfg.highpass_hz > 0:
        s = ellip_filter(s, fs, cfg.highpass_hz)

    f0_min, f0_max = _resolve_f0_range(gender, cfg.legacy_f0_ranges)
    pitch = swipep(s, fs, (f0_min, f0_max))
    track_f0 = pitch.f0
    if cfg.f0_strength_threshold is not None:
        track_f0 = gate_weak_f0(pitch.times, pitch.f0, pitch.strength,
                                cfg.f0_strength_threshold)
    grid_t = np.arange(0, length - 1, round(fs * 5 / 1000)) / fs
    f0_grid = _f0_on_grid(pitch.times, track_f0, grid_t)

    f_max = int(fs / 2 - 200)
    k_max = cfg.n_partials if cfg.n_partials > 0 else int(round(f_max / np.min(f0_grid)) + 10)
    margin = cfg.analysis_window * cfg.step

    frames = detect_voiced_frames(s, fs, 1000.0 if gender == "male" else 1500.0)
    frame_step = frames.step
    is_speech = frames.is_speech.copy()
    is_voiced = frames.is_voiced.copy()

    if not cfg.full_waveform:
        target = np.zeros(length)
        run: list[int] = []
        for c, sp, vo in zip(frames.centers, is_speech, is_voiced, strict=False):
            if sp and vo:
                run.append(int(c))
            elif run:
                span = np.arange(run[0] - frame_step, run[-1] + frame_step + 1)
                target[span] = s[span]
                run.clear()
    else:
        inner = (frames.centers > margin / 2) & (frames.centers < length - margin / 2)
        is_voiced = is_voiced | inner
        is_speech = is_speech | (inner & ~frames.is_speech & ~frames.is_voiced)
        target = s

    centers = np.arange(1, length, cfg.step)  # 1-based, as in the reference
    n_frames = len(centers)
    frame_pos = centers / frame_step
    frame_idx = frame_pos.astype(int)
    frac = frame_pos - frame_idx
    analysed = (centers > margin) & (centers < length - margin)
    active = analysed & is_voiced[np.clip(frame_idx - 1, 0, None)] & is_voiced[
        np.clip(frame_idx, 0, len(is_voiced) - 1)]

    half_len = np.zeros(n_frames, dtype=int)
    frame_f0 = np.zeros(n_frames)
    fm_current = np.zeros((length, k_max))
    am_current = np.zeros((length, k_max))
    std_target = np.std(target)
    srer_values: list[float] = []
    f0 = np.nan  # reference behaviour: carried over from frame to frame

    best: tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray] | None = None

    for adaptation in range(cfg.max_adaptations + 1):
        t_adapt = time.perf_counter()
        a0_rec = np.zeros(length)
        am_rec = np.zeros((length, k_max))
        fm_rec = np.zeros((length, k_max))
        ph_rec = np.zeros((length, k_max))

        for i in np.flatnonzero(active):
            center = int(centers[i])
            n0 = center - 1  # 0-based frame centre
            if adaptation == 0:
                fi = frame_idx[i]
                f0 = (1 - frac[i]) * f0_grid[fi - 1] + frac[i] * f0_grid[fi]
                frame_f0[i] = f0
                n_comp = int(min(k_max, int(f_max / f0)))
                half_len[i] = max(120, round((cfg.pitch_periods / 2) * (fs / f0)))
                window = np.blackman(2 * half_len[i] + 1)
                seg = s[n0 - half_len[i]: n0 + half_len[i] + 1]
                freqs = np.arange(-n_comp, n_comp + 1) * f0
                amps, _ = qhm_ls(seg, freqs, window, fs)
                mismatch = np.zeros(len(freqs))
            else:
                if cfg.fix_stale_f0:
                    f0 = frame_f0[i]
                rows = np.arange(n0 - half_len[i], n0 + half_len[i] + 1)
                window = np.hamming(2 * half_len[i] + 1)
                comps = np.flatnonzero(fm_current[n0])
                if comps.size == 0:
                    fm_current[n0, 0] = _FALLBACK_FREQ
                    am_current[n0, 0] = _FALLBACK_AMP
                    comps = np.array([0])
                fm = fm_current[np.ix_(rows, comps)]
                am = am_current[np.ix_(rows, comps)]
                _fill_tracks(fm, am)
                n_comp = int(comps[-1]) + 1
                zeros = np.zeros((len(rows), 1))
                if cfg.fix_negative_frequencies:
                    fm_full = np.concatenate((-fm[:, ::-1], zeros, fm), axis=1)
                    am_full = np.concatenate((am[:, ::-1], zeros, am), axis=1)
                else:
                    # Reference behaviour: negative-frequency tracks are
                    # flipped in time rather than in component order.
                    fm_full = np.concatenate((-fm[::-1], zeros, fm), axis=1)
                    am_full = np.concatenate((am[::-1], zeros, am), axis=1)
                slots = np.concatenate((-(comps[::-1] + 1), [0], comps + 1)) + n_comp
                seg = s[rows]
                amps_t, slopes_t = eaqhm_ls(seg, am_full, fm_full, window, fs)
                mism_t = frequency_mismatch(amps_t, slopes_t, fs)
                amps = np.zeros(2 * n_comp + 1, dtype=complex)
                mismatch = np.zeros(2 * n_comp + 1, dtype=complex)
                amps[slots] = amps_t
                mismatch[slots] = mism_t

            a0_rec[n0] = amps[n_comp].real
            pos = amps[n_comp + 1: 2 * n_comp + 1]
            mis = mismatch[n_comp + 1: 2 * n_comp + 1].real
            mag = np.abs(pos)
            with np.errstate(divide="ignore"):
                level = 20 * np.log10(mag)
            floor = 20 * np.log10(np.max(mag)) - _DYNAMIC_RANGE_DB
            keep = (level > floor) & (np.abs(mis) < f0 / (adaptation + 1))
            kk = np.flatnonzero(keep)
            am_rec[n0, kk] = mag[kk]
            ph_rec[n0, kk] = np.angle(pos[kk])
            if adaptation == 0:
                fm_rec[n0, kk] = (kk + 1) * f0
            elif f0 > f0_min:
                fm_rec[n0, kk] = fm_current[n0, kk] + mis[kk]
            else:
                fm_rec[n0, kk] = fm_current[n0, kk]

        a0_rec = interp_cubic(centers - 1, a0_rec[centers - 1], np.arange(length))
        fm_current, am_current = _interpolate_tracks(am_rec, fm_rec, ph_rec, cfg.step, fs)

        recon = synthesize(a0_rec, am_rec, ph_rec)
        value = float(20 * np.log10(std_target / np.std(target - recon)))
        srer_values.append(value)
        logger.info("adaptation %d: SRER %.4f dB (%.1f s)", adaptation, value,
                    time.perf_counter() - t_adapt)
        if progress is not None:
            progress(adaptation, value)
        if adaptation != 0 and value <= srer_values[adaptation - 1]:
            break
        best = (recon, a0_rec, am_rec, fm_rec, ph_rec)

    assert best is not None
    recon, a0_fin, am_fin, fm_fin, ph_fin = best
    return EaQHMResult(
        reconstruction=recon,
        srer=srer_values,
        a0=a0_fin,
        amplitudes=am_fin,
        frequencies=fm_fin,
        phases=ph_fin,
        frame_samples=centers - 1,
        frame_is_speech=analysed,
        frame_is_voiced=active,
        f0=frame_f0,
        fs=int(fs),
        elapsed=time.perf_counter() - t_start,
        config=cfg,
    )
