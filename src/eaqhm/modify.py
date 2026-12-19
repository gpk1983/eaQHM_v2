"""Time- and pitch-scale modification with eaQHM (thesis Ch. 5, Sec. 5.5).

G. P. Kafentzis, "Adaptive Sinusoidal Models for Speech with Applications in
Speech Modifications and Audio Analysis", PhD thesis, 2014, Sections 5.1-5.3
and 5.5, Algorithms 4 and 5.

Starting from an :class:`~eaqhm.analysis.EaQHMResult`, the parameters at the
analysis time instants ``t_a^i`` (the analysis frame centres) are modified and
the signal is resynthesised with the same frequency-integration scheme as the
plain resynthesis:

* Time scaling by ``beta`` (``D(t) = beta t``): synthesis instants
  ``t_s^i = D(t_a^i)``; ``A'_k(t') = A_k(D^-1(t'))`` and
  ``f'_k(t') = f_k(D^-1(t'))`` (Eqs. 5.33-5.34).
* Pitch scaling by ``rho``: ``f'_k = rho f_k`` (Eq. 5.39); amplitudes are
  sampled from a Discrete All-Pole envelope fitted at each analysis instant,
  ``A'_k(t_a^i) = DAP(t_a^i, rho f_k)`` (Eq. 5.40), and linearly interpolated.
* Phases (both): the phase of the fundamental at the synthesis instants
  follows ``phi_0(t_s^j) = phi_0(t_s^{j-1}) + c (phi_0(t_a^i) - phi_0(t_a^{i-1}))``
  with ``c = beta`` or ``rho`` (Eqs. 5.35, 5.41; ``beta * rho`` when both are
  applied), and every component keeps its relative phase delay,
  ``phi_k(t_s^j) = (tau_0^j_hat + (tau_k^i - tau_0^i)) 2 pi rho f_k^i``
  with ``tau = phi / (2 pi f)`` (Eqs. 5.8-5.13, 5.36, 5.42). The delay
  ``tau_k - tau_0`` is taken from the wrapped system phase
  ``phi_k - 2 pi f_k tau_0`` (see the comment in :func:`modify`).
* Between synthesis instants the phase is the integral of the modified
  frequency plus the smooth correction ``c(u)`` that meets the phase values at
  the instants (Eqs. 5.37, 5.43), i.e. :func:`eaqhm.analysis.phase_interpolation`.

Implementation choices not fixed by the thesis are listed in ``README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._numerics import interp_linear
from .analysis import EaQHMResult, phase_interpolation, synthesize
from .dap import dap, dap_order

FloatArray = NDArray[np.float64]

_TWO_PI = 2 * np.pi


def _wrap(x: FloatArray) -> FloatArray:
    return np.angle(np.exp(1j * x))


@dataclass
class FrameParameters:
    """Component parameters at the analysis instants.

    Attributes
    ----------
    samples : ndarray of int
        Analysis instants (0-based sample index), increasing.
    amp, freq, phase : ndarray, shape (n_frames, K)
        Amplitude, frequency (Hz) and wrapped phase of each component;
        ``amp == 0`` marks an inactive component.
    f0 : ndarray
        Fundamental frequency per instant: the first component's frequency
        where it is active, otherwise the analysis f0.
    phase0 : ndarray
        Unwrapped phase of the fundamental (see :func:`frame_parameters`).
    """

    samples: NDArray[np.int64]
    amp: FloatArray
    freq: FloatArray
    phase: FloatArray
    f0: FloatArray
    phase0: FloatArray


def frame_parameters(result: EaQHMResult) -> FrameParameters:
    """Collect ``{A_k, f_k, phi_k}`` at the analysed frame centres.

    The fundamental phase ``phi_0`` is unwrapped frame to frame: the phase
    predicted by integrating ``f0`` over one hop is corrected to the measured
    phase of the first component (nearest ``2 pi`` multiple); where the first
    component is inactive the prediction is used.
    """
    idx = np.flatnonzero(result.frame_is_voiced)
    n = result.frame_samples[idx]
    amp = result.amplitudes[n].copy()
    freq = result.frequencies[n].copy()
    phase = _wrap(result.phases[n])
    inactive = (amp <= 0) | (freq <= 0) | (freq >= result.fs / 2)
    amp[inactive] = 0.0

    f0 = np.where(amp[:, 0] > 0, freq[:, 0], result.f0[idx])
    phase0 = np.zeros(len(n))
    for i in range(len(n)):
        if i == 0:
            phase0[i] = phase[i, 0]
            continue
        hop = n[i] - n[i - 1]
        pred = phase0[i - 1] + np.pi * (f0[i - 1] + f0[i]) * hop / result.fs
        if amp[i, 0] > 0:
            phase0[i] = pred + _wrap(phase[i, 0] - pred)
        else:
            phase0[i] = pred
    return FrameParameters(samples=n, amp=amp, freq=freq, phase=phase, f0=f0, phase0=phase0)


def dap_amplitudes(params: FrameParameters, fs: float, rho: float,
                   order: int | None = None) -> FloatArray:
    """Eq. 5.40: amplitudes at ``rho f_k`` sampled from a DAP envelope per instant.

    Components whose shifted frequency reaches ``fs/2`` are switched off.
    """
    order = dap_order(fs) if order is None else order
    out = np.zeros_like(params.amp)
    for i in range(len(params.samples)):
        act = np.flatnonzero(params.amp[i] > 0)
        if act.size == 0:
            continue
        env = dap(params.freq[i, act], params.amp[i, act], fs, order)
        shifted = rho * params.freq[i, act]
        ok = shifted < fs / 2
        out[i, act[ok]] = env.amplitude(shifted[ok])
    return out


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Index ranges ``[start, stop]`` of consecutive True values."""
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1, strict=True))


def modify(result: EaQHMResult, time_scale: float = 1.0, pitch_scale: float = 1.0,
           dap_order_: int | None = None) -> FloatArray:
    """Time- and/or pitch-scale a signal analysed with :func:`eaqhm.analyze`.

    Parameters
    ----------
    result : EaQHMResult
        Analysis of the input signal.
    time_scale : float
        ``beta``; > 1 slows the articulation down (output ``beta`` times longer).
    pitch_scale : float
        ``rho``; > 1 raises the pitch.
    dap_order_ : int, optional
        DAP order for pitch scaling (default ``fs/1000 + 2``).

    Returns
    -------
    ndarray
        Modified signal, ``round(beta * len(input))`` samples long.
    """
    beta, rho = float(time_scale), float(pitch_scale)
    if beta <= 0 or rho <= 0:
        raise ValueError("time_scale and pitch_scale must be positive")
    fs = result.fs
    n_in = len(result.reconstruction)
    n_out = int(round(beta * n_in))
    params = frame_parameters(result)
    n_frames, n_comp = params.amp.shape

    # Synthesis instants t_s = D(t_a), on the output sample grid.
    syn = np.round(beta * params.samples).astype(int)
    if np.any(np.diff(syn) <= 0):
        raise ValueError("time_scale too small for the analysis hop")
    syn = np.clip(syn, 0, n_out - 1)

    # Amplitudes at the instants.
    amp = params.amp if rho == 1.0 else dap_amplitudes(params, fs, rho, dap_order_)

    # Fundamental phase at the synthesis instants (Eqs. 5.35 / 5.41).
    dphi = np.diff(params.phase0)
    phase0_syn = params.phase0[0] + np.concatenate(([0.0], np.cumsum(beta * rho * dphi)))

    # Relative phase delays (Eqs. 5.8-5.13, 5.36, 5.42). The delay of
    # component k relative to the pitch onset, tau_k - tau_0, is taken from
    # the wrapped system phase phi_k - 2 pi f_k tau_0, i.e. within half a
    # period of component k. Wrapping phi_k and phi_0 separately instead makes
    # tau_k - tau_0 jump by a period whenever either phase wraps; scaled by a
    # non-integer rho those jumps are no longer multiples of 2 pi and pull the
    # output pitch off (measured: 22 % of male frames within 50 cents of the
    # target at rho = 1.5, against 93 % with the wrapped system phase).
    with np.errstate(divide="ignore", invalid="ignore"):
        tau_0 = _wrap(params.phase0) / (_TWO_PI * params.f0)
        tau_0_syn = _wrap(phase0_syn) / (_TWO_PI * rho * params.f0)
        delay = _wrap(params.phase - _TWO_PI * params.freq * tau_0[:, None]) / (
            _TWO_PI * params.freq)
        phase_syn = (tau_0_syn[:, None] + delay) * _TWO_PI * rho * params.freq
    phase_syn = np.where(amp > 0, phase_syn, 0.0)

    # Sample-rate tracks of the warped input frequencies, f_k(D^-1(t')).
    src = np.arange(n_out) / beta
    out_a = np.zeros((n_out, n_comp))
    out_p = np.zeros((n_out, n_comp))
    for k in range(n_comp):
        active = amp[:, k] > 0
        if not np.any(active):
            continue
        omega = np.zeros(n_out)
        phase_track = np.zeros(n_out)
        for start, stop in _runs(active):
            knots = syn[start:stop + 1]
            if len(knots) == 1:
                out_a[knots[0], k] = amp[start, k]
                out_p[knots[0], k] = phase_syn[start, k]
                continue
            span = np.arange(knots[0], knots[-1] + 1)
            out_a[span, k] = interp_linear(knots, amp[start:stop + 1, k], span)
            f_in = interp_linear(np.arange(n_in), result.frequencies[:, k], src[span])
            omega[span] = _TWO_PI / fs * rho * f_in
            phase_track[knots] = phase_syn[start:stop + 1, k]
            out_p[span, k] = phase_interpolation(omega, phase_track, knots)

    a0 = interp_linear(np.arange(n_in), result.a0, np.clip(src, 0, n_in - 1))
    return synthesize(a0, out_a, out_p)


def time_scale(result: EaQHMResult, beta: float) -> FloatArray:
    """Time-scale modification (thesis Sec. 5.5.1, Algorithm 4)."""
    return modify(result, time_scale=beta)


def pitch_scale(result: EaQHMResult, rho: float, order: int | None = None) -> FloatArray:
    """Pitch-scale modification (thesis Sec. 5.5.2, Algorithm 5)."""
    return modify(result, pitch_scale=rho, dap_order_=order)
