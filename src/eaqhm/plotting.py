"""Optional plots (requires matplotlib: ``pip install eaqhm[plot]``)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .analysis import EaQHMResult


def plot_result(x: ArrayLike, result: EaQHMResult, title: str = "", show: bool = True):  # type: ignore[no-untyped-def]
    """Spectrograms and waveforms of the original and reconstructed signals."""
    import matplotlib.pyplot as plt

    x = np.asarray(x, dtype=np.float64)
    fs = result.fs
    t = np.arange(len(x)) / fs
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for col, (sig, name) in enumerate(((x, "original"), (result.reconstruction, "reconstructed"))):
        axes[0, col].specgram(sig, Fs=fs, NFFT=512, noverlap=384, vmin=-180, vmax=-40)
        axes[0, col].set(title=f"{title} {name}".strip(), ylabel="Frequency (Hz)")
        axes[1, col].plot(t, sig, lw=0.5)
        axes[1, col].set(ylabel="Amplitude")
    err = x - result.reconstruction
    axes[2, 0].plot(t, err, lw=0.5, color="C3")
    axes[2, 0].set(title="error", xlabel="Time (s)", ylabel="Amplitude")
    active = result.amplitudes > 0
    k = np.where(active, result.frequencies, np.nan)[:: max(1, fs // 1000)]
    axes[2, 1].plot(t[:: max(1, fs // 1000)], k, lw=0.4, color="k")
    axes[2, 1].set(title="component frequencies", xlabel="Time (s)", ylabel="Hz",
                   ylim=(0, fs / 2))
    fig.tight_layout()
    if show:
        plt.show()
    return fig
