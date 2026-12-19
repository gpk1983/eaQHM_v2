"""WAV input/output helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.io import wavfile

_INT_SCALE = {np.dtype("int16"): 32768.0, np.dtype("int32"): 2147483648.0}


def read_wav(path: str | Path) -> tuple[NDArray[np.float64], int]:
    """Read a mono WAV file as float64 in [-1, 1).

    16-bit PCM is divided by 32768, as in the reference implementation;
    32-bit PCM by 2**31, 8-bit PCM is centred and divided by 128, and float
    files are returned unchanged.
    """
    fs, data = wavfile.read(path)
    if data.ndim != 1:
        raise ValueError(f"{path}: expected a mono file, got {data.shape[1]} channels")
    if data.dtype in _INT_SCALE:
        x = data / _INT_SCALE[data.dtype]
    elif data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    else:
        x = data.astype(np.float64)
    return x, int(fs)


def write_wav(path: str | Path, x: ArrayLike, fs: int) -> None:
    """Write a float signal as a 32-bit float WAV file (as the reference did)."""
    wavfile.write(path, fs, np.asarray(x, dtype=np.float32))
