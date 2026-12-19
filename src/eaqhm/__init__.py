"""eaQHM: full-band AM-FM analysis, synthesis and time/pitch-scale
modification of speech with the extended adaptive Quasi-Harmonic Model."""

from .analysis import (
    F0_RANGES,
    LEGACY_F0_RANGES,
    EaQHMConfig,
    EaQHMResult,
    analyze,
    eaqhm_ls,
    frequency_mismatch,
    gate_weak_f0,
    phase_interpolation,
    qhm_ls,
    srer,
    synthesize,
)
from .dap import AllPoleEnvelope, dap, dap_order
from .io import read_wav, write_wav
from .modify import FrameParameters, frame_parameters, modify, pitch_scale, time_scale
from .swipe import PitchTrack, swipep
from .vad import FrameGrid, detect_voiced_frames

__version__ = "1.1.0"

__all__ = [
    "AllPoleEnvelope",
    "F0_RANGES",
    "FrameParameters",
    "LEGACY_F0_RANGES",
    "EaQHMConfig",
    "EaQHMResult",
    "FrameGrid",
    "PitchTrack",
    "analyze",
    "analyze_file",
    "dap",
    "dap_order",
    "detect_voiced_frames",
    "eaqhm_ls",
    "frame_parameters",
    "frequency_mismatch",
    "gate_weak_f0",
    "modify",
    "phase_interpolation",
    "pitch_scale",
    "qhm_ls",
    "read_wav",
    "srer",
    "swipep",
    "synthesize",
    "time_scale",
    "write_wav",
]


def analyze_file(path, gender="other", config=None, **kwargs):  # type: ignore[no-untyped-def]
    """Read a mono WAV file and run :func:`analyze` on it."""
    x, fs = read_wav(path)
    return analyze(x, fs, gender, config, **kwargs)
