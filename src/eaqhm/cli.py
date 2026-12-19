"""Command-line interface: ``eaqhm input.wav [-g female] [-o output.wav]
[--time-scale B] [--pitch-scale R]``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .analysis import F0_RANGES, EaQHMConfig, analyze
from .io import read_wav, write_wav
from .modify import modify


def _parse_gender(value: str) -> str | tuple[float, float]:
    if "," in value:
        lo, hi = (float(v) for v in value.split(","))
        return (lo, hi)
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eaqhm",
        description="Full-band eaQHM analysis/synthesis (and optional time/pitch-scale "
                    "modification) of a mono WAV file.",
    )
    p.add_argument("input", type=Path, help="mono WAV file")
    p.add_argument("-o", "--output", type=Path,
                   help="reconstructed WAV (default: <input>_reconstructed.wav)")
    p.add_argument("-g", "--gender", type=_parse_gender, default="other",
                   help=f"one of {', '.join(F0_RANGES)} or an f0 range 'min,max' in Hz "
                        "(default: other)")
    p.add_argument("--step", type=int, default=15, help="hop in samples (default: 15)")
    p.add_argument("--max-adaptations", type=int, default=10)
    p.add_argument("--pitch-periods", type=float, default=3)
    p.add_argument("--analysis-window", type=int, default=32,
                   help="unanalysed margin at each end, in hops (default: 32)")
    p.add_argument("--voiced-only", action="store_true",
                   help="analyse only detected voiced regions")
    p.add_argument("--highpass", type=float, default=0.0,
                   help="high-pass pre-filter cut-off in Hz (default: off)")
    p.add_argument("--partials", type=int, default=0,
                   help="maximum number of components (default: from f0)")
    p.add_argument("--f0-strength-threshold", type=float, default=0.3,
                   help="interpolate f0 over SWIPE' frames weaker than this (default: 0.3)")
    p.add_argument("--legacy", action="store_true",
                   help="reproduce the 2021 implementation exactly (no f0 gating, "
                        "no basis / f0 fixes, male range 70-180 Hz)")
    p.add_argument("--time-scale", type=float, default=1.0, metavar="BETA",
                   help="time-scale factor: output duration = BETA x input (default: 1)")
    p.add_argument("--pitch-scale", type=float, default=1.0, metavar="RHO",
                   help="pitch-scale factor: output f0 = RHO x input (default: 1)")
    p.add_argument("--save-tracks", type=Path,
                   help="save a0/amplitude/frequency/phase tracks to this .npz file")
    p.add_argument("--plot", action="store_true", help="show spectrograms (needs matplotlib)")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(message)s")
    log = logging.getLogger("eaqhm")

    x, fs = read_wav(args.input)
    make = EaQHMConfig.legacy if args.legacy else EaQHMConfig
    config = make(
        step=args.step,
        max_adaptations=args.max_adaptations,
        pitch_periods=args.pitch_periods,
        analysis_window=args.analysis_window,
        full_waveform=not args.voiced_only,
        highpass_hz=args.highpass,
        n_partials=args.partials,
        **({} if args.legacy else {"f0_strength_threshold": args.f0_strength_threshold}),
    )
    result = analyze(x, fs, args.gender, config)

    log.info("Signal adapted to %.6f dB SRER (adaptation %d), %.1f s",
             result.best_srer, result.n_adaptations, result.elapsed)
    modified = args.time_scale != 1.0 or args.pitch_scale != 1.0
    if modified:
        y = modify(result, time_scale=args.time_scale, pitch_scale=args.pitch_scale)
        default_name = f"{args.input.stem}_ts{args.time_scale:g}_ps{args.pitch_scale:g}.wav"
    else:
        y = result.reconstruction
        default_name = f"{args.input.stem}_reconstructed.wav"
    output = args.output or args.input.with_name(default_name)
    write_wav(output, y, fs)
    log.info("Wrote %s", output)
    if args.save_tracks:
        import numpy as np

        np.savez_compressed(args.save_tracks, a0=result.a0, amplitudes=result.amplitudes,
                            frequencies=result.frequencies, phases=result.phases,
                            fs=fs, srer=np.asarray(result.srer))
        log.info("Wrote %s", args.save_tracks)
    if args.quiet:
        print(json.dumps({"srer": result.srer, "output": str(output)}))
    if args.plot:
        from .plotting import plot_result

        plot_result(x, result, title=args.input.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
