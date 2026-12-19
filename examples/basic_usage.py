"""Analyse a WAV file, print SRER per adaptation and plot the component tracks.

    python examples/basic_usage.py samples/input/m1089.wav male
"""

import sys

import numpy as np

import eaqhm


def main() -> None:
    path = sys.argv[1]
    gender = sys.argv[2] if len(sys.argv) > 2 else "other"
    x, fs = eaqhm.read_wav(path)
    def report(adaptation: int, value: float) -> None:
        print(f"adaptation {adaptation}: {value:.3f} dB")

    result = eaqhm.analyze(x, fs, gender, progress=report)
    print(f"best SRER {result.best_srer:.3f} dB after adaptation {result.n_adaptations}")

    frame = int(np.argmax(result.frame_is_voiced)) + 200  # a frame inside the analysed region
    comps = result.frame_components(frame)
    print(f"frame at {result.frame_samples[frame] / fs:.3f} s: "
          f"{len(comps['amplitudes'])} components, first frequencies "
          f"{np.round(comps['frequencies'][:5], 1)} Hz")

    eaqhm.write_wav(path.replace(".wav", "_reconstructed.wav"), result.reconstruction, fs)

    try:
        from eaqhm.plotting import plot_result
    except ImportError:
        return
    plot_result(x, result, title=path)


if __name__ == "__main__":
    main()
