# extended Adaptive Quasi-Harmonic Model (eaQHM)

Full-band AM-FM analysis and synthesis of speech with the **extended adaptive
Quasi-Harmonic Model (eaQHM)**, in modern Python (3.10+, NumPy 2, SciPy 1.10+).

eaQHM represents speech as a sum of quasi-harmonic components with
instantaneous amplitude, frequency and phase, and refines them iteratively by
adapting the model basis to the previous estimates [1, 2]. This package
decomposes a speech signal over its whole band, voiced and unvoiced, and
resynthesises it from the component tracks.

This is a rewrite of the 2021 Python implementation by Panagiotis Antivasis
([Antibas/eaQHM-analysis-and-synthesis-in-Python](https://github.com/Antibas/eaQHM-analysis-and-synthesis-in-Python)),
which no longer runs on current NumPy. 
## Installation

```bash
pip install .            # numpy and scipy only
pip install ".[plot]"    # adds matplotlib for plotting
pip install -e ".[dev]"  # tests, ruff, mypy
```

## Usage

### Command line

```bash
eaqhm speech.wav --gender female            # writes speech_reconstructed.wav
eaqhm speech.wav -g 90,250 -o out.wav --save-tracks tracks.npz --plot
eaqhm --help
```

### Python

```python
import eaqhm

x, fs = eaqhm.read_wav("speech.wav")           # mono; 16-bit PCM is divided by 32768
result = eaqhm.analyze(x, fs, gender="female")

result.srer            # SRER (dB) of every adaptation run
result.best_srer       # SRER of the returned reconstruction
result.reconstruction  # resynthesised signal
result.amplitudes      # (n_samples, K) instantaneous amplitudes
result.frequencies     # (n_samples, K) instantaneous frequencies (Hz)
result.phases          # (n_samples, K) instantaneous phases (rad)
result.a0              # DC track
result.frame_components(i)  # parameters at analysis frame i

eaqhm.write_wav("out.wav", result.reconstruction, fs)
```

The model is `x(n) ≈ a0(n) + 2 Σ_k A_k(n) cos φ_k(n)`; `eaqhm.synthesize`
rebuilds it from the tracks. `examples/basic_usage.py` is a runnable example.

Settings are passed with `EaQHMConfig`:

| Field | Default | Meaning |
|---|---|---|
| `step` | 15 | analysis hop (samples) |
| `max_adaptations` | 10 | adaptations after the initial QHM pass |
| `pitch_periods` | 3 | window length in local pitch periods (at least 241 samples) |
| `analysis_window` | 32 | hops left unanalysed at each end of the signal |
| `full_waveform` | True | analyse the whole signal, or only detected voiced regions |
| `highpass_hz` | 0 | elliptic high-pass pre-filter (0 = off) |
| `n_partials` | 0 | maximum number of components (0 = `(fs/2 - 200) / min f0 + 10`) |

`gender` selects the SWIPE' pitch range: `male` 70-180 Hz, `female`
160-300 Hz, `child` 300-600 Hz, anything else 70-500 Hz. A tuple
`(f0_min, f0_max)` sets it directly.

### Algorithm outline

1. SWIPE' pitch track [3] every 1 ms, resampled to a 5 ms grid.
2. Energy-based speech/voicing decisions on a 5 ms grid.
3. Adaptation 0 (QHM): per frame, a weighted least-squares fit of
   `Σ_k (a_k + n b_k) e^{j2π k f0 n / fs}` over all harmonics below
   `fs/2 - 200` Hz, with a Blackman window of 3 local pitch periods.
4. Frame parameters are interpolated to the sample rate (amplitude: linear,
   frequency: cubic spline, phase: frequency integration with a sinusoidal
   correction that meets the measured phases).
5. Adaptations 1, 2, ...: the same fit with a basis whose amplitude and phase
   follow the previous tracks (Hamming window); frequencies are updated with
   the QHM mismatch estimate.
6. Stop when SRER no longer increases; the best adaptation is returned.


## Samples

`samples/` holds 16 kHz examples from LibriTTS-R (CC BY 4.0, speakers 1089,
7729, 121, 5683): for each utterance, `*_original.wav`, `*_old.wav` (2021
code), `*_new.wav` (this package) and `*_residual.wav` (original minus new
reconstruction). `samples/summary.json` lists SRER values. The old and new
reconstructions are identical after 16-bit quantisation.

## References

1. G. P. Kafentzis, O. Rosec and Y. Stylianou, "Robust full-band adaptive
   sinusoidal analysis and synthesis of speech," *Proc. IEEE ICASSP*, 2014,
   pp. 6260-6264. doi:10.1109/ICASSP.2014.6854808
2. G. P. Kafentzis, Y. Pantazis, O. Rosec and Y. Stylianou, "An extension of
   the adaptive Quasi-Harmonic Model," *Proc. IEEE ICASSP*, 2012,
   pp. 4605-4608. doi:10.1109/ICASSP.2012.6288944
3. A. Camacho and J. G. Harris, "A sawtooth waveform inspired pitch estimator
   for speech and music," *J. Acoust. Soc. Am.*, 124(3), 2008, pp. 1638-1652.

## Credits and licence

Original Python implementation: Panagiotis Antivasis (2021). The SWIPE'
Python port it used derives from Disha Garg's
[SWIPE](https://github.com/dishagarg/SWIPE). Released under the MIT licence
(see `LICENSE`).
