# Extended Adaptive Quasi-Harmonic Model

Full-band AM-FM analysis, synthesis and time- and pitch-scale modification of speech with the **extended adaptive Quasi-Harmonic Model
(eaQHM)**, in modern Python (3.10+, NumPy 2, SciPy 1.10+).

eaQHM represents speech as a sum of quasi-harmonic components with instantaneous amplitude, frequency and phase, and refines them iteratively by
adapting the model basis to the previous estimates [1, 2]. This package decomposes a speech signal over its whole band, voiced and unvoiced, and
resynthesises it from the component tracks.

This is a rewrite of the 2021 Python implementation by Panagiotis Antivasis ([Antibas/eaQHM-analysis-and-synthesis-in-Python](https://github.com/Antibas/eaQHM-analysis-and-synthesis-in-Python)),
which no longer runs on current NumPy.

* **`EaQHMConfig.legacy()` (CLI `--legacy`) gives the same output as the 2021 code**: the same number of adaptations, the same SRER at every adaptation
  (within 6e-6 dB, typically 1e-12 dB) and the same reconstructed waveform (within 3e-7, typically 1e-12). See [Equivalence with the 2021 code](#equivalence-with-the-2021-code).
* **The default settings correct four problems of the 2021 code.** With them, the adaptation works on male speech, where the 2021 code stopped at the
  initial QHM pass on every male test utterance. See [Corrections](#corrections-default-settings).
* **Time and pitch scaling follow the PhD thesis, Section 5.5** [4]. We modify the instantaneous parameters, use a Discrete All-Pole (DAP) envelope
  for the pitch-scaled amplitudes, and keep relative phase delays. See [Time- and pitch-scale modification](#time--and-pitch-scale-modification).

## Installation

```bash
pip install .            # numpy and scipy only
pip install ".[plot]"    # adds matplotlib for plotting
pip install -e ".[dev]"  # tests, ruff, mypy
```

## Usage

### Command line

```bash
eaqhm speech.wav --gender male              # writes speech_reconstructed.wav
eaqhm speech.wav -g 90,250 -o out.wav --save-tracks tracks.npz --plot
eaqhm speech.wav -g female --legacy         # exact 2021 behaviour
eaqhm speech.wav -g male --time-scale 1.5   # 1.5x longer: speech_ts1.5_ps1.wav
eaqhm speech.wav -g female --pitch-scale 0.8 --time-scale 1.2
eaqhm --help
```

### Python

```python
import eaqhm

x, fs = eaqhm.read_wav("speech.wav")           # mono; 16-bit PCM is divided by 32768
result = eaqhm.analyze(x, fs, gender="male")

result.srer            # SRER (dB) of every adaptation run
result.best_srer       # SRER of the returned reconstruction
result.reconstruction  # resynthesised signal
result.amplitudes      # (n_samples, K) instantaneous amplitudes
result.frequencies     # (n_samples, K) instantaneous frequencies (Hz)
result.phases          # (n_samples, K) instantaneous phases (rad)
result.a0              # DC track
result.frame_components(i)  # parameters at analysis frame i

eaqhm.write_wav("out.wav", result.reconstruction, fs)

legacy = eaqhm.analyze(x, fs, "male", eaqhm.EaQHMConfig.legacy())  # 2021 behaviour
```

The model is `x(n) ≈ a0(n) + 2 Σ_k A_k(n) cos φ_k(n)`; `eaqhm.synthesize`
rebuilds it from the tracks. `examples/basic_usage.py` is a runnable example.

Settings are passed with `EaQHMConfig`:

| Field | Default | `legacy()` | Meaning |
|---|---|---|---|
| `step` | 15 | 15 | analysis hop (samples) |
| `max_adaptations` | 10 | 10 | adaptations after the initial QHM pass |
| `pitch_periods` | 3 | 3 | window length in local pitch periods (at least 241 samples) |
| `analysis_window` | 32 | 32 | hops left unanalysed at each end of the signal |
| `full_waveform` | True | True | analyse the whole signal, or only detected voiced regions |
| `highpass_hz` | 0 | 0 | elliptic high-pass pre-filter (0 = off) |
| `n_partials` | 0 | 0 | maximum number of components (0 = `(fs/2 - 200) / min f0 + 10`) |
| `f0_strength_threshold` | 0.3 | None | interpolate f0 over weaker SWIPE' frames |
| `fix_negative_frequencies` | True | False | correct the negative-frequency basis |
| `fix_stale_f0` | True | False | use each frame's own f0 in the adaptations |
| `legacy_f0_ranges` | False | True | male pitch range 70-180 Hz instead of 70-250 Hz |

`gender` selects the SWIPE' pitch range: `male` 70-250 Hz (70-180 Hz in legacy mode), `female` 160-300 Hz, `child` 300-600 Hz, anything else
70-500 Hz. A tuple `(f0_min, f0_max)` sets it directly.

Time and pitch scaling work on an analysis result:

```python
slow = eaqhm.time_scale(result, 1.5)        # duration x 1.5, pitch unchanged
low = eaqhm.pitch_scale(result, 0.8)        # f0 x 0.8, duration unchanged
both = eaqhm.modify(result, time_scale=1.2, pitch_scale=1.25)

env = eaqhm.dap(freqs_hz, amplitudes, fs)   # DAP envelope of one frame
env.amplitude([500, 1000])                  # sample it anywhere
```

### Algorithm outline

1. SWIPE' pitch track [3] every 1 ms; estimates with pitch strength below 0.3  are replaced by interpolation; the track is resampled to a 5 ms grid.
2. Energy-based speech/voicing decisions on a 5 ms grid.
3. Adaptation 0 (QHM): per frame, a weighted least-squares fit of `Σ_k (a_k + n b_k) e^{j2π k f0 n / fs}` over all harmonics below
   `fs/2 - 200` Hz, with a Blackman window of 3 local pitch periods.
4. Frame parameters are interpolated to the sample rate (amplitude: linear, frequency: cubic spline, phase: frequency integration with a sinusoidal
   correction that meets the measured phases).
5. Adaptations 1, 2, ...: the same fit with a basis whose amplitude and phase follow the previous tracks (Hamming window); frequencies are updated with
   the QHM mismatch estimate.
6. Stop when SRER no longer increases; the best adaptation is returned.

## Time- and pitch-scale modification

`eaqhm.modify` implements the eaQHM modification scheme of the thesis [4], Section 5.5 (Algorithms 4 and 5), on the instantaneous parameters estimated by
`analyze` at the analysis instants `t_a^i` (the frame centres). There is no voiced/unvoiced decision: every component, in every part of the signal, is
modified in the same way.

| Step | Thesis | Implementation |
|---|---|---|
| Synthesis instants | `t_s = D(t_a) = beta t_a` | rounded to the output sample grid |
| Warped tracks (TS) | `A'(t') = A(t'/beta)`, `f'(t') = f(t'/beta)` (5.33-5.34) | amplitudes linear between instants; frequency from the sample-rate track at `t'/beta` |
| New frequencies (PS) | `f_k <- rho f_k` (5.39) | same, on the warped track |
| New amplitudes (PS) | `A'_k(t_a^i) = DAP(t_a^i, rho f_k)` (5.40), linear across instants | DAP of order `fs/1000 + 2` (5.16) fitted per frame to the eaQHM amplitudes |
| Fundamental phase | `phi_0(t_s^j) = phi_0(t_s^{j-1}) + c (phi_0(t_a^i) - phi_0(t_a^{i-1}))`, `c = beta` (5.35) or `rho` (5.41) | `c = beta rho` when both are applied |
| Component phases | `phi_k(t_s^j) = (tau_0_hat^j + tau_k^i - tau_0^i) 2 pi rho f_k` (5.36, 5.42) | see the delay note below |
| Between instants | `phi'_k(t) = phi_k(t_s^j) + int (2 pi rho f_k(u) + c(u)) du` (5.37, 5.43) | the cubic phase interpolation of the resynthesis, driven by the modified frequency |

With `time_scale = pitch_scale = 1` the output equals the plain resynthesis (111 dB SRER between the two on speaker 121).

Limitations: SRER is measured on the whole file and adaptation still stops at the first decrease, so a single transient can end it early (several
male files stop after one adaptation). These results are on read, studio-quality speech.

## References

1. G. P. Kafentzis, O. Rosec and Y. Stylianou, "Robust full-band adaptive
   sinusoidal analysis and synthesis of speech," *Proc. IEEE ICASSP*, 2014,
   pp. 6260-6264. doi:10.1109/ICASSP.2014.6854808
2. G. P. Kafentzis, Y. Pantazis, O. Rosec and Y. Stylianou, "An extension of
   the adaptive Quasi-Harmonic Model," *Proc. IEEE ICASSP*, 2012,
   pp. 4605-4608. doi:10.1109/ICASSP.2012.6288944
3. A. Camacho and J. G. Harris, "A sawtooth waveform inspired pitch estimator
   for speech and music," *J. Acoust. Soc. Am.*, 124(3), 2008, pp. 1638-1652.
4. G. P. Kafentzis, "Adaptive Sinusoidal Models for Speech with Applications
   in Speech Modifications and Audio Analysis," Ph.D. thesis, University of
   Crete and University of Rennes 1, 2014. Chapter 5.
5. A. El-Jaroudi and J. Makhoul, "Discrete all-pole modeling," *IEEE Trans.
   Signal Processing*, 39(2), 1991, pp. 411-423.

## Credits and licence

Original Python implementation: Panagiotis Antivasis (2021). The SWIPE' Python port it used derives from Disha Garg's
[SWIPE](https://github.com/dishagarg/SWIPE). Released under the MIT licence (see `LICENSE`).
