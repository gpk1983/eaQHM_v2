# Changelog

## 1.1.0

* New `eaqhm.modify`, `eaqhm.time_scale` and `eaqhm.pitch_scale` implement
  time- and pitch-scale modification after the PhD thesis, Section 5.5:
  warped instantaneous tracks, fundamental phase recursion, relative phase
  delays and frequency integration with phase correction.
* New `eaqhm.dap` gives a Discrete All-Pole envelope (El-Jaroudi & Makhoul,
  1991), with an early stop and a pole-bandwidth floor.
* New CLI options `--time-scale` and `--pitch-scale`.
* New `samples/modification/` and `scripts/make_modification_samples.py`.

## 1.0.0

* Modern rewrite of the 2021 implementation. The legacy mode matches the old
  code exactly, and the default settings correct four problems so that male
  speech adapts.
