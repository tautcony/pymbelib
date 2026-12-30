# Changelog

All notable changes to `pymbelib` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Updated the decoder reference to [mbelib-neo v2.6.16](https://github.com/arancormonk/mbelib-neo/releases/tag/v2.6.16).

### Changed

- AMBE frame decoders count protected parity errors and weight soft corrections
  by reliability. `decode_ambe_soft_bits` exposes the channel verdict. Rejected
  frames skip parameter decoding to preserve the last good prediction.
- `ProcessFlag` numeric values now match the upstream flags. Applications
  persisting old integer masks should migrate them using the old flag names.
- D-STAR packing now generates scrambled C1 parity in spare bit 24.
  `pack_dstar_bytes` rejects malformed or nonbinary 4x24 frames.
- The AMBE burst recovery benchmark now flips confident bits so the new
  weighted counters record a burst. Its input digest changes.

### Fixed

- Bound the spectral predictor's upper tap and correct the IMBE G5 step at
  23 harmonics. Use separate single-precision roundings for error-rate
  decisions and the adaptive IMBE channel repeat threshold.
- Apply the D-STAR accumulated error level to hard input only.

### Performance

- Mix unvoiced oscillators in bounded batches while preserving sample
  accumulation order. Reuse Golay codebooks and skip weighted searches
  when only one set of bit changes can improve on the hard decision.

## [0.2.1] - 2026-12-19

### Added

- All stateful AMBE and IMBE decoders now accept `phase_correction=False` to
  disable neighboring-harmonic phase correction. Correction remains enabled
  by default, and each decoder retains its setting across resets.
- Added benchmarks for noisy channels, ECC, D-STAR replay and memory use,
  plus scheduled performance comparisons and full-stream regression tests.

### Fixed

- Fix soft-decision ECC searches that discarded equal-cost candidates too
  early. Ties now favor the hard decision, then fewer changed bits within
  the data mask, then the lowest codebook index. Standard Hamming (15,11)
  now uses its data-bit positions to determine that index. This can change
  decoded bits and reported error counts for ambiguous inputs.

### Performance

- Skip soft-decision cost tables for matching codewords and build weighted
  byte costs incrementally for damaged inputs. Skip the codebook scan
  when a minimum-distance bound guarantees the hard decision wins.
- Precompute active synthesis window taps and phase weights, and streamline
  int16 PCM conversion. Reuse sine and cosine values across neighboring
  voiced harmonics during phase correction.

## [0.2.0] - 2026-12-18

Updated with reference to [`mbelib-neo`](https://github.com/arancormonk/mbelib-neo) **v2.6.15**.

### Fixed
- **ECC (`ecc/hard.py`, `ecc/const.py`)**: Replaced broken `HAMMING_MATRIX` with exact generator-derived 16-entry syndrome lookup tables for both standard `Hamming(15,11)` (`IMBE-7200` / `AMBE`) and `IMBE-7100` (`ProVoice`).
- **AMBE-2450 (`ambe/ambe2450.py`, `ambe/ambe2450_const.py`)**: Fixed bit-index swap between `b3` and `b4` (`bit 43` -> `b3`, `bits 40..42` -> `b4`), fixed `AMBE_LMPRBL[20]` (`(4, 5, 5, 6)`), `AMBE_L_TABLE[17]` (`12`), and updated `AMBE_W0_TABLE` to the exact DVSI pitch law `2^(-4.322605 - 0.0220427 * b0)`.
- **AMBE-2400 (`ambe/ambe2400.py`, `ambe/ambe2400_const.py`, `ambe/dstar.py`)**: Fixed `AMBE_PLUS_LMPRBL[20]` (`(4, 5, 5, 6)`), updated all 64 `AMBE_PLUS_DG` gain values, switched `gamma` to absolute `2 * DG[b2] - 0.09`, fixed `b0` classification (`124` null/silence, `125`/`127` error, `126` tone), and adopted canonical `dstar_dW`/`dstar_dX` LSB-first 9-byte D-STAR frame packing.
- **AMBE Common (`ambe/common.py`)**: Replaced `math.exp(0.693 * log2_ml)` with exact `2.0 ** log2_ml` and dual-slot V/UV harmonic voicing (`own | above`).
- **IMBE (`imbe/imbe7200.py`, `imbe/imbe7100.py`)**: Aligned `prev_mp.log2Ml[0]`/`Ml[0]` copying, P25 quantized pitch grid for `7200x4400` (while preserving nominal pitch for ProVoice `7100x4400`), and C4 Hamming error tracking.
- **PCM Conversion (`core/pcm.py`)**: Updated `float_to_short` to mbelib-neo's 95% headroom clamp (`±32767 * 0.95 = ±31128.65`) with NaN-safe handling.

### Added
- **Soft-Decision ECC (`ecc/soft.py`, `ecc/const.py`)**: `SoftBit`, `soft_bit_from_hard`, `soft_bit_from_llr`, `soft_bits_from_hard`, `soft_bits_from_llr`, `golay2412`, `golay2312_soft`, `golay2412_soft`, `hamming1511_soft`, `imbe7100x4400_hamming1511_soft`, plus soft-frame decode methods on all four decoders.
- **Tone Synthesis (`core/tone.py`)**: Full phase-continuous AMBE+2 (`5..122`, `128..163`) and D-STAR (`5..122`, `128..147`) single- and dual-tone synthesis (`synthesize_tone`, `synthesize_tone_f`, `synthesize_tone_dstar`, `synthesize_tone_dstar_f`).
- **Adaptive Smoothing & Comfort Noise (`core/adaptive.py`, `core/synth.py`, `core/parms.py`, `core/pcm.py`)**: Ported `apply_adaptive_smoothing`, `reset_adaptive_smoothing`, `update_error_stats`, `synthesize_comfort_noise`, `synthesize_comfort_noise_f`, `spectral_amp_enhance_with_rm0`, `float_to_short_nearest`, and Nyquist-guarded voiced phase regeneration.
- **Structured Diagnostics (`core/common.py`)**: `ProcessFlag`, `ProcessResult`, `format_process_result`, and `FrameStatus.SILENCE`.
- **Modular Package Structure & Release Hygiene**: Organized into `src/pymbelib/{core,ecc,ambe,imbe}/` mirroring `mbelib-neo`, with `tests/`, `py.typed`, `GPL-3.0-or-later` `LICENSE`, `CHANGELOG.md`, `.gitignore`, and GitHub Actions CI workflow.

## [0.1.0] - 2025-01-01

- Initial pure-Python port of AMBE-2400, AMBE-2450, IMBE-7200, and IMBE-7100 vocoders.
