# pymbelib

Pure-Python implementation of the **MBE (Multi-Band Excitation)** vocoder family, referencing [`mbelib-neo`](https://github.com/arancormonk/mbelib-neo).

Zero runtime dependencies, Python 3.10+, and full PEP 561 type annotations (`py.typed`).

## Supported Codecs

| Codec | Radio Standards | Decoder Class | Frame Size | Audio Output |
| :--- | :--- | :--- | :--- | :--- |
| **AMBE-3600x2400** | D-STAR | `Ambe2400Decoder` | 49 data bits / 72-bit (9-byte) frame | 160 samples (20 ms @ 8 kHz) |
| **AMBE-3600x2450** | DMR, P25 Phase 2, NXDN, YSF (AMBE+2) | `Ambe2450Decoder` | 49 data bits / `4x24` frame | 160 samples (20 ms @ 8 kHz) |
| **IMBE-7200x4400** | P25 Phase 1 | `Imbe7200x4400Decoder` | 88 data bits / `8x23` frame | 160 samples (20 ms @ 8 kHz) |
| **IMBE-7100x4400** | EDACS ProVoice | `Imbe7100x4400Decoder` | 88 data bits / `7x24` frame | 160 samples (20 ms @ 8 kHz) |

## Features

- **Hard- & Soft-Decision FEC**: `Golay(23,12)`, extended `Golay(24,12)` (with 4-bit error detection), standard `Hamming(15,11)`, and ProVoice `Hamming(15,11)`—both hard-decision and exact minimum-weight soft-decision (`SoftBit`, LLR helpers).
- **Tone Synthesis**: Phase-continuous single- and dual-tone (DTMF/call-progress) synthesis for both AMBE+2 (`5..122`, `128..163`) and D-STAR (`5..122`, `128..147`).
- **TIA-102 Adaptive Smoothing & Error Concealment**: IIR local-energy tracking, bit-error-rate muting thresholds, frame repeat concealment, and 48-bit LCG comfort noise on mute.
- **High-Fidelity Speech Synthesis**: Overflow-safe spectral amplitude enhancement with codec-specific high-band gains, Nyquist harmonic guards, voiced phase regeneration, and both 95%-headroom (`float_to_short`) and full-scale round-to-nearest (`float_to_short_nearest`) PCM conversion.
- **Canonical D-STAR Byte Packing**: Interleaving and LSB-first byte packing matching `mbelib-neo`'s `dstar_frame.c` (`pack_dstar_bytes` / `unpack_dstar_bytes`).

## Installation

```bash
pip install pymbelib
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quick Start

### Decoding a 9-byte D-STAR Frame

```python
from pymbelib import Ambe2400Decoder

decoder = Ambe2400Decoder(uvquality=3, seed=0)
dstar_frame = bytes.fromhex("9e8d3288261a3f61e8")  # 9-byte D-STAR frame
result = decoder.decode_dstar_bytes(dstar_frame)

print(len(result.samples))  # 160 int16 PCM samples @ 8 kHz
print(result.c0_errors, result.total_errors, result.status)
```

### Decoder options

All four stateful AMBE and IMBE decoders accept these options.

| Option | Default | Effect |
| --- | --- | --- |
| `uvquality` | `3` | Controls unvoiced synthesis quality (1–64). |
| `seed` | `None` | An integer seed makes noise generation reproducible. |
| `phase_correction` | `True` | Blends neighboring voiced harmonic phases when at least eight harmonics are present. |

Use `Ambe2400Decoder(phase_correction=False)` to synthesize directly from
accumulated phases. This keyword-only setting survives `reset()`.

### Decoding AMBE+2 (DMR / P25 Phase 2 / NXDN / YSF)

```python
from pymbelib import Ambe2450Decoder, pack_ambe3600x2450_frame

decoder = Ambe2450Decoder(uvquality=3)
ambe_d = [0] * 49  # 49-bit unframed payload
ambe_fr = pack_ambe3600x2450_frame(ambe_d)

frame_result = decoder.decode_frame(ambe_fr)
samples_int16 = frame_result.samples
```

### Soft-Decision Decoding from LLRs

```python
from pymbelib import (
    Imbe7200x4400Decoder,
    pack_imbe7200x4400_frame,
    soft_bits_from_hard,
)

decoder = Imbe7200x4400Decoder()
hard_frame = pack_imbe7200x4400_frame([0] * 88)
soft_frame = [soft_bits_from_hard(row, reliability=200) for row in hard_frame]

result = decoder.decode_soft_frame(soft_frame)
```

### AMBE channel decisions

Use `decode_ambe_soft_bits` to inspect a channel frame without advancing the
decoder's speech history. The stateful `decode_soft_frame` method performs
the same check automatically before synthesis.

```python
from pymbelib import (
    ProcessFlag,
    decode_ambe_soft_bits,
    pack_ambe3600x2450_frame,
    soft_bits_from_hard,
)

frame = pack_ambe3600x2450_frame([0] * 49)
soft = [soft_bits_from_hard(row) for row in frame]
bits, result = decode_ambe_soft_bits(soft, dstar=False)
rejected = bool(result.flags & ProcessFlag.SOFT_REJECTED)
```

For D-STAR, pass `dstar=True`. The D-STAR packer replaces spare bit 24 with
scrambled C1 parity. The decoder returns that bit as received. AMBE-2450
uses the same position for a speech parameter.

AMBE frame error counts include protected parity cells. Soft input uses
the sum of changed reliabilities per codeword, divided by 255 and rounded
to the nearest integer. A correction can therefore cost zero. Check
`SOFT_REJECTED` for the channel verdict and the decoded audio frame's
`status` for repeat or mute decisions. The standalone ECC functions retain
their own return conventions.

### Direct Tone Synthesis

```python
from pymbelib import MbeParms, synthesize_tone, synthesize_tone_dstar

state = MbeParms()
pcm_1khz = synthesize_tone(tone_id=32, ad=120, cur_mp=state)       # AMBE+2 1000 Hz
pcm_dtmf = synthesize_tone_dstar(tone_id=128, volume=220, cur_mp=state)
```

## Project Layout

```text
pymbelib/
├── src/pymbelib/
│   ├── __init__.py           # Top-level public API exports
│   ├── py.typed              # PEP 561 typing marker
│   ├── core/                 # Core vocoder model, synthesis, smoothing, tone & PCM
│   │   ├── __init__.py
│   │   ├── const.py          # Synthesis window & core vocoder constants
│   │   ├── parms.py          # MbeParms state & spectral amplitude enhancement
│   │   ├── adaptive.py       # TIA-102 adaptive spectral smoothing
│   │   ├── synth.py          # Speech, silence & comfort-noise synthesis
│   │   ├── tone.py           # AMBE+2 & D-STAR single/dual-tone synthesis
│   │   ├── pcm.py            # Float-to-int16 PCM conversion
│   │   └── common.py         # BaseMbeDecoder, FrameStatus, ProcessResult, helpers
│   ├── ecc/                  # Forward error correction (hard & soft decision)
│   │   ├── __init__.py
│   │   ├── const.py          # Golay & Hamming matrices and codebooks
│   │   ├── hard.py           # Golay(23,12)/(24,12) & Hamming(15,11) decoders/encoders
│   │   └── soft.py           # SoftBit, LLR helpers & minimum-weight soft decoders
│   ├── ambe/                 # AMBE-2400 (D-STAR) & AMBE-2450 (AMBE+2)
│   │   ├── __init__.py
│   │   ├── common.py         # Shared AMBE-3600 framing, PRNG & IDCT pipeline
│   │   ├── soft.py           # AMBE soft channel decisions and error counts
│   │   ├── dstar.py          # Canonical 9-byte D-STAR interleaving & pack/unpack
│   │   ├── ambe2400.py       # AMBE-3600x2400 (D-STAR) decoder
│   │   ├── ambe2400_const.py # AMBE-2400 lookup tables
│   │   ├── ambe2450.py       # AMBE-3600x2450 (AMBE+2) decoder
│   │   └── ambe2450_const.py # AMBE-2450 lookup tables
│   └── imbe/                 # IMBE-7200 (P25 Phase 1) & IMBE-7100 (ProVoice)
│       ├── __init__.py
│       ├── imbe7200.py       # IMBE-7200x4400 (P25 Phase 1) decoder
│       ├── imbe7100.py       # IMBE-7100x4400 (ProVoice) decoder
│       └── const.py          # IMBE lookup tables
├── tests/                    # Comprehensive pytest suite
├── pyproject.toml
├── CHANGELOG.md
└── LICENSE
```

## Development

```bash
python -m pytest -v
ruff check src tests
ruff format --check src tests
python -m mypy src tests
```

### Decoder benchmarks

After installing the checkout with `pip install -e ".[dev]"`, run:

```bash
python tests/benchmark_decode.py --json /tmp/pymbelib.json
python tests/benchmark_decode.py --codec ambe2450 --rounds 9 --cycles 25
```

Each codec uses four fixed synthetic voice frames with different harmonic
counts. The benchmark compares int16 decoding of payload bits (`data`),
hard-decision frames (`hard`) and soft-decision frames (`soft`) with phase
correction on and off. Each round starts with a fresh seeded decoder.
Input preparation and one warmup cycle are excluded from timing.

The default run reports the median of five rounds of 40 consecutive frames.
`us/frame` is the average time per frame within a round. A realtime factor
of 1x means 50 frames/s (20 ms of audio per frame). JSON includes each
round's timing, Python version and platform. Compare runs on the same idle
machine with the same interpreter and options. These synthetic inputs do
not measure worst-case latency or error recovery. CI runs one short cycle
to check that all cases execute without enforcing timing thresholds.

### Regression checks and profiling

Save a baseline before changing the decoder. Run the same command with a
different output path after the change, then compare median time per frame.

```bash
python tests/benchmark_decode.py --json /tmp/before.json
# Repeat after changing the implementation.
python tests/benchmark_decode.py --json /tmp/after.json
python tests/compare_benchmarks.py /tmp/before.json /tmp/after.json --fail-above 10
```

Positive values indicate slower decoding. The optional limit above exits
with status 1 if any case takes more than 10% longer. Mismatched Python
versions, platforms, round counts, frame counts or case sets are rejected.
Use identical benchmark inputs on the same host and repeat noisy results.

```bash
python tests/benchmark_ecc.py --words 200 --rounds 5
python -m cProfile -o /tmp/imbe.prof tests/benchmark_decode.py --codec imbe7200
python -c "import pstats; pstats.Stats('/tmp/imbe.prof').strip_dirs().sort_stats('tottime').print_stats(15)"
```

ECC results are median microseconds per codeword for clean and single-bit
error cases. The flipped data bit has reliability 32 and all others have
reliability 255. Use profiling to identify hotspots. Instrumentation adds
overhead, so collect baseline timings separately.

### D-STAR stream replay

The benchmark and regression tests generate the same 2,500 D-STAR frames
locally. The stream sweeps the 124 voice pitch indices in both directions,
with a null frame after each sweep. The remaining voice parameters vary
deterministically by frame index. Pass a local file of consecutive 9-byte
frames with an optional ASCII `AMBE` header to replay recorded speech.
See [optional recording checks](tests/data/README.md) for local capture tests.

```bash
python tests/benchmark_dstar.py
python tests/benchmark_dstar.py --drop-every 50
```

Replay includes the first frame and excludes input generation and disk I/O. It reports per-frame
median, p95, maximum, frames exceeding 20 ms and decoder status counts.
The second command replaces the last four frames of each 50-frame block
with high-error payloads to exercise repeat, mute and recovery. These
substitutions bypass channel decoding and affect throughput.

### Noisy-channel, regression, and memory benchmarks

```bash
# Short smoke run including noisy-channel scenarios
python tests/benchmark_decode.py --rounds 1 --cycles 1 --codec ambe2400
# Full paired run (schema v2 JSON)
python tests/benchmark_decode.py --rounds 9 --cycles 25 --json /tmp/candidate.json
# Check exact PCM and status digests, plus floating-point RMS against the checked-in baseline
python -m pytest -v tests/test_decode_regression.py
# Memory & allocation benchmark (short check vs full 10,000-frame run)
python tests/benchmark_memory.py --instances 1 4 --frames 200 --sample-every 50 --json /tmp/mem.json
python tests/benchmark_memory.py --instances 1 4 16 --frames 10000 --sample-every 1000 --json /tmp/mem_full.json
```

`tests/benchmark_memory.py` uses Python's stdlib `tracemalloc` and `gc`, so
reported figures cover traceable Python allocations only and snapshot diffs
represent net live bytes rather than cumulative per-frame allocations.

## License

Licensed under **GPL-3.0-or-later** (see [`LICENSE`](LICENSE))
