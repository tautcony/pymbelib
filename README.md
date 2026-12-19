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

## License

Licensed under **GPL-3.0-or-later** (see [`LICENSE`](LICENSE))
