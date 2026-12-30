"""AMBE-2450 / AMBE-3600x2450 (AMBE+2: DMR, P25 Phase 2, NXDN, YSF) pure-Python codec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from typing import Literal

from ..core import (
    BaseMbeDecoder,
    DecodedData,
    DecodedDataFloat,
    DecodedFrame,
    DecodedFrameFloat,
    FrameStatus,
    MbeParms,
    build_idct_cos_table,
    extract_bits,
    float_to_short,
    is_valid_ambe2450_tone_id,
    synthesize_tone_f,
)
from ..ecc import SoftBit
from .ambe2450_const import (
    AMBE_DG,
    AMBE_HOC_B5,
    AMBE_HOC_B6,
    AMBE_HOC_B7,
    AMBE_HOC_B8,
    AMBE_L_TABLE,
    AMBE_LMPRBL,
    AMBE_PRBA24,
    AMBE_PRBA58,
    AMBE_VUV,
    AMBE_W0_TABLE,
)
from .common import (
    AMBE_DATA_BITS,
    compute_ambe_spectral_residuals,
    demodulate_ambe3600_data,
    ecc_ambe3600_c0,
    ecc_ambe3600_data,
    pack_ambe3600_frame,
    process_ambe_data_f,
    process_ambe_frame,
    process_ambe_frame_f,
    process_ambe_soft_frame_f,
    update_ambe_log2_amplitudes,
)

# Declarative bit-index tables for AMBE-2450 49-bit `ambe_d` vectors (MSB-first).
# Fixed against mbelib-neo ambe3600x2450.c: bit 43 belongs to b3, bits 40..42 to b4.
_B0_BITS = (0, 1, 2, 3, 37, 38, 39)
_B1_BITS = (4, 5, 6, 7, 35)
_B2_BITS = (8, 9, 10, 11, 36)
_B3_BITS = (12, 13, 14, 15, 16, 17, 18, 19, 43)
_B4_BITS = (20, 21, 22, 23, 40, 41, 42)
_B5_BITS = (24, 25, 26, 27, 44)
_B6_BITS = (28, 29, 30, 45)
_B7_BITS = (31, 32, 33, 46)
_B8_BITS = (34, 47, 48)

# AMBE+2 tone payload fields (bits 0..5 are all 1).
_TONE_ID_BITS = (6, 7, 8, 9, 10, 11, 35, 36)
_TONE_AD_BITS = (16, 17, 18, 19, 37, 38, 39)

# Precomputed block IDCT cosine tables for AMBE-2450 Ci,k -> Tl (k > 6 is always 0.0).
_IDCT_BLOCK_COS: dict[int, tuple[tuple[float, ...], ...]] = {
    ji: build_idct_cos_table(ji, max_k=6) for ji in {v for row in AMBE_LMPRBL for v in row if v > 0}
}

# Re-export shared AMBE-3600 framing helpers under their historical names.
ecc_ambe3600x2450_c0 = ecc_ambe3600_c0
demodulate_ambe3600x2450_data = demodulate_ambe3600_data
modulate_ambe3600x2450_data = demodulate_ambe3600_data
ecc_ambe3600x2450_data = ecc_ambe3600_data
pack_ambe3600x2450_frame = pack_ambe3600_frame


@dataclass(frozen=True, slots=True)
class Ambe2450ToneInfo:
    """Decoded AMBE+2 (2450) tone frame metadata."""

    tone_id: int
    amplitude: int
    kind: Literal["single", "dual", "invalid"]
    frequency_hz: float | None = None


def decode_ambe2450_tone_info(ambe_d: Sequence[int]) -> Ambe2450ToneInfo:
    """Extract tone ID and 7-bit amplitude index from an AMBE+2 tone frame."""
    tone_id = extract_bits(ambe_d, _TONE_ID_BITS)
    ad = extract_bits(ambe_d, _TONE_AD_BITS)
    if 5 <= tone_id <= 122:
        return Ambe2450ToneInfo(
            tone_id=tone_id,
            amplitude=ad,
            kind="single",
            frequency_hz=tone_id * 31.25,
        )
    if 128 <= tone_id <= 163:
        return Ambe2450ToneInfo(tone_id=tone_id, amplitude=ad, kind="dual")
    return Ambe2450ToneInfo(tone_id=tone_id, amplitude=ad, kind="invalid")


def _is_ambe2450_tone_prefix(ambe_d: Sequence[int]) -> bool:
    return all((ambe_d[i] & 1) == 1 for i in range(6))


def _synthesize_ambe2450_tone_frame(ambe_d: Sequence[int], cur_mp: MbeParms) -> list[float]:
    info = decode_ambe2450_tone_info(ambe_d)
    return synthesize_tone_f(info.tone_id, info.amplitude, cur_mp)


def decode_ambe2450_parms(
    ambe_d: Sequence[int], cur_mp: MbeParms, prev_mp: MbeParms
) -> FrameStatus:
    """Decode a 49-bit AMBE-2450 (AMBE+2) data vector into MBE parameters.

    Reference: ``mbelib-neo/src/ambe/ambe3600x2450.c``:
    - Tone prefix ``ambe_d[0:6] == (1,1,1,1,1,1)`` checked before ``b0``, with
      redundancy check (``bits[45:49] == 0`` or ``bits[12:16] == bits[20:24]``).
    - Silence frames: ``b0 in (124, 125)`` with ``b1 >= 16`` (``b1 < 16`` -> ERROR);
      uses ``w0 = 2*pi/32``, ``L = 15``, all unvoiced, ``unvc *= 0.2046``.
    - Voice gain capped at ``13.0``.
    - V/UV rows ``18..31`` use wideband unvoiced grid ``L = 56, w0 = 2.81 / 56``.
    - Dual-slot V/UV voicing lookup (``own | above``).
    """
    if len(ambe_d) < AMBE_DATA_BITS:
        raise ValueError(f"Expected {AMBE_DATA_BITS} bits in ambe_d, got {len(ambe_d)}")

    cur_mp.repeat_count = prev_mp.repeat_count

    # Check tone prefix before b0 (matching mbelib-neo ambe3600x2450.c).
    if _is_ambe2450_tone_prefix(ambe_d):
        tail_zero = all((ambe_d[i] & 1) == 0 for i in range(45, 49))
        dup_match = all((ambe_d[12 + i] & 1) == (ambe_d[20 + i] & 1) for i in range(4))
        if not (tail_zero or dup_match):
            return FrameStatus.ERROR
        info = decode_ambe2450_tone_info(ambe_d)
        if is_valid_ambe2450_tone_id(info.tone_id):
            return FrameStatus.TONE
        return FrameStatus.ERROR

    b0 = extract_bits(ambe_d, _B0_BITS)
    b1 = extract_bits(ambe_d, _B1_BITS)

    if 120 <= b0 <= 123 or b0 >= 126:
        return FrameStatus.ERROR

    is_silence = b0 in (124, 125)
    if is_silence:
        if b1 < 16:
            return FrameStatus.ERROR
        w0 = (2.0 * math.pi) / 32.0
        L = 15
        cur_mp.w0 = w0
        cur_mp.L = L
        cur_mp.Vl[1 : L + 1] = [0] * L
        unvc = (0.2046 / math.sqrt(w0)) * 0.2046
    elif b1 >= 18:
        L = 56
        w0 = 2.81 / 56.0
        cur_mp.w0 = w0
        cur_mp.L = L
        cur_mp.Vl[1 : L + 1] = [0] * L
        unvc = 0.2046 / math.sqrt(w0)
    else:
        f0 = AMBE_W0_TABLE[b0]
        w0 = f0 * (2.0 * math.pi)
        L = AMBE_L_TABLE[b0]
        cur_mp.w0 = w0
        cur_mp.L = L

        vuv_row = AMBE_VUV[b1]
        cur_Vl = cur_mp.Vl
        scale_f0 = 16.0 * f0
        for l in range(1, L + 1):
            own = min(7, int(l * scale_f0))
            above = min(7, int(l * scale_f0 + 0.5))
            cur_Vl[l] = vuv_row[own] | vuv_row[above]
        unvc = 0.2046 / math.sqrt(w0)

    cur_mp.gamma = min(13.0, AMBE_DG[extract_bits(ambe_d, _B2_BITS)] + (0.5 * prev_mp.gamma))

    hocs = (
        AMBE_HOC_B5[extract_bits(ambe_d, _B5_BITS)],
        AMBE_HOC_B6[extract_bits(ambe_d, _B6_BITS)],
        AMBE_HOC_B7[extract_bits(ambe_d, _B7_BITS)],
        AMBE_HOC_B8[extract_bits(ambe_d, _B8_BITS)],
    )
    Tl, sum42 = compute_ambe_spectral_residuals(
        AMBE_PRBA24[extract_bits(ambe_d, _B3_BITS)],
        AMBE_PRBA58[extract_bits(ambe_d, _B4_BITS)],
        hocs,
        AMBE_LMPRBL[L],
        _IDCT_BLOCK_COS,
        L,
    )
    update_ambe_log2_amplitudes(cur_mp, prev_mp, Tl, sum42, unvc)
    return FrameStatus.SILENCE if is_silence else FrameStatus.VOICE


def process_ambe2450_data_f(
    ambe_d: Sequence[int],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    errs: int = 0,
    errs2: int = 0,
    uvquality: int = 3,
    rng: random.Random | None = None,
) -> DecodedDataFloat:
    """Decode 49-bit ``ambe_d`` and synthesize 160 float audio samples."""
    return process_ambe_data_f(
        ambe_d,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_ambe2450_parms,
        errs=errs,
        errs2=errs2,
        uvquality=uvquality,
        rng=rng,
        tone_synthesizer=_synthesize_ambe2450_tone_frame,
    )


def process_ambe2450_data(
    ambe_d: Sequence[int],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    errs: int = 0,
    errs2: int = 0,
    uvquality: int = 3,
    rng: random.Random | None = None,
) -> DecodedData:
    """Decode 49-bit ``ambe_d`` and synthesize 160 int16 PCM samples."""
    float_buf, status = process_ambe2450_data_f(
        ambe_d,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        errs=errs,
        errs2=errs2,
        uvquality=uvquality,
        rng=rng,
    )
    return DecodedData(float_to_short(float_buf), status)


def process_ambe3600x2450_frame_f(
    ambe_fr: list[list[int]],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    uvquality: int = 3,
    rng: random.Random | None = None,
) -> DecodedFrameFloat:
    """Full AMBE-3600x2450 frame processing (C0 ECC -> demod -> C1 ECC -> synthesis)."""
    return process_ambe_frame_f(
        ambe_fr,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_ambe2450_parms,
        uvquality=uvquality,
        rng=rng,
        tone_synthesizer=_synthesize_ambe2450_tone_frame,
    )


def process_ambe3600x2450_soft_frame_f(
    ambe_fr: list[list[SoftBit]],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    uvquality: int = 3,
    rng: random.Random | None = None,
) -> DecodedFrameFloat:
    """Full soft-decision AMBE-3600x2450 frame processing returning float samples."""
    return process_ambe_soft_frame_f(
        ambe_fr,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_ambe2450_parms,
        dstar=False,
        uvquality=uvquality,
        rng=rng,
        tone_synthesizer=_synthesize_ambe2450_tone_frame,
    )


def process_ambe3600x2450_frame(
    ambe_fr: list[list[int]],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    uvquality: int = 3,
    rng: random.Random | None = None,
) -> DecodedFrame:
    """Full AMBE-3600x2450 frame processing returning 160 int16 PCM samples."""
    return process_ambe_frame(
        ambe_fr,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_ambe2450_parms,
        uvquality=uvquality,
        rng=rng,
        tone_synthesizer=_synthesize_ambe2450_tone_frame,
    )


class Ambe2450Decoder(BaseMbeDecoder):
    """Stateful AMBE-2450 / AMBE-3600x2450 (AMBE+2) decoder."""

    _frame_processor_f = staticmethod(process_ambe3600x2450_frame_f)
    _soft_frame_processor_f = staticmethod(process_ambe3600x2450_soft_frame_f)
    _data_processor_f = staticmethod(process_ambe2450_data_f)

    # Backward-compatible aliases.
    decode_ambe_d = BaseMbeDecoder.decode_data
    decode_ambe_d_f = BaseMbeDecoder.decode_data_f
