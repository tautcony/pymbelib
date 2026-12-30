"""Shared AMBE-3600x2400 / AMBE-3600x2450 channel framing, IDCT, and frame loop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import random

from ..core import (
    HIGH_BAND_GAIN_AMBE,
    MAX_FRAME_REPEATS,
    DecodedDataFloat,
    DecodedFrame,
    DecodedFrameFloat,
    FrameStatus,
    MbeParms,
    ProcessFlag,
    apply_adaptive_smoothing,
    build_idct_cos_table,
    extract_int_msb,
    float_to_short,
    init_mbe_parms,
    interpolate_prev_log2_ml,
    move_mbe_parms,
    synthesize_comfort_noise_f,
    synthesize_silence_f,
    synthesize_speech_f,
    update_error_stats,
    use_last_mbe_parms,
    xor_prng_rows,
)
from ..core.parms import _float32
from ..ecc import SoftBit, check_golay_block, golay2312_encode, golay2412_encode
from ..ecc.const import GOLAY2312_CODEBOOK, GOLAY2412_CODEBOOK
from ..ecc.hard import _pack_lsb_bits, _unpack_lsb_bits
from .soft import decode_ambe_soft_bits

AMBE_DATA_BITS = 49
_AMBE_C1_ROWS = ((1, 23),)
_DSTAR_MUTE_DECAY = _float32(0.99)
_DSTAR_MUTE_LEVEL = 510.0

# 8-point IDCT for Gm[2..8] (Gm[1] is always 0.0; ak = 2.0 for m >= 2).
IDCT8_COS: tuple[tuple[float, ...], ...] = build_idct_cos_table(8, start_k=2)

HALF_LOG2_L: tuple[float, ...] = tuple(0.0 if l == 0 else 0.5 * math.log2(l) for l in range(57))
RCONST = 1.0 / (2.0 * math.sqrt(2.0))


def ecc_ambe3600_c0(ambe_fr: list[list[int]]) -> int:
    """Correct the complete extended Golay word, counting parity cells too."""
    received = _pack_lsb_bits(ambe_fr[0], 24)
    word = GOLAY2412_CODEBOOK[check_golay_block(received >> 1)]
    ambe_fr[0][:24] = _unpack_lsb_bits(word, 24)
    return (received ^ word).bit_count()


def demodulate_ambe3600_data(ambe_fr: list[list[int]]) -> None:
    """Demodulate (or modulate, as XOR is involutive) C1 using the C0-seeded PRNG."""
    c0_data = extract_int_msb(reversed(ambe_fr[0][12:24]))
    xor_prng_rows(ambe_fr, c0_data, _AMBE_C1_ROWS)


def ecc_ambe3600_data(ambe_fr: list[list[int]]) -> tuple[list[int], int]:
    """Extract 49-bit ``ambe_d`` from ``ambe_fr[4][24]``, applying Golay(23,12) to C1."""
    c0_bits = [b & 1 for b in reversed(ambe_fr[0][12:24])]
    received = _pack_lsb_bits(ambe_fr[1], 23)
    data = check_golay_block(received)
    errs = (received ^ GOLAY2312_CODEBOOK[data]).bit_count()
    c1_bits = [(data >> i) & 1 for i in range(11, -1, -1)]
    c2_bits = [b & 1 for b in reversed(ambe_fr[2][:11])]
    c3_bits = [b & 1 for b in reversed(ambe_fr[3][:14])]
    return [*c0_bits, *c1_bits, *c2_bits, *c3_bits], errs


def pack_ambe3600_frame(ambe_d: Sequence[int]) -> list[list[int]]:
    """Channel-encode 49-bit ``ambe_d`` into an AMBE-3600 ``ambe_fr[4][24]`` frame."""
    if len(ambe_d) != AMBE_DATA_BITS:
        raise ValueError(f"Expected {AMBE_DATA_BITS} bits in ambe_d, got {len(ambe_d)}")

    ambe_fr = [[0] * 24 for _ in range(4)]
    ambe_fr[0][:] = golay2412_encode(ambe_d[0:12])
    ambe_fr[1][:23] = golay2312_encode(ambe_d[12:24])
    demodulate_ambe3600_data(ambe_fr)
    ambe_fr[2][:11] = [b & 1 for b in reversed(ambe_d[24:35])]
    ambe_fr[3][:14] = [b & 1 for b in reversed(ambe_d[35:49])]
    return ambe_fr


def compute_ambe_spectral_residuals(
    g2_4: Sequence[float],
    g5_8: Sequence[float],
    hocs: tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
    ],
    lmprbl_row: tuple[int, ...],
    idct_block_cos: dict[int, tuple[tuple[float, ...], ...]],
    L: int,
) -> tuple[list[float], float]:
    """Run the 8-point and 4-block IDCTs to produce AMBE residuals ``Tl[1..L]`` and sum."""
    g2, g3, g4 = g2_4
    g5, g6, g7, g8 = g5_8

    r1, r2, r3, r4, r5, r6, r7, r8 = (
        g2 * c2 + g3 * c3 + g4 * c4 + g5 * c5 + g6 * c6 + g7 * c7 + g8 * c8
        for c2, c3, c4, c5, c6, c7, c8 in IDCT8_COS
    )

    rc = RCONST
    blocks = (
        (0.5 * (r1 + r2), rc * (r1 - r2), hocs[0]),
        (0.5 * (r3 + r4), rc * (r3 - r4), hocs[1]),
        (0.5 * (r5 + r6), rc * (r5 - r6), hocs[2]),
        (0.5 * (r7 + r8), rc * (r7 - r8), hocs[3]),
    )

    Tl = [0.0] * (L + 1)
    l = 1
    sum42 = 0.0
    for ji, (c1_val, c2_val, hoc) in zip(lmprbl_row, blocks, strict=False):
        cos_rows = idct_block_cos[ji]
        if ji >= 6:
            h0, h1, h2, h3 = hoc
            for row in cos_rows:
                val = (
                    c1_val * row[0]
                    + c2_val * row[1]
                    + h0 * row[2]
                    + h1 * row[3]
                    + h2 * row[4]
                    + h3 * row[5]
                )
                Tl[l] = val
                sum42 += val
                l += 1
        else:
            coeffs = (c1_val, c2_val, *hoc[: max(0, ji - 2)])
            for row in cos_rows:
                val = 0.0
                for cv, rv in zip(coeffs, row, strict=False):
                    val += cv * rv
                Tl[l] = val
                sum42 += val
                l += 1

    return Tl, sum42


def update_ambe_log2_amplitudes(
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    Tl: list[float],
    sum42: float,
    unvc: float,
) -> None:
    """Interpolate previous ``log2Ml`` and apply spectral residuals ``Tl`` into ``cur_mp``."""
    L = cur_mp.L
    interp, sum43_raw = interpolate_prev_log2_ml(cur_mp, prev_mp)
    sum43 = (0.65 / L) * sum43_raw

    big_gamma = cur_mp.gamma - HALF_LOG2_L[L] - (sum42 / L) - sum43
    cur_log2Ml = cur_mp.log2Ml
    cur_Ml = cur_mp.Ml
    cur_Vl = cur_mp.Vl
    for l in range(1, L + 1):
        log2_ml = Tl[l] + 0.65 * interp[l] + big_gamma
        cur_log2Ml[l] = log2_ml
        amp = 2.0**log2_ml
        cur_Ml[l] = amp if cur_Vl[l] == 1 else (unvc * amp)


def process_ambe_data_f(
    ambe_d: Sequence[int],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    decode_parms: Callable[[Sequence[int], MbeParms, MbeParms], FrameStatus],
    errs: int = 0,
    errs2: int = 0,
    uvquality: int = 3,
    rng: random.Random | None = None,
    *,
    dstar: bool = False,
    tone_synthesizer: Callable[[Sequence[int], MbeParms], list[float]] | None = None,
    frame_rejected: bool | None = None,
    soft_input: bool = False,
    rate_scale: float = 0.001064,
    muting_threshold: float = 0.096,
) -> DecodedDataFloat:
    """Shared AMBE-2400 / AMBE-2450 parameter decode, concealment, tone, and synthesis."""
    err_chars = ["="] * errs2
    cur_mp.error_rate = prev_mp.error_rate
    cur_mp.muting_threshold = muting_threshold
    update_error_stats(cur_mp, errs2, rate_scale=rate_scale)

    if dstar:
        level = prev_mp.dstar_error_level
        if not 0 <= level <= 2**20:
            level = 0.0
        cur_mp.dstar_error_level = _float32(_float32(_DSTAR_MUTE_DECAY * level) + errs2)

    # A rejected channel frame must not change prediction or start a tone.
    status = FrameStatus.VOICE if frame_rejected else decode_parms(ambe_d, cur_mp, prev_mp)

    if status == FrameStatus.ERROR:
        err_chars.append("E")
        cur_mp.repeat_count = 0
        aout_buf = synthesize_silence_f()
        init_mbe_parms(cur_mp, prev_mp, prev_mp_enhanced)
        return DecodedDataFloat(aout_buf, "".join(err_chars))

    if status == FrameStatus.TONE:
        err_chars.append("T")
        cur_mp.repeat_count = 0
        cur_mp.tone_phase = prev_mp.tone_phase
        cur_mp.tone_phase2 = prev_mp.tone_phase2
        if tone_synthesizer is not None:
            aout_buf = tone_synthesizer(ambe_d, cur_mp)
        else:
            aout_buf = synthesize_silence_f()
        prev_mp.tone_phase = cur_mp.tone_phase
        prev_mp.tone_phase2 = cur_mp.tone_phase2
        prev_mp.repeat_count = 0
        prev_mp.dstar_error_level = cur_mp.dstar_error_level
        prev_mp.error_rate = cur_mp.error_rate
        return DecodedDataFloat(aout_buf, "".join(err_chars))

    if status == FrameStatus.SILENCE:
        cur_mp.repeat_count = 0
        # Silence frame is synthesized directly without committing to prev_mp.
        aout_buf = synthesize_speech_f(
            cur_mp,
            prev_mp_enhanced,
            uvquality=uvquality,
            rng=rng,
            high_band_gain=HIGH_BAND_GAIN_AMBE,
        )
        prev_mp.dstar_error_level = cur_mp.dstar_error_level
        prev_mp.error_rate = cur_mp.error_rate
        prev_mp.repeat_count = 0
        return DecodedDataFloat(aout_buf, "".join(err_chars))

    # FrameStatus.VOICE
    if frame_rejected or (frame_rejected is None and (errs >= 4 or errs2 > 3)):
        rate, level = cur_mp.error_rate, cur_mp.dstar_error_level
        use_last_mbe_parms(cur_mp, prev_mp)
        cur_mp.error_rate, cur_mp.dstar_error_level = rate, level
        cur_mp.error_count_total = errs2
        cur_mp.error_count4 = 0
        cur_mp.muting_threshold = muting_threshold
        cur_mp.repeat_count = prev_mp.repeat_count + 1
        err_chars.append("R")
    else:
        cur_mp.repeat_count = 0

    rate_mute = cur_mp.error_rate > cur_mp.muting_threshold
    if dstar:
        rate_mute = not soft_input and cur_mp.dstar_error_level > _DSTAR_MUTE_LEVEL
    if cur_mp.repeat_count >= MAX_FRAME_REPEATS or rate_mute:
        err_chars.append("M")
        aout_buf = synthesize_comfort_noise_f(cur_mp)
        saved_swn = cur_mp.swn
        saved_er = cur_mp.error_rate
        saved_level = cur_mp.dstar_error_level
        init_mbe_parms(cur_mp, prev_mp, prev_mp_enhanced)
        cur_mp.swn = saved_swn
        prev_mp.swn = saved_swn
        cur_mp.error_rate = saved_er
        prev_mp.error_rate = saved_er
        cur_mp.dstar_error_level = prev_mp.dstar_error_level = saved_level
        return DecodedDataFloat(aout_buf, "".join(err_chars))

    apply_adaptive_smoothing(cur_mp, prev_mp)
    move_mbe_parms(cur_mp, prev_mp)
    aout_buf = synthesize_speech_f(
        cur_mp,
        prev_mp_enhanced,
        uvquality=uvquality,
        rng=rng,
        high_band_gain=HIGH_BAND_GAIN_AMBE,
    )
    return DecodedDataFloat(aout_buf, "".join(err_chars))


def process_ambe_frame_f(
    ambe_fr: list[list[int]],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    decode_parms: Callable[[Sequence[int], MbeParms, MbeParms], FrameStatus],
    uvquality: int = 3,
    rng: random.Random | None = None,
    *,
    dstar: bool = False,
    tone_synthesizer: Callable[[Sequence[int], MbeParms], list[float]] | None = None,
) -> DecodedFrameFloat:
    """Shared AMBE-3600 frame loop (C0 ECC -> demod -> C1 ECC -> synthesis)."""
    errs = ecc_ambe3600_c0(ambe_fr)
    demodulate_ambe3600_data(ambe_fr)
    ambe_d, c1_errs = ecc_ambe3600_data(ambe_fr)
    errs2 = errs + c1_errs
    aout_buf, status = process_ambe_data_f(
        ambe_d,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_parms,
        frame_rejected=errs >= 4,
        errs=errs,
        errs2=errs2,
        uvquality=uvquality,
        rng=rng,
        dstar=dstar,
        tone_synthesizer=tone_synthesizer,
    )
    return DecodedFrameFloat(aout_buf, ambe_d, errs, errs2, status)


def process_ambe_soft_frame_f(
    ambe_fr: list[list[SoftBit]],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    decode_parms: Callable[[Sequence[int], MbeParms, MbeParms], FrameStatus],
    uvquality: int = 3,
    rng: random.Random | None = None,
    *,
    dstar: bool,
    tone_synthesizer: Callable[[Sequence[int], MbeParms], list[float]] | None = None,
) -> DecodedFrameFloat:
    """Shared AMBE-3600 soft-decision frame loop."""
    ambe_d, verdict = decode_ambe_soft_bits(ambe_fr, dstar=dstar)
    errs, errs2 = verdict.c0_errors, verdict.total_errors
    rejected = bool(verdict.flags & ProcessFlag.SOFT_REJECTED) or (not dstar and errs >= 4)
    aout_buf, status = process_ambe_data_f(
        ambe_d,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_parms,
        frame_rejected=rejected,
        soft_input=True,
        errs=errs,
        errs2=errs2,
        uvquality=uvquality,
        rng=rng,
        dstar=dstar,
        tone_synthesizer=tone_synthesizer,
    )
    return DecodedFrameFloat(aout_buf, ambe_d, errs, errs2, status)


def process_ambe_frame(
    ambe_fr: list[list[int]],
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    decode_parms: Callable[[Sequence[int], MbeParms, MbeParms], FrameStatus],
    uvquality: int = 3,
    rng: random.Random | None = None,
    *,
    dstar: bool = False,
    tone_synthesizer: Callable[[Sequence[int], MbeParms], list[float]] | None = None,
) -> DecodedFrame:
    """Shared AMBE-3600 frame loop returning 160 int16 PCM samples."""
    float_buf, ambe_d, errs, errs2, status = process_ambe_frame_f(
        ambe_fr,
        cur_mp,
        prev_mp,
        prev_mp_enhanced,
        decode_parms,
        uvquality=uvquality,
        rng=rng,
        dstar=dstar,
        tone_synthesizer=tone_synthesizer,
    )
    return DecodedFrame(float_to_short(float_buf), ambe_d, errs, errs2, status)
