"""End-to-end codec tests for AMBE-2400, AMBE-2450, IMBE-7200, and IMBE-7100."""

from __future__ import annotations

from collections.abc import Callable
import math
import random

import pytest

from pymbelib import (
    Ambe2400Decoder,
    Ambe2450Decoder,
    FrameStatus,
    Imbe7100x4400Decoder,
    Imbe7200x4400Decoder,
    MbeParms,
    ProcessFlag,
    SoftBit,
    decode_ambe2400_parms,
    decode_ambe2450_parms,
    decode_ambe_soft_bits,
    decode_imbe4400_parms,
    decode_tone_info,
    init_mbe_parms,
    pack_ambe3600x2400_frame,
    pack_ambe3600x2450_frame,
    pack_dstar_bytes,
    pack_imbe7100x4400_frame,
    pack_imbe7200x4400_frame,
    soft_bits_from_hard,
    unpack_dstar_bytes,
)
from pymbelib.ambe.ambe2400_const import AMBE_PLUS_DG, AMBE_PLUS_LMPRBL
from pymbelib.ambe.ambe2450_const import AMBE_L_TABLE, AMBE_LMPRBL, AMBE_W0_TABLE
from pymbelib.core.common import BaseMbeDecoder
from pymbelib.imbe.const import BA


def _set_bits(vec: list[int], indices: tuple[int, ...], value: int) -> None:
    width = len(indices)
    for pos, idx in enumerate(indices):
        vec[idx] = (value >> (width - 1 - pos)) & 1


def test_ambe_pitch_gain_and_harmonic_tables() -> None:
    assert AMBE_PLUS_LMPRBL[20] == (4, 5, 5, 6)
    assert AMBE_LMPRBL[20] == (4, 5, 5, 6)
    assert AMBE_L_TABLE[17] == 12
    assert AMBE_PLUS_DG[1] == 0.068
    assert AMBE_PLUS_DG[63] == 5.420783
    assert math.isclose(AMBE_W0_TABLE[0], 2.0**-4.322605, rel_tol=1e-12)


def test_dstar_bytes_roundtrip_and_canonical_packing() -> None:
    rng = random.Random(42)
    ambe_d = [rng.randint(0, 1) for _ in range(49)]
    ambe_fr = pack_ambe3600x2400_frame(ambe_d)
    packed = pack_dstar_bytes(ambe_fr)
    assert len(packed) == 9

    unpacked = unpack_dstar_bytes(packed)
    # Every bit placed by DSTAR_DW/DSTAR_DX round-trips identically.
    assert pack_dstar_bytes(unpacked) == packed

    dec = Ambe2400Decoder(seed=0)
    res = dec.decode_dstar_bytes(packed)
    assert len(res.samples) == 160


def test_dstar_scrambled_c1_parity_and_raw_bit() -> None:
    frame = pack_ambe3600x2400_frame([0] * 49)
    assert frame[2][10] == 1
    assert pack_ambe3600x2450_frame([0] * 49)[2][10] == 0
    frame[2][10] ^= 1
    soft = [soft_bits_from_hard(row) for row in frame]
    bits, result = decode_ambe_soft_bits(soft, dstar=True)
    assert bits[24] == 0
    assert (result.c0_errors, result.total_errors) == (0, 1)
    assert decode_ambe_soft_bits(soft, dstar=False)[1].total_errors == 0


def test_dstar_packing_rejects_nonbinary_unused_cells() -> None:
    frame = pack_ambe3600x2400_frame([0] * 49)
    frame[3][23] = 2
    with pytest.raises(ValueError):
        pack_dstar_bytes(frame)


def test_dstar_rejected_header_does_not_replace_history() -> None:
    decoder = Ambe2400Decoder(seed=52)
    frame = pack_ambe3600x2400_frame([0] * 49)
    decoder.decode_frame(frame)
    before = decoder.prev_mp.log2Ml.copy()
    for i in (0, 1, 2, 3):
        frame[0][i] ^= 1
    assert decoder.decode_frame(frame).status == "====R"
    assert decoder.prev_mp.log2Ml == before
    # The extended soft search can still accept this particular four-bit tie.
    assert decoder.decode_soft_frame([soft_bits_from_hard(row) for row in frame]).status == "===="


def test_dstar_soft_input_ignores_hard_error_level() -> None:
    frame = pack_ambe3600x2400_frame([0] * 49)
    hard = Ambe2400Decoder(seed=52)
    soft = Ambe2400Decoder(seed=52)
    hard.prev_mp.dstar_error_level = soft.prev_mp.dstar_error_level = 520.0
    assert hard.decode_frame(frame).status == "M"
    assert soft.decode_soft_frame([soft_bits_from_hard(row) for row in frame]).status == ""
    assert soft.prev_mp.dstar_error_level == hard.prev_mp.dstar_error_level > 510
    soft.reset()
    assert soft.prev_mp.dstar_error_level == 0


def test_ambe2400_voice_silence_error_and_tone_synthesis() -> None:
    cur, prev, prev_enh = MbeParms(), MbeParms(), MbeParms()
    init_mbe_parms(cur, prev, prev_enh)

    # Voice frame with absolute gamma = 2 * AMBE_PLUS_DG[b2] - 0.09
    voice_d = [0] * 49
    _set_bits(voice_d, (0, 1, 2, 3, 4, 5, 48), 40)  # b0 = 40
    _set_bits(voice_d, (6, 7, 8, 9, 42, 43), 20)  # b2 = 20
    assert decode_ambe2400_parms(voice_d, cur, prev) == FrameStatus.VOICE
    assert math.isclose(cur.gamma, 2.0 * AMBE_PLUS_DG[20] - 0.09, rel_tol=1e-9)

    # b0 == 124 -> null/silence voice frame (L=14, all unvoiced)
    null_d = [0] * 49
    _set_bits(null_d, (0, 1, 2, 3, 4, 5, 48), 124)
    assert decode_ambe2400_parms(null_d, cur, prev) == FrameStatus.VOICE
    assert cur.L == 14
    assert all(v == 0 for v in cur.Vl[1:15])

    # b0 in (125, 127) -> ERROR
    for bad_b0 in (125, 127):
        err_d = [0] * 49
        _set_bits(err_d, (0, 1, 2, 3, 4, 5, 48), bad_b0)
        assert decode_ambe2400_parms(err_d, cur, prev) == FrameStatus.ERROR

    # b0 == 126 with valid D-STAR single tone ID=32 (1000 Hz) & high volume -> synthesizes audio!
    tone_d = [0] * 49
    _set_bits(tone_d, (0, 1, 2, 3, 4, 5, 48), 126)
    # def_idx=2 -> T7=0, T6=0, T5=1 -> base 32; low bits=0 -> tone_id=32
    _set_bits(tone_d, (6, 7, 8), 2)
    _set_bits(tone_d, (12, 13, 14, 15, 16, 44, 45, 17), 220)
    info = decode_tone_info(tone_d)
    assert info.kind == "single"
    assert info.index == 32
    assert info.volume == 220

    dec = Ambe2400Decoder(seed=1)
    tone_res = dec.decode_data(tone_d)
    assert "T" in tone_res.status
    assert len(tone_res.samples) == 160
    assert max(abs(x) for x in tone_res.samples) > 100


def test_ambe2450_b3_b4_silence_tone_and_soft_decode() -> None:
    cur, prev, prev_enh = MbeParms(), MbeParms(), MbeParms()
    init_mbe_parms(cur, prev, prev_enh)

    # Voice frame with bit 43 toggled affects b3 (not b4)
    base_d = [0] * 49
    _set_bits(base_d, (0, 1, 2, 3, 37, 38, 39), 30)  # b0 = 30
    _set_bits(base_d, (8, 9, 10, 11, 36), 15)  # b2 = 15
    assert decode_ambe2450_parms(base_d, cur, prev) == FrameStatus.VOICE
    ml_base = list(cur.Ml[1 : cur.L + 1])

    alt_d = list(base_d)
    alt_d[43] ^= 1
    assert decode_ambe2450_parms(alt_d, cur, prev) == FrameStatus.VOICE
    assert cur.Ml[1 : cur.L + 1] != ml_base

    # Wideband unvoiced row (b1 >= 18) -> L=56, w0=2.81/56
    wb_d = list(base_d)
    _set_bits(wb_d, (4, 5, 6, 7, 35), 20)
    assert decode_ambe2450_parms(wb_d, cur, prev) == FrameStatus.VOICE
    assert cur.L == 56
    assert math.isclose(cur.w0, 2.81 / 56.0, rel_tol=1e-9)

    # Silence frame: b0=124, b1=16 -> FrameStatus.SILENCE; b1=0 -> ERROR
    sil_d = [0] * 49
    _set_bits(sil_d, (0, 1, 2, 3, 37, 38, 39), 124)
    _set_bits(sil_d, (4, 5, 6, 7, 35), 16)
    assert decode_ambe2450_parms(sil_d, cur, prev) == FrameStatus.SILENCE
    assert cur.L == 15

    bad_sil_d = [0] * 49
    _set_bits(bad_sil_d, (0, 1, 2, 3, 37, 38, 39), 124)
    _set_bits(bad_sil_d, (4, 5, 6, 7, 35), 5)
    assert decode_ambe2450_parms(bad_sil_d, cur, prev) == FrameStatus.ERROR

    # AMBE+2 tone prefix bits[0:6] == 1 with bits[45:49] == 0 -> synthesizes non-zero tone!
    tone_d = [0] * 49
    for i in range(6):
        tone_d[i] = 1
    _set_bits(tone_d, (6, 7, 8, 9, 10, 11, 35, 36), 32)  # tone_id = 32
    _set_bits(tone_d, (16, 17, 18, 19, 37, 38, 39), 120)  # ad = 120
    dec = Ambe2450Decoder(seed=2)
    tone_res = dec.decode_data(tone_d)
    assert "T" in tone_res.status
    assert max(abs(x) for x in tone_res.samples) > 100

    # Full frame + soft-decision frame round-trip
    fr = pack_ambe3600x2450_frame(base_d)
    hard_res = dec.decode_frame(fr)
    assert hard_res.bits == base_d
    assert hard_res.c0_errors == 0

    soft_fr = [soft_bits_from_hard(row, 240) for row in fr]
    soft_res = dec.decode_soft_frame(soft_fr)
    assert soft_res.bits == base_d
    assert len(soft_res.samples) == 160


@pytest.mark.parametrize("weight,expected", [(0, 0), (127, 0), (128, 1), (255, 1)])
def test_ambe_weighted_parity_errors_round_per_word(weight: int, expected: int) -> None:
    frame = pack_ambe3600x2450_frame([0] * 49)
    frame[0][0] ^= 1
    frame[1][0] ^= 1
    soft = [soft_bits_from_hard(row) for row in frame]
    for row in (0, 1):
        soft[row][0] = SoftBit(frame[row][0], weight)
    decoder = Ambe2450Decoder(seed=52)
    hard = decoder.decode_frame(frame)
    assert (hard.c0_errors, hard.total_errors) == (1, 2)
    out = decoder.decode_soft_frame(soft)
    assert out.bits == hard.bits == [0] * 49
    assert (out.c0_errors, out.total_errors) == (expected, 2 * expected)


def test_ambe_soft_tie_repeats_previous_frame_with_zero_reported_errors() -> None:
    frame = pack_ambe3600x2450_frame([0] * 49)
    soft = [soft_bits_from_hard(row) for row in frame]
    # Halfway between C0 codewords 0 and 0x800, differing only in the top data bit.
    for i in (0, 2, 4, 5, 6, 10, 11, 23):
        soft[0][i] = SoftBit(int(i <= 5), 1)
    _, result = decode_ambe_soft_bits(soft, dstar=False)
    assert result.flags == (
        ProcessFlag.SOFT_INPUT | ProcessFlag.C0_VALID | ProcessFlag.SOFT_REJECTED
    )
    assert result.total_errors == 0
    decoder = Ambe2450Decoder(seed=52)
    decoder.decode_frame(frame)
    previous = decoder.prev_mp.log2Ml.copy()
    assert decoder.decode_soft_frame(soft).status == "R"
    assert decoder.prev_mp.log2Ml == previous


@pytest.mark.parametrize("dstar", [False, True])
def test_ambe_soft_rejection_distance_threshold(dstar: bool) -> None:
    pack = pack_ambe3600x2400_frame if dstar else pack_ambe3600x2450_frame
    frame = pack([0] * 49)
    for row in (0, 1):
        for i in (1, 2, 3):
            frame[row][i] ^= 1
    soft = [soft_bits_from_hard(row) for row in frame]
    # 2 * 3 + 3 full contradictions exceeds the 8.25 limit.
    _, result = decode_ambe_soft_bits(soft, dstar=dstar)
    assert result.flags & ProcessFlag.SOFT_REJECTED
    soft[1][3] = SoftBit(frame[1][3] ^ 1)
    _, result = decode_ambe_soft_bits(soft, dstar=dstar)
    assert result.total_errors == 5
    assert not result.flags & ProcessFlag.SOFT_REJECTED
    decoder = Ambe2400Decoder(seed=52) if dstar else Ambe2450Decoder(seed=52)
    assert decoder.decode_soft_frame(soft).status == "====="


def test_imbe_g5_quantization_step_at_23_harmonics() -> None:
    assert BA[23 - 9][3] == (4, 0.058)


@pytest.mark.parametrize("errors,repeat", [(10, False), (11, True)])
def test_imbe_channel_repeat_threshold(errors: int, repeat: bool) -> None:
    frame = pack_imbe7200x4400_frame([0] * 88)
    for i in range(errors):
        frame[i // 3][22 - i % 3] ^= 1
    result = Imbe7200x4400Decoder(seed=52).decode_frame(frame)
    assert result.total_errors == errors
    assert ("R" in result.status) == repeat


def test_imbe7200_and_imbe7100_roundtrip_and_soft_decode() -> None:
    rng = random.Random(123)
    imbe_d = [rng.randint(0, 1) for _ in range(88)]
    # Set valid b0 = 60 in IMBE-7200 positions (0..5, 85, 86)
    _set_bits(imbe_d, (0, 1, 2, 3, 4, 5, 85, 86), 60)

    # Verify P25 pitch grid vs ProVoice nominal pitch
    cur_p25, prev = MbeParms(), MbeParms()
    cur_pv = MbeParms()
    init_mbe_parms(cur_p25, prev, MbeParms())
    assert decode_imbe4400_parms(imbe_d, cur_p25, prev, use_p25_pitch_grid=True) == 0
    assert decode_imbe4400_parms(imbe_d, cur_pv, prev, use_p25_pitch_grid=False) == 0
    expected_steps = math.floor(2097152.0 / (2 * 60 + 79))
    assert math.isclose(cur_p25.w0, 2.0 * math.pi * expected_steps / 524288.0, rel_tol=1e-12)
    assert math.isclose(cur_pv.w0, (4.0 * math.pi) / (60 + 39.5), rel_tol=1e-12)

    # IMBE-7200 hard & soft frame round-trip
    dec7200 = Imbe7200x4400Decoder(seed=3)
    fr7200 = pack_imbe7200x4400_frame(imbe_d)
    res7200 = dec7200.decode_frame(fr7200)
    assert res7200.bits == imbe_d
    assert res7200.total_errors == 0
    assert len(res7200.samples) == 160

    soft_fr7200 = [soft_bits_from_hard(row, 255) for row in fr7200]
    sres7200 = dec7200.decode_soft_frame(soft_fr7200)
    assert sres7200.bits == imbe_d
    assert len(sres7200.samples) == 160

    # IMBE-7100 (ProVoice) hard & soft frame round-trip
    imbe7100_d = [rng.randint(0, 1) for _ in range(88)]
    _set_bits(imbe7100_d, (1, 2, 3, 4, 5, 6, 86, 87), 60)
    dec7100 = Imbe7100x4400Decoder(seed=4)
    fr7100 = pack_imbe7100x4400_frame(imbe7100_d)
    res7100 = dec7100.decode_frame(fr7100)
    assert res7100.total_errors == 0
    assert len(res7100.samples) == 160

    soft_fr7100 = [soft_bits_from_hard(row, 255) for row in fr7100]
    sres7100 = dec7100.decode_soft_frame(soft_fr7100)
    assert sres7100.total_errors == 0
    assert len(sres7100.samples) == 160


@pytest.mark.parametrize("enabled", [True, False])
def test_error_repeat_and_mute_behavior(enabled: bool) -> None:
    dec = Ambe2450Decoder(seed=5, phase_correction=enabled)
    voice_d = [0] * 49
    _set_bits(voice_d, (0, 1, 2, 3, 37, 38, 39), 25)
    dec.decode_data(voice_d)

    # 4 consecutive high-error frames trigger repeat ('R') then mute ('M')
    statuses: list[str] = []
    for _ in range(4):
        _, st = dec.decode_data(voice_d, errs=4, errs2=4)
        statuses.append(st)
    assert "R" in statuses[0]
    assert "M" in statuses[-1]
    dec.decode_data(voice_d)
    assert dec.prev_mp_enhanced.phase_correction is enabled


@pytest.mark.parametrize(
    ("decoder_type", "pack", "width", "payload"),
    [
        (Ambe2400Decoder, pack_ambe3600x2400_frame, 49, 0x1D4059F58D106),
        (Ambe2450Decoder, pack_ambe3600x2450_frame, 49, 0xCAFC473B99C1),
        (Imbe7100x4400Decoder, pack_imbe7100x4400_frame, 88, 0xB27B8F5AD2542F5B845062),
        (Imbe7200x4400Decoder, pack_imbe7200x4400_frame, 88, 0xB27B8F5AD2542F5B845062),
    ],
)
def test_phase_correction_is_per_decoder_and_survives_reset(
    decoder_type: type[BaseMbeDecoder],
    pack: Callable[[list[int]], list[list[int]]],
    width: int,
    payload: int,
) -> None:
    bits = [int(bit) for bit in f"{payload:0{width}b}"]
    frame = pack(bits)
    soft = [soft_bits_from_hard(row, 255) for row in frame]
    default = decoder_type(seed=52)
    enabled = decoder_type(seed=52, phase_correction=True)
    plain = decoder_type(seed=52, phase_correction=False)
    decoders = (default, enabled, plain)
    for _ in range(2):
        original, corrected, raw = [d.decode_data(bits) for d in decoders]
        assert original == corrected
        assert raw.samples != corrected.samples
        state = enabled.prev_mp_enhanced
        assert state.PHIl[1 : state.L + 1] != state.PSIl[1 : state.L + 1]
        hard_results = [d.decode_frame(frame) for d in decoders]
        assert hard_results[0] == hard_results[1]
        assert hard_results[2].samples != hard_results[1].samples
        soft_results = [d.decode_soft_frame_f(soft) for d in decoders]
        assert soft_results[0] == soft_results[1]
        assert soft_results[2].samples != soft_results[1].samples
        state = plain.prev_mp_enhanced
        assert state.PHIl[1 : state.L + 1] == state.PSIl[1 : state.L + 1]
        for decoder in decoders:
            decoder.reset()
            for buffer in (decoder.cur_mp, decoder.prev_mp, decoder.prev_mp_enhanced):
                assert buffer.phase_correction is (decoder is not plain)
