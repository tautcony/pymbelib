"""Tests for core MBE synthesis, adaptive smoothing, tone synthesis, and PCM conversion."""

from __future__ import annotations

import math
import random

import pytest

from pymbelib import (
    HIGH_BAND_GAIN_AMBE,
    HIGH_BAND_GAIN_IMBE,
    MBELIB_VERSION,
    MbeParms,
    ProcessFlag,
    ProcessResult,
    apply_adaptive_smoothing,
    float_to_short,
    float_to_short_nearest,
    format_process_result,
    init_mbe_parms,
    is_valid_ambe2450_tone_id,
    is_valid_dstar_tone_id,
    map_dstar_tone_id,
    max_frame_repeats,
    print_version,
    reset_adaptive_smoothing,
    spectral_amp_enhance,
    spectral_amp_enhance_with_rm0,
    synthesize_comfort_noise,
    synthesize_comfort_noise_f,
    synthesize_silence,
    synthesize_silence_f,
    synthesize_speech_f,
    synthesize_tone,
    synthesize_tone_dstar,
    synthesize_tone_dstar_f,
    synthesize_tone_f,
    update_error_stats,
)
from pymbelib.core.common import interpolate_prev_log2_ml
from pymbelib.core.const import WS
from pymbelib.core.synth import _PHASE_MIN_MAG, _regenerate_voiced_phases


def test_version_and_parms_aliases() -> None:
    assert print_version() == MBELIB_VERSION == "2.6.16"
    assert max_frame_repeats() == 4

    mp = MbeParms()
    mp.repeat = 3
    assert mp.repeat_count == 3
    mp.repeat_count = 1
    assert mp.repeat == 1


def test_float_to_short_headroom_and_nearest() -> None:
    # 95% headroom limit: 32767 * 0.95 = 31128.65 -> truncated to ±31128.
    buf = [0.0, 1.0, -1.0, 10000.0, -10000.0, float("nan")]
    assert float_to_short(buf) == [0, 7, -7, 31128, -31128, 0]

    # Full-scale nearest with halves away from zero.
    nearest_buf = [0.0, 0.5 / 7.0, -0.5 / 7.0, 10000.0, -10000.0, float("nan")]
    assert float_to_short_nearest(nearest_buf) == [0, 1, -1, 32767, -32768, 0]


def test_prediction_stops_at_last_initialized_harmonic() -> None:
    prev = MbeParms(L=23)
    prev.log2Ml[23] = 1.25
    prev.log2Ml[24] = math.nan
    interp, total = interpolate_prev_log2_ml(MbeParms(L=23), prev)
    assert interp[-1] == total == 1.25


def test_spectral_amp_enhance_preserves_energy_and_sanitizes() -> None:
    mp = MbeParms()
    mp.L = 20
    mp.w0 = 0.12
    for l in range(1, mp.L + 1):
        mp.Ml[l] = 10.0 + l
    mp.Ml[3] = float("nan")
    mp.Ml[4] = -5.0

    rm0 = spectral_amp_enhance_with_rm0(mp, high_band_gain=1.0)
    assert mp.Ml[3] == 0.0
    assert mp.Ml[4] == 0.0
    enhanced_energy = sum(mp.Ml[l] ** 2 for l in range(1, mp.L + 1))
    assert math.isclose(enhanced_energy, rm0, rel_tol=1e-6)

    # High-band boost variants remain finite and positive.
    spectral_amp_enhance(mp, high_band_gain=HIGH_BAND_GAIN_IMBE)
    spectral_amp_enhance(mp, high_band_gain=HIGH_BAND_GAIN_AMBE)
    assert all(math.isfinite(mp.Ml[l]) and mp.Ml[l] >= 0.0 for l in range(1, mp.L + 1))


def test_adaptive_smoothing_and_error_stats() -> None:
    cur, prev, prev_enh = MbeParms(), MbeParms(), MbeParms()
    init_mbe_parms(cur, prev, prev_enh)
    cur.L = 16
    for l in range(1, cur.L + 1):
        cur.Ml[l] = 25000.0

    # High error rate lowers amplitude_threshold and caps spikes.
    cur.error_rate = 0.02
    update_error_stats(cur, total_errors=6, c4_errors=1)
    assert cur.error_count_total == 6
    assert cur.error_count4 == 1
    apply_adaptive_smoothing(cur, prev)
    assert cur.amplitude_threshold < 20480
    assert all(cur.Ml[l] <= cur.amplitude_threshold for l in range(1, cur.L + 1))

    reset_adaptive_smoothing(cur)
    assert cur.error_rate == 0.0
    assert cur.repeat_count == 0


def test_comfort_noise_and_silence() -> None:
    assert synthesize_silence() == [0] * 160
    assert synthesize_silence_f() == [0.0] * 160

    mp = MbeParms()
    cn1 = synthesize_comfort_noise_f(mp)
    swn_after_1 = mp.swn
    cn2 = synthesize_comfort_noise_f(mp)
    assert len(cn1) == 160
    assert any(v != 0.0 for v in cn1)
    assert swn_after_1 != 0
    assert cn1 != cn2

    cn_i16 = synthesize_comfort_noise(MbeParms())
    assert len(cn_i16) == 160
    assert all(-200 <= v <= 200 for v in cn_i16)


def test_tone_synthesis_ambe2450_and_dstar() -> None:
    assert is_valid_ambe2450_tone_id(32)
    assert is_valid_ambe2450_tone_id(163)
    assert not is_valid_ambe2450_tone_id(4)
    assert not is_valid_ambe2450_tone_id(255)

    assert is_valid_dstar_tone_id(32)
    assert is_valid_dstar_tone_id(147)
    assert not is_valid_dstar_tone_id(148)
    assert map_dstar_tone_id(128) == 129
    assert map_dstar_tone_id(144) == 160
    assert map_dstar_tone_id(200) is None

    # AMBE+2 single tone (1000 Hz) with phase continuity across frames
    state = MbeParms()
    f1 = synthesize_tone_f(32, 120, state)
    phase_after_1 = state.tone_phase
    f2 = synthesize_tone_f(32, 120, state)
    assert len(f1) == 160
    assert max(abs(x) for x in f1) > 100.0
    assert phase_after_1 != 0
    assert f1 != f2 or phase_after_1 == 0

    # AMBE+2 dual tone (DTMF)
    dual = synthesize_tone(128, 110, MbeParms())
    assert len(dual) == 160
    assert max(abs(x) for x in dual) > 100

    # D-STAR single & DTMF tones
    ds_f = synthesize_tone_dstar_f(32, 220, MbeParms())
    ds_i = synthesize_tone_dstar(128, 220, MbeParms())
    assert max(abs(x) for x in ds_f) > 100.0
    assert max(abs(x) for x in ds_i) > 100
    assert synthesize_tone_dstar_f(250, 220) == [0.0] * 160


def test_soft_rejection_flag_mask() -> None:
    flags = ProcessFlag.SOFT_INPUT | ProcessFlag.C0_VALID | ProcessFlag.SOFT_REJECTED
    assert int(flags) == 0x0803


def test_process_result_formatting() -> None:
    res = ProcessResult(
        c0_errors=1,
        total_errors=3,
        flags=ProcessFlag.REPEAT | ProcessFlag.MUTE,
    )
    assert format_process_result(res) == "MR==="


@pytest.mark.parametrize(("count", "enabled"), [(7, True), (8, False), (8, True)])
def test_voiced_phase_correction_thresholds(count: int, enabled: bool) -> None:
    prev = MbeParms(w0=0.01)
    cur = MbeParms(L=count, w0=0.015, phase_correction=enabled)
    for l in range(1, count + 1):
        prev.PSIl[l] = 0.25
        cur.Vl[l] = 1
        cur.Ml[l] = 1.0
    cur.Vl[3] = 0
    cur.Ml[4] = _PHASE_MIN_MAG

    _regenerate_voiced_phases(cur, prev)

    for l in range(1, count + 1):
        assert cur.PSIl[l] == pytest.approx(0.25 + 2 * l)
        if not enabled or count < 8 or l in (3, 4):
            assert cur.PHIl[l] == cur.PSIl[l]
    if enabled and count >= 8:
        assert cur.PHIl[1] != cur.PSIl[1]


@pytest.mark.parametrize(
    ("count", "active_mod", "enabled", "expected_calls"),
    [
        (7, 1, True, 0),
        (56, 1, False, 0),
        (56, 0, True, 0),
        (56, 8, True, 7),
        (56, 1, True, 56),
    ],
)
def test_voiced_phase_correction_trig_call_count(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    active_mod: int,
    enabled: bool,
    expected_calls: int,
) -> None:
    prev = MbeParms(w0=0.048)
    cur = MbeParms(L=count, w0=0.05, phase_correction=enabled)
    for l in range(1, count + 1):
        prev.PSIl[l] = 0.1 * l
        if active_mod and l % active_mod == 0:
            cur.Vl[l] = 1
            cur.Ml[l] = 1.0

    orig_cos = math.cos
    orig_sin = math.sin
    counts = {"cos": 0, "sin": 0}

    def counted_cos(x: float) -> float:
        counts["cos"] += 1
        return orig_cos(x)

    def counted_sin(x: float) -> float:
        counts["sin"] += 1
        return orig_sin(x)

    monkeypatch.setattr(math, "cos", counted_cos)
    monkeypatch.setattr(math, "sin", counted_sin)

    _regenerate_voiced_phases(cur, prev)
    assert counts["cos"] == expected_calls
    assert counts["sin"] == expected_calls


@pytest.mark.parametrize("uvq", [1, 3, 8, 64, 0, -1, 65])
def test_unvoiced_synthesis_uvquality_and_rng_state(uvq: int) -> None:
    prev = MbeParms(L=16, w0=0.07)
    cur = MbeParms(L=16, w0=0.07)
    for l in range(1, 17):
        prev.Vl[l] = 0 if l % 2 == 0 else 1
        cur.Vl[l] = 0
        prev.Ml[l] = 10.0
        cur.Ml[l] = 10.0

    rng1 = random.Random(12345)
    rng2 = random.Random(12345)
    effective_uvq = uvq if 1 <= uvq <= 64 else 3

    out1 = synthesize_speech_f(cur, prev, uvquality=uvq, rng=rng1)
    prev_ref = MbeParms(L=16, w0=0.07)
    for l in range(1, 17):
        prev_ref.Vl[l] = 0 if l % 2 == 0 else 1
        prev_ref.Ml[l] = 10.0
    out2 = synthesize_speech_f(cur, prev_ref, uvquality=effective_uvq, rng=rng2)

    assert out1 == out2
    assert rng1.getstate() == rng2.getstate()
    assert len(out1) == 160
    assert all(math.isfinite(x) for x in out1)


def test_unvoiced_batches_match_scalar_accumulation() -> None:
    cur = MbeParms(L=17, w0=0.09)
    prev = MbeParms(L=19, w0=0.08)
    cur.Ml[1:18] = [2.5] * 17
    prev.Ml[1:20] = [1.5] * 19
    quality = 8
    rng = random.Random(52)
    reference_rng = random.Random(52)
    actual = synthesize_speech_f(cur, prev, uvquality=quality, rng=rng)

    # The decoder stores the enhanced current frame in prev after synthesis.
    expected = [0.0] * 160
    for magnitudes, w0, offset in ((prev.Ml[1:18], cur.w0, 0), ([1.5] * 19, 0.08, 160)):
        for l, magnitude in enumerate(magnitudes, 1):
            amp = magnitude * (1.0 / math.sqrt(quality))
            for q in range(quality):
                freq = w0 * (l + (q + 0.5) / quality - 0.5)
                phase = reference_rng.uniform(-1.0, 1.0) * (2.0 * math.pi)
                for n in range(160):
                    expected[n] += WS[n + offset] * amp * math.cos(phase + freq * n)
    assert actual == [sample * (1.0 / 7.0) for sample in expected]
    assert rng.getstate() == reference_rng.getstate()


def test_unvoiced_synthesis_silence_and_nyquist_boundary() -> None:
    prev = MbeParms(L=8, w0=math.pi / 4.0)
    cur = MbeParms(L=8, w0=math.pi / 4.0)
    # All zero magnitudes -> exact silence and no RNG consumption.
    rng = random.Random(7)
    state_before = rng.getstate()
    assert synthesize_speech_f(cur, prev, uvquality=3, rng=rng) == [0.0] * 160
    assert rng.getstate() == state_before

    # Populate high harmonics at/above Nyquist so they are skipped.
    for l in range(4, 9):
        cur.Vl[l] = 0
        cur.Ml[l] = 10.0
    assert synthesize_speech_f(cur, prev, uvquality=3, rng=rng) == [0.0] * 160
    assert rng.getstate() == state_before
