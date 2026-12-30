"""Checks for benchmark inputs and comparisons without wall-clock assertions."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from benchmark_decode import CODECS, NOISY_SCENARIOS, build_scenario_inputs, measure
from benchmark_dstar import generate_dstar_stream, split_frames
from benchmark_reception import voice_bursts
from benchmark_recordings import extract_dmr, unpack_dmr
from compare_benchmarks import compare
from pymbelib import Ambe2450Decoder, pack_ambe3600x2450_frame


def test_dstar_recording_boundaries() -> None:
    frames = [b"AMBE12345", bytes(9)]
    raw = b"".join(frames)
    assert split_frames(raw) == split_frames(b"AMBE" + raw) == frames
    for invalid in (b"", b"AMBE", raw[:-1]):
        with pytest.raises(ValueError):
            split_frames(invalid)


def test_benchmark_comparison_v1_legacy() -> None:
    row = dict(codec="ambe2400", input="hard", phase_correction=True, median_us=100)
    report = dict(python="3.12", platform="test", rounds=3, frames_per_round=40, results=[row])
    for delta in (-15, 0, 20):
        updated = dict(report, results=[dict(row, median_us=100 + delta)])
        assert compare(report, updated) == {"ambe2400/hard/on": delta}
    for invalid in (
        dict(report, rounds=1),
        dict(report, results=[row, row]),
        dict(report, results=[dict(row, input="soft")]),
        dict(report, results=[dict(row, median_us=0)]),
    ):
        with pytest.raises(ValueError):
            compare(report, invalid)


def test_benchmark_comparison_v2_and_cross_schema() -> None:
    row = dict(
        codec="ambe2400",
        input="soft",
        scenario="soft_single_error",
        phase_correction=True,
        input_digest="abc123",
        median_us=200,
    )
    report_v2 = dict(
        schema=2,
        python="3.13",
        platform="test",
        rounds=5,
        frames_per_round=20,
        seed=52,
        uvquality=3,
        results=[row],
    )
    faster = dict(report_v2, results=[dict(row, median_us=150)])
    assert compare(report_v2, faster) == {"ambe2400/soft_single_error/on": -25.0}

    # Reject cross-schema comparison
    report_v1 = dict(
        python="3.13",
        platform="test",
        rounds=5,
        frames_per_round=20,
        results=[dict(codec="ambe2400", input="soft", phase_correction=True, median_us=200)],
    )
    with pytest.raises(ValueError, match="schema"):
        compare(report_v1, report_v2)

    # Reject mismatched seed / uvquality / digest / duplicate / missing
    for invalid in (
        dict(report_v2, seed=99),
        dict(report_v2, uvquality=1),
        dict(report_v2, results=[dict(row, input_digest="different")]),
        dict(report_v2, results=[row, row]),
        dict(report_v2, results=[]),
    ):
        with pytest.raises(ValueError):
            compare(report_v2, invalid)


def test_compare_benchmarks_cli_exit_codes(tmp_path: Path) -> None:
    row = dict(
        codec="ambe2400",
        input="soft",
        scenario="soft_single_error",
        phase_correction=True,
        input_digest="abc",
        median_us=100,
    )
    base = dict(
        schema=2,
        python="3.13",
        platform="test",
        rounds=1,
        frames_per_round=4,
        seed=52,
        uvquality=3,
        results=[row],
    )
    cand = dict(base, results=[dict(row, median_us=120)])
    base_file = tmp_path / "base.json"
    cand_file = tmp_path / "cand.json"
    base_file.write_text(json.dumps(base), encoding="utf-8")
    cand_file.write_text(json.dumps(cand), encoding="utf-8")

    script = Path(__file__).with_name("compare_benchmarks.py")
    ok = subprocess.run(
        [sys.executable, str(script), str(base_file), str(cand_file), "--fail-above", "25"]
    )
    assert ok.returncode == 0
    fail = subprocess.run(
        [sys.executable, str(script), str(base_file), str(cand_file), "--fail-above", "10"]
    )
    assert fail.returncode == 1


@pytest.mark.parametrize("codec_name", tuple(CODECS))
def test_noisy_scenarios_deterministic_and_active(codec_name: str) -> None:
    codec = CODECS[codec_name]
    for scenario in NOISY_SCENARIOS:
        _, _, digest1, count1 = measure(codec, scenario, True, cycles=1)
        _, stats2, digest2, count2 = measure(codec, scenario, True, cycles=1)
        assert digest1 == digest2
        assert count1 == count2
        kind, frames, _ = build_scenario_inputs(codec, scenario)
        assert len(frames) == count1
        if kind == "soft":
            if codec.width == 49 and scenario in (
                "soft_single_error",
                "soft_multi_error",
                "soft_erasure",
            ):
                assert stats2.total_errors == 0
            else:
                assert stats2.total_errors > 0
        else:
            assert any("R" in k or "M" in k for k in stats2.status_counts)


def test_dstar_pitch_sweep() -> None:
    from pymbelib import Ambe2400Decoder

    frames = split_frames(generate_dstar_stream())
    decoder = Ambe2400Decoder(seed=52)
    expected = [*range(125), *range(123, -1, -1), 124]
    for frame, expected_pitch in zip(frames[:250], expected, strict=True):
        result = decoder.decode_dstar_bytes(frame)
        pitch = (int("".join(map(str, result.bits[:6])), 2) << 1) | result.bits[48]
        assert pitch == expected_pitch
        assert result.total_errors == 0
        assert not result.status
        assert len(result.samples) == 160


@pytest.mark.parametrize("errors", [0, 6, 7])
def test_dmr_voice_sync_tolerance(errors: int) -> None:
    payload = bytes(range(27))
    word = int.from_bytes(payload, "big")
    sync = 0x7F7D5DD57DFD ^ ((1 << errors) - 1)
    burst = ((word >> 108) << 156) | (sync << 108) | (word & ((1 << 108) - 1))
    raw = burst.to_bytes(33, "big")
    assert list(voice_bursts(raw)) == ([(108, errors, payload)] if errors <= 6 else [])
    assert not list(voice_bursts(raw[:-1]))


def test_dmr_gateway_interleave() -> None:
    # Interleaved encoding of the 49-bit test payload below.
    frame = unpack_dmr(bytes.fromhex("857e727cb1b3e8552d"))
    result = Ambe2450Decoder(seed=52).decode_frame_f(frame)
    assert result.total_errors == 0
    assert result.bits == [int(b) for b in f"{0x123456789ABCD:049b}"]
    assert pack_ambe3600x2450_frame(result.bits) == frame
    with pytest.raises(ValueError):
        unpack_dmr(bytes(8))
    with pytest.raises(ValueError):
        list(extract_dmr(bytes(48000)))
