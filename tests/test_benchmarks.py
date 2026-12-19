"""Checks for benchmark inputs and comparisons without wall-clock assertions."""

import hashlib

import pytest

from benchmark_dstar import DEFAULT_RECORDING, split_frames
from compare_benchmarks import compare
from pymbelib import Ambe2400Decoder


def test_dstar_recording_boundaries() -> None:
    frames = [b"AMBE12345", bytes(9)]
    raw = b"".join(frames)
    assert split_frames(raw) == split_frames(b"AMBE" + raw) == frames
    for invalid in (b"", b"AMBE", raw[:-1]):
        with pytest.raises(ValueError):
            split_frames(invalid)


def test_benchmark_comparison() -> None:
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


@pytest.mark.skipif(not DEFAULT_RECORDING.exists(), reason="Checkout-only D-STAR recording")
def test_recorded_announcements() -> None:
    data = DEFAULT_RECORDING.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "0ed9c1317e4e222597d28f293bed91c43b529aefae75dbb2385d69521209a569"
    )
    frames = split_frames(data)
    assert len(frames) == 2444
    decoder = Ambe2400Decoder(seed=52)
    for frame in frames[:128]:
        result = decoder.decode_dstar_bytes(frame)
        assert not result.status
        assert len(result.samples) == 160
