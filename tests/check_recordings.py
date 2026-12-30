"""Optional integration checks for locally supplied radio captures."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from benchmark_reception import analyze
from benchmark_recordings import extract_dmr


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("dmr_1_48000.raw", "82eae06e4d63dacd6cc951109dca2e12b0f22f4ec6eaede7e25fc203848aa026"),
        ("dmr_2_48000.raw", "034226e1bd883d29b22f8a220bd29e3c315d82ff22fb8160ab78cb4ed0e816ba"),
    ],
)
def test_optional_dmr_extraction(name: str, digest: str) -> None:
    path = Path(__file__).resolve().parents[1] / ".recordings" / "radio" / name
    if not path.exists():
        pytest.skip("Optional DSD recording")
    frames = b"".join(extract_dmr(path.read_bytes()))
    assert hashlib.sha256(frames).hexdigest() == digest


@pytest.mark.parametrize(
    ("archive", "expected"),
    [
        ("recordings.zip", [(5, 12, 10, None), (13, 39, 34, None), (7, 25, 18, None)]),
        ("new-recordings-inc-baseband.zip", [(10, 23, 23, 491)]),
    ],
)
def test_optional_reception_failures(
    archive: str, expected: list[tuple[int, int, int, int | None]]
) -> None:
    path = Path(__file__).resolve().parents[1] / ".recordings" / "reception" / archive
    if not path.exists():
        pytest.skip("Optional SDRTrunk recording")
    assert [
        (row["bursts"], row["sync_diffs"], row["corrected_frames"], row.get("payload_diffs"))
        for row in analyze(path)
    ] == expected
