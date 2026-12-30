"""Replay generated or recorded D-STAR frames and measure per-frame latency."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
from typing import Any

from pymbelib import Ambe2400Decoder, pack_ambe3600x2400_frame, pack_dstar_bytes
from pymbelib.ambe.dstar import DSTAR_FRAME_BYTES


def generate_dstar_stream() -> bytes:
    """Sweep all voice pitch indices in both directions, pausing at each turn."""
    stream = bytearray()
    for i in range(2500):
        sweep, pitch = divmod(i, 125)
        if pitch == 124:
            bits = [0] * 49  # Null frame.
        else:
            if sweep % 2:
                pitch = 123 - pitch
            # Stable gain, voicing and spectral variation independent of the decoder RNG.
            word = hashlib.sha256(f"dstar-{i}".encode()).digest()
            bits = [int(b) for b in f"{int.from_bytes(word[:7], 'big'):056b}"[:49]]
        bits[:6] = [int(b) for b in f"{pitch >> 1:06b}"]
        bits[48] = pitch & 1
        bits[24] = 0  # Reserved for C1 parity.
        stream.extend(pack_dstar_bytes(pack_ambe3600x2400_frame(bits)))
    return bytes(stream)


def split_frames(data: bytes) -> list[bytes]:
    size = DSTAR_FRAME_BYTES
    if data.startswith(b"AMBE") and len(data) % size == 4:
        data = data[4:]
    if not data or len(data) % size:
        raise ValueError("Expected complete 9-byte D-STAR frames with optional AMBE header")
    return [data[i : i + size] for i in range(0, len(data), size)]


def replay(
    frames: list[bytes],
    drop_every: int,
    *,
    phase_correction: bool = True,
    seed: int = 52,
) -> dict[str, Any]:
    decoder = Ambe2400Decoder(seed=seed, phase_correction=phase_correction)
    durations: list[float] = []
    statuses: Counter[str] = Counter()
    for i, frame in enumerate(frames):
        start = perf_counter_ns()
        if drop_every and i % drop_every >= drop_every - 4:
            status = decoder.decode_data([0] * 49, errs=4, errs2=4).status
        else:
            status = decoder.decode_dstar_bytes(frame).status
        durations.append((perf_counter_ns() - start) / 1e6)
        statuses[status or "ok"] += 1
    durations.sort()
    p95 = durations[ceil(len(frames) * 0.95) - 1]
    fps = len(frames) * 1000 / sum(durations)
    med = median(durations)
    print(
        f"{len(frames)} frames, {fps:.1f} fps, "
        f"median {med:.3f} ms, p95 {p95:.3f} ms, "
        f"max {durations[-1]:.3f} ms, over 20 ms: {sum(t > 20 for t in durations)}"
    )
    print(dict(statuses))
    return dict(
        frames=len(frames),
        drop_every=drop_every,
        phase_correction=phase_correction,
        seed=seed,
        fps=fps,
        median_ms=med,
        p95_ms=p95,
        max_ms=durations[-1],
        over_20ms=sum(t > 20 for t in durations),
        statuses=dict(sorted(statuses.items())),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="?", help="optional local AMBE file")
    parser.add_argument(
        "--drop-every",
        type=int,
        default=0,
        help="replace last four frames of each N-frame block with erasures",
    )
    parser.add_argument(
        "--no-phase-correction",
        action="store_true",
        help="disable voiced phase regeneration blending",
    )
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--json", type=Path, help="write replay stats as JSON")
    args = parser.parse_args()
    if args.drop_every and args.drop_every < 5:
        parser.error("drop interval must be at least 5")
    raw = args.recording.read_bytes() if args.recording else generate_dstar_stream()
    frames = split_frames(raw)
    stats = replay(
        frames,
        args.drop_every,
        phase_correction=not args.no_phase_correction,
        seed=args.seed,
    )
    if args.json:
        report = dict(
            python=platform.python_version(),
            platform=platform.platform(),
            recording_sha256=hashlib.sha256(raw).hexdigest(),
            **stats,
        )
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
