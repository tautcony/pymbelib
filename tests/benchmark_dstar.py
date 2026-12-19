"""Replay a D-STAR AMBE recording and measure per-frame latency."""

from __future__ import annotations

import argparse
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from pymbelib import Ambe2400Decoder
from pymbelib.ambe.dstar import DSTAR_FRAME_BYTES

DEFAULT_RECORDING = Path(__file__).with_name("data") / "en_GB.ambe"


def split_frames(data: bytes) -> list[bytes]:
    size = DSTAR_FRAME_BYTES
    if data.startswith(b"AMBE") and len(data) % size == 4:
        data = data[4:]
    if not data or len(data) % size:
        raise ValueError("Expected complete 9-byte D-STAR frames with optional AMBE header")
    return [data[i : i + size] for i in range(0, len(data), size)]


def replay(frames: list[bytes], drop_every: int) -> None:
    decoder = Ambe2400Decoder(seed=52)
    durations = []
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
    print(
        f"{len(frames)} frames, {len(frames) * 1000 / sum(durations):.1f} fps, "
        f"median {median(durations):.3f} ms, p95 {durations[ceil(len(frames) * 0.95) - 1]:.3f} ms, "
        f"max {durations[-1]:.3f} ms, over 20 ms: {sum(t > 20 for t in durations)}"
    )
    print(dict(statuses))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="?", default=DEFAULT_RECORDING)
    parser.add_argument(
        "--drop-every",
        type=int,
        default=0,
        help="replace last four frames of each N-frame block with erasures",
    )
    args = parser.parse_args()
    if args.drop_every and args.drop_every < 5:
        parser.error("drop interval must be at least 5")
    frames = split_frames(args.recording.read_bytes())
    replay(frames, args.drop_every)


if __name__ == "__main__":
    main()
