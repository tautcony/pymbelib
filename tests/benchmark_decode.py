"""Benchmark steady-state decoding of deterministic synthetic speech frames."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
from typing import TypeVar

from pymbelib import (
    Ambe2400Decoder,
    Ambe2450Decoder,
    Imbe7100x4400Decoder,
    Imbe7200x4400Decoder,
    pack_ambe3600x2400_frame,
    pack_ambe3600x2450_frame,
    pack_imbe7100x4400_frame,
    pack_imbe7200x4400_frame,
    soft_bits_from_hard,
)
from pymbelib.core.common import BaseMbeDecoder, DecodedData, DecodedFrame

T = TypeVar("T")


@dataclass(frozen=True)
class Codec:
    decoder: type[BaseMbeDecoder]
    pack: Callable[[list[int]], list[list[int]]]
    width: int
    payloads: tuple[int, ...]


# Four voice frames per codec spanning low to high harmonic counts.
CODECS = {
    "ambe2400": Codec(
        Ambe2400Decoder,
        pack_ambe3600x2400_frame,
        49,
        (0x33BD1FE832C9, 0xCAFC473B99C1, 0x15D3B3BFDF4E2, 0x1D4059F58D106),
    ),
    "ambe2450": Codec(
        Ambe2450Decoder,
        pack_ambe3600x2450_frame,
        49,
        (0x46F2B64002, 0xCAFC473B99C1, 0x165EAA4D4FA3E, 0x1AB1BD21EE9DE),
    ),
    "imbe7100": Codec(
        Imbe7100x4400Decoder,
        pack_imbe7100x4400_frame,
        88,
        (
            0x83CB85E46BBB4FBDA2BF5D,
            0xAD153657E239DCCE0C4FBC,
            0xB27B8F5AD2542F5B845062,
            0xDEA83482A42A0365C5FCED,
        ),
    ),
    "imbe7200": Codec(
        Imbe7200x4400Decoder,
        pack_imbe7200x4400_frame,
        88,
        (
            0x148344425BFD6E171CB5D4,
            0x3B3BFDF4E24F72A156EFE7,
            0x83CB85E46BBB4FBDA2BF5D,
            0xB27B8F5AD2542F5B845062,
        ),
    ),
}


def measure(codec: Codec, path: str, enabled: bool, cycles: int) -> float:
    decoder = codec.decoder(seed=52, phase_correction=enabled)
    data = [[int(b) for b in f"{value:0{codec.width}b}"] for value in codec.payloads]
    if path == "data":
        return time_stream(decoder.decode_data, data, cycles)
    frames = [codec.pack(bits) for bits in data]
    if path == "hard":
        return time_stream(decoder.decode_frame, frames, cycles)
    soft = [[soft_bits_from_hard(row, 255) for row in frame] for frame in frames]
    return time_stream(decoder.decode_soft_frame, soft, cycles)


def time_stream(
    decode: Callable[[T], DecodedData | DecodedFrame], frames: list[T], cycles: int
) -> float:
    for i, frame in enumerate(frames):
        result = decode(frame)
        if result.status or len(result.samples) != 160 or not any(result.samples):
            raise ValueError(f"Unexpected warmup output for {decode} frame {i}: {result.status!r}")
    start = perf_counter_ns()
    for _ in range(cycles):
        for frame in frames:
            decode(frame)
    return (perf_counter_ns() - start) / (cycles * len(frames) * 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=CODECS)
    parser.add_argument("--cycles", type=int, default=10, help="four-frame cycles per round")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json", type=Path, help="write raw timings and environment details")
    args = parser.parse_args()
    if min(args.cycles, args.rounds) < 1:
        parser.error("cycles and rounds must be positive")

    rows = []
    print("codec     input phase   us/frame   frames/s   realtime")
    for name, codec in CODECS.items():
        if args.codec and args.codec != name:
            continue
        for path in ("data", "hard", "soft"):
            timings: dict[bool, list[float]] = {True: [], False: []}
            for r in range(args.rounds):
                for enabled in (True, False) if r % 2 == 0 else (False, True):
                    timings[enabled].append(measure(codec, path, enabled, args.cycles))
            for enabled, times in timings.items():
                us = median(times)
                fps = 1_000_000 / us
                phase = "on" if enabled else "off"
                print(f"{name:9} {path:5} {phase:5} {us:9.1f} {fps:10.1f} {fps / 50:9.2f}x")
                rows.append(
                    dict(
                        codec=name,
                        input=path,
                        phase_correction=enabled,
                        us_per_frame=times,
                        median_us=us,
                        fps=fps,
                        realtime=fps / 50,
                    )
                )
    if args.json:
        report = dict(
            python=platform.python_version(),
            platform=platform.platform(),
            rounds=args.rounds,
            frames_per_round=args.cycles * 4,
            results=rows,
        )
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
