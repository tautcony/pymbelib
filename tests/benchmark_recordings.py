"""Replay DMRGateway, P25Gateway and DSD sample recordings. See tests/data/README.md."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from collections.abc import Iterator, Sequence
import hashlib
from pathlib import Path
from statistics import mean
import struct
import sys
from time import perf_counter

from pymbelib import (
    Ambe2450Decoder,
    DecodedDataFloat,
    DecodedFrameFloat,
    Imbe7200x4400Decoder,
    pack_ambe3600x2450_frame,
)

# The demodulator assumes the timing and polarity of these two specific captures.
_DSD_CAPTURES = {
    "07e0a88c207b68e048a8b8ac9b949c189ea6830fcdbc1a4c632a9a327a83bfcd",
    "58ba0a40377559a282e1c0ecccbec1ec6f6ddac53840976cbcf6d6c2be8f681f",
}
_MS_VOICE = b"133313311131311113313331"
_MS_DATA = b"311131133313133331131113"


def extract_dmr(raw: bytes) -> Iterator[bytes]:
    """Recover MS voice bursts from the two 48 kHz DSD discriminator recordings."""
    if hashlib.sha256(raw).hexdigest() not in _DSD_CAPTURES:
        raise ValueError("Expected a documented DSD DMR capture")
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()

    # At 4800 symbols/s several sampling phases can match the same sync word.
    hits = []
    for phase in range(10):
        signs = bytes(49 if v >= 0 else 51 for v in samples[phase::10])
        for pattern in (_MS_VOICE, _MS_DATA):
            j = signs.find(pattern)
            while j >= 0:
                hits.append((10 * j + phase, pattern))
                j = signs.find(pattern, j + 1)

    groups: list[list[tuple[int, bytes]]] = []
    for pos, pattern in sorted(hits):
        if not groups or pos - groups[-1][-1][0] > 10:
            groups.append([])
        groups[-1].append((pos, pattern))

    def fit(pos: int) -> tuple[float, int, float, float]:
        sync = samples[pos : pos + 240 : 10]
        high = mean(v for v in sync if v > 0)
        low = mean(v for v in sync if v < 0)
        residual = sum((v - (high if v > 0 else low)) ** 2 for v in sync)
        return residual, pos, (high + low) / 2, (high - low) / 3

    for index, group in enumerate(groups):
        if group[0][1] != _MS_VOICE:
            continue
        _, start, center, threshold = min(fit(i) for i, _ in group)
        # One superframe has six bursts spaced 60 ms apart on the same slot.
        for pos in range(start, start + 6 * 2880, 2880):
            if index + 1 < len(groups) and pos >= groups[index + 1][0][0] - 10:
                break
            if pos < 540 or pos + 780 > len(samples):
                break
            symbols = samples[pos - 540 : pos : 10] + samples[pos + 240 : pos + 780 : 10]
            for n in range(0, 108, 36):
                word = 0
                for v in symbols[n : n + 36]:
                    dibit = 2 * int(v < center) + int(abs(v - center) > threshold)
                    word = (word << 2) | dibit
                yield word.to_bytes(9, "big")


def unpack_dmr(frame: bytes) -> list[list[int]]:
    """Undo the four-way DMR interleave and reverse each MBE row."""
    if len(frame) != 9:
        raise ValueError("Expected a 9-byte DMR voice frame")
    bits = f"{int.from_bytes(frame, 'big'):072b}"
    stream = [int(bit) for i in range(4) for bit in bits[i::4]]
    return [
        stream[:24][::-1],
        stream[24:47][::-1] + [0],
        stream[47:58][::-1] + [0] * 13,
        stream[58:][::-1] + [0] * 10,
    ]


def replay(path: Path) -> None:
    raw = path.read_bytes()
    if path.suffix == ".raw":
        raw = b"".join(extract_dmr(raw))
    elif path.suffix not in (".imbe", ".ambe"):
        raise ValueError(f"Unsupported recording: {path}")
    p25 = path.suffix == ".imbe"
    width = 11 if p25 else 9
    if not raw or len(raw) % width:
        raise ValueError(f"Expected complete {width}-byte frames in {path}")

    chunks = [raw[i : i + width] for i in range(0, len(raw), width)]
    outputs: Sequence[DecodedFrameFloat | DecodedDataFloat]
    if p25:
        payloads = [[int(bit) for bit in f"{int.from_bytes(b, 'big'):088b}"] for b in chunks]
        decode_data = Imbe7200x4400Decoder(seed=52).decode_data_f
        start = perf_counter()
        outputs = [decode_data(bits) for bits in payloads]
        elapsed = perf_counter() - start
    else:
        frames = [unpack_dmr(b) for b in chunks]
        decode_frame = Ambe2450Decoder(seed=52).decode_frame_f
        start = perf_counter()
        decoded_frames = [decode_frame(frame) for frame in frames]
        outputs = decoded_frames
        elapsed = perf_counter() - start
        if path.suffix == ".ambe" and any(
            pack_ambe3600x2450_frame(out.bits) != frame
            for out, frame in zip(decoded_frames, frames, strict=True)
        ):
            raise ValueError(f"Expected clean DMRGateway frames in {path}")

    digest = hashlib.sha256()
    for out in outputs:
        digest.update(struct.pack("<160d", *out.samples))
        digest.update(str(out[1:]).encode())
    statuses = Counter(out.status or "ok" for out in outputs)
    print(
        path,
        len(outputs),
        f"{elapsed:.4f}s",
        f"{len(outputs) / elapsed:.1f} fps",
        dict(statuses),
        digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        replay(path)
