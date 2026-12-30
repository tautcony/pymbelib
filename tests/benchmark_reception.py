"""Compare real SDRTrunk DMR receiver bitstreams with a simultaneous I/Q recording."""

from __future__ import annotations

import argparse
from array import array
import cmath
from collections import Counter
from collections.abc import Iterator
import hashlib
import io
import math
from pathlib import Path
import sys
import wave
from zipfile import ZipFile

from benchmark_recordings import unpack_dmr
from pymbelib import Ambe2450Decoder, pack_ambe3600x2450_frame

_ARCHIVES = {
    "5b55f71380b28d54b029da048b1419e1ab4ada42d8cabce26d0cb85798729d03": False,
    "ccb49a9a2efad489b719844bf2b050b3a43ec00e023321a111dab75bbfab3d18": True,
}
_MS_VOICE = 0x7F7D5DD57DFD


def voice_bursts(data: bytes) -> Iterator[tuple[int, int, bytes]]:
    """Keep complete bursts around mobile voice sync, allowing six wrong sync bits."""
    bits = "".join(f"{byte:08b}" for byte in data)
    for pos in range(108, len(bits) - 155, 2):
        errors = (int(bits[pos : pos + 48], 2) ^ _MS_VOICE).bit_count()
        if errors <= 6:
            payload = bits[pos - 108 : pos] + bits[pos + 48 : pos + 156]
            yield pos, errors, int(payload, 2).to_bytes(27, "big")


def reference_bursts(wav: bytes) -> list[bytes]:
    """Independently slice the first burst of each superframe in the pinned 50 kHz capture."""
    with wave.open(io.BytesIO(wav)) as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (50000, 2, 2):
            raise ValueError("Expected 50 kHz signed 16-bit stereo I/Q")
        samples = array("h", src.readframes(src.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    iq = [complex(i, q) for i, q in zip(samples[::2], samples[1::2], strict=True)]
    decoder = Ambe2450Decoder(seed=52)
    bursts = []
    for index in range(17):
        # Measured first sync centre, 360 ms per superframe, 4800 symbols/s.
        center = 71914 + 18000 * index
        word = 0
        for symbol in range(-54, 78):
            i = center + round(symbol * 50000 / 4800)
            deviation = cmath.phase(iq[i + 3] * iq[i - 3].conjugate()) * 50000 / (6 * math.tau)
            dibit = 2 * int(deviation < 0) + int(abs(deviation) > 1296)
            word = (word << 2) | dibit
        if (word >> 108) & ((1 << 48) - 1) != _MS_VOICE:
            raise ValueError(f"Unexpected I/Q sync at superframe {index}")
        payload = ((word >> 156) << 108 | (word & ((1 << 108) - 1))).to_bytes(27, "big")
        for start in range(0, 27, 9):
            frame = unpack_dmr(payload[start : start + 9])
            if pack_ambe3600x2450_frame(decoder.decode_frame(frame).bits) != frame:
                raise ValueError(f"I/Q reference fails FEC at superframe {index}")
        bursts.append(payload)
    return bursts


def analyze(path: Path) -> Iterator[dict[str, int | str]]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in _ARCHIVES:
        raise ValueError("Expected a documented SDRTrunk issue 1746 archive")
    with ZipFile(io.BytesIO(raw)) as archive:
        reference = None
        if _ARCHIVES[digest]:
            wav = next(name for name in archive.namelist() if name.endswith(".wav"))
            reference = reference_bursts(archive.read(wav))
        for name in archive.namelist():
            if not name.endswith(".bits"):
                continue
            stats: Counter[str] = Counter()
            for pos, errors, payload in voice_bursts(archive.read(name)):
                stats["bursts"] += 1
                stats["sync_diffs"] += errors
                if reference is not None:
                    # The receiver clock slips. Align by observed sync spacing and
                    # verify the match independently against every reference burst.
                    index = round((pos - 14064) / 3504)
                    distances = [
                        (int.from_bytes(payload, "big") ^ int.from_bytes(b, "big")).bit_count()
                        for b in reference
                    ]
                    if (
                        not 0 <= index < len(reference)
                        or distances[index] != min(distances)
                        or distances.count(min(distances)) != 1
                    ):
                        raise ValueError(f"Ambiguous alignment at bit {pos}")
                    stats["payload_diffs"] += distances[index]
                # Only burst A has voice sync. Do not carry state across missing B-F.
                decoder = Ambe2450Decoder(seed=52)
                for start in range(0, 27, 9):
                    result = decoder.decode_frame(unpack_dmr(payload[start : start + 9]))
                    stats["frames"] += 1
                    stats["corrected_frames"] += int(result.total_errors > 0)
                    stats["data_corrections"] += result.total_errors
            yield {"file": name, **stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    for path in parser.parse_args().archives:
        for row in analyze(path):
            print(row)
