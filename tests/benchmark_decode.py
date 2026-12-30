"""Benchmark steady-state decoding of deterministic clean and noisy speech frames."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns
from typing import Any, TypeVar

import pymbelib
from pymbelib import (
    Ambe2400Decoder,
    Ambe2450Decoder,
    Imbe7100x4400Decoder,
    Imbe7200x4400Decoder,
    pack_ambe3600x2400_frame,
    pack_ambe3600x2450_frame,
    pack_imbe7100x4400_frame,
    pack_imbe7200x4400_frame,
    soft_bit_from_hard,
    soft_bits_from_hard,
)
from pymbelib.core.common import BaseMbeDecoder, DecodedData, DecodedFrame
from pymbelib.ecc import SoftBit

T = TypeVar("T")

SCHEMA_VERSION = 2
DEFAULT_SEED = 52
DEFAULT_UVQUALITY = 3
NOISY_SCENARIOS = (
    "soft_single_error",
    "soft_multi_error",
    "soft_low_confidence",
    "soft_erasure",
    "soft_burst_recovery",
    "repeat_mute",
)
LOW_CONF_WEIGHTS = (
    40,
    96,
    180,
    64,
    210,
    128,
    52,
    240,
    88,
    160,
    72,
    200,
    48,
    144,
    224,
    60,
    192,
    112,
    80,
    232,
    104,
    176,
    36,
    152,
)


@dataclass(frozen=True)
class Codec:
    decoder: type[BaseMbeDecoder]
    pack: Callable[[list[int]], list[list[int]]]
    width: int
    payloads: tuple[int, ...]
    c0_error_positions: tuple[int, int]


# Four voice frames per codec spanning low to high harmonic counts.
CODECS = {
    "ambe2400": Codec(
        Ambe2400Decoder,
        pack_ambe3600x2400_frame,
        49,
        (0x33BD1FE832C9, 0xCAFC473B99C1, 0x15D3B3BFDF4E2, 0x1D4059F58D106),
        (23, 22),
    ),
    "ambe2450": Codec(
        Ambe2450Decoder,
        pack_ambe3600x2450_frame,
        49,
        (0x46F2B64002, 0xCAFC473B99C1, 0x165EAA4D4FA3E, 0x1AB1BD21EE9DE),
        (23, 22),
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
        (18, 17),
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
        (22, 21),
    ),
}


@dataclass(frozen=True)
class WarmupStats:
    status_counts: dict[str, int]
    c0_errors: int
    total_errors: int
    recovery_frames: list[int]


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _payload_bits(codec: Codec) -> list[list[int]]:
    return [[int(b) for b in f"{value:0{codec.width}b}"] for value in codec.payloads]


def _copy_soft(frame: Sequence[Sequence[SoftBit]]) -> list[list[SoftBit]]:
    return [list(row) for row in frame]


def _inject_c0_errors(
    frame: Sequence[Sequence[SoftBit]], positions: Sequence[int], reliability: int
) -> list[list[SoftBit]]:
    out = _copy_soft(frame)
    row = out[0]
    for pos in positions:
        if not 0 <= pos < len(row):
            raise ValueError(f"Error position {pos} out of range for C0 length {len(row)}")
        row[pos] = soft_bit_from_hard(row[pos].bit ^ 1, reliability)
    return out


def _apply_low_confidence(frame: Sequence[Sequence[SoftBit]], flip_pos: int) -> list[list[SoftBit]]:
    out: list[list[SoftBit]] = []
    for r_idx, row in enumerate(frame):
        new_row = []
        for b_idx, sb in enumerate(row):
            weight = LOW_CONF_WEIGHTS[(r_idx * 7 + b_idx) % len(LOW_CONF_WEIGHTS)]
            bit = sb.bit ^ 1 if r_idx == 0 and b_idx == flip_pos else sb.bit
            new_row.append(soft_bit_from_hard(bit, weight))
        out.append(new_row)
    return out


def _digest_frames(frames: Sequence[Any]) -> str:
    hasher = hashlib.sha256()
    for item in frames:
        if isinstance(item, tuple):
            bits, errs, errs2 = item
            hasher.update(bytes(bits))
            hasher.update(f":{errs}:{errs2};".encode())
        elif item and isinstance(item[0], list) and item[0] and isinstance(item[0][0], SoftBit):
            for row in item:
                for sb in row:
                    hasher.update(bytes((sb.bit, sb.reliability)))
            hasher.update(b";")
        elif item and isinstance(item[0], list):
            for row in item:
                hasher.update(bytes(row))
            hasher.update(b";")
        else:
            hasher.update(bytes(item))
            hasher.update(b";")
    return hasher.hexdigest()


def build_scenario_inputs(codec: Codec, scenario: str) -> tuple[str, list[Any], dict[str, Any]]:
    data = _payload_bits(codec)
    pos0, pos1 = codec.c0_error_positions
    meta: dict[str, Any] = {}
    if scenario == "data":
        return "data", data, meta
    if scenario == "repeat_mute":
        # Four high-error frames triggering repeat/mute followed by two clean recovery frames.
        seq = [(bits, 4, 4) for bits in data] + [(data[0], 0, 0), (data[1], 0, 0)]
        meta["injection"] = {"errs": 4, "errs2": 4, "corrupted_frames": 4, "clean_recovery": 2}
        return "repeat_mute", seq, meta

    hard_frames = [codec.pack(bits) for bits in data]
    if scenario == "hard":
        return "hard", hard_frames, meta

    soft_clean = [[soft_bits_from_hard(row, 255) for row in frame] for frame in hard_frames]
    if scenario == "soft":
        return "soft", soft_clean, meta
    if scenario == "soft_single_error":
        meta["injection"] = {"positions": [pos0], "reliability": 32}
        return "soft", [_inject_c0_errors(f, (pos0,), 32) for f in soft_clean], meta
    if scenario == "soft_multi_error":
        meta["injection"] = {"positions": [pos0, pos1], "reliability": 32}
        return "soft", [_inject_c0_errors(f, (pos0, pos1), 32) for f in soft_clean], meta
    if scenario == "soft_low_confidence":
        meta["injection"] = {"flip_position": pos0, "weights": "LOW_CONF_WEIGHTS"}
        return "soft", [_apply_low_confidence(f, pos0) for f in soft_clean], meta
    if scenario == "soft_erasure":
        meta["injection"] = {"positions": [pos0, pos1], "reliability": 0}
        return "soft", [_inject_c0_errors(f, (pos0, pos1), 0) for f in soft_clean], meta
    if scenario == "soft_burst_recovery":
        # Four heavily corrupted frames followed by four clean recovery frames.
        # Erasures cost zero in AMBE. Use confident flips to exercise recovery.
        weight = 255 if codec.width == 49 else 0
        corrupted = [_inject_c0_errors(f, (pos0, pos1), weight) for f in soft_clean]
        meta["injection"] = {
            "positions": [pos0, pos1],
            "reliability": weight,
            "burst_frames": 4,
            "recovery_frames": 4,
        }
        return "soft", corrupted + soft_clean, meta
    raise ValueError(f"Unknown scenario: {scenario}")


def _validate_warmup(scenario: str, stats: WarmupStats, frame_count: int) -> None:
    if scenario in ("data", "hard", "soft"):
        if set(stats.status_counts.keys()) != {"ok"} or stats.total_errors != 0:
            raise ValueError(f"Unexpected clean warmup for {scenario}: {stats}")
    elif scenario in ("soft_single_error", "soft_low_confidence"):
        if stats.c0_errors < frame_count or stats.total_errors < frame_count:
            raise ValueError(f"Noise did not trigger expected errors for {scenario}: {stats}")
    elif scenario in ("soft_multi_error", "soft_erasure"):
        if stats.c0_errors < frame_count or stats.total_errors < frame_count:
            raise ValueError(
                f"Multi/erasure noise did not trigger expected errors for {scenario}: {stats}"
            )
    elif scenario == "soft_burst_recovery":
        if stats.total_errors == 0 or not stats.recovery_frames:
            raise ValueError(f"Burst recovery did not hit error+recovery path: {stats}")
    elif scenario == "repeat_mute":
        has_repeat_or_mute = any("R" in k or "M" in k for k in stats.status_counts)
        if not has_repeat_or_mute or not stats.recovery_frames:
            raise ValueError(f"Repeat/mute scenario did not hit repeat/mute+recovery: {stats}")


def measure(
    codec: Codec,
    scenario: str,
    enabled: bool,
    cycles: int,
    *,
    seed: int = DEFAULT_SEED,
    uvquality: int = DEFAULT_UVQUALITY,
) -> tuple[float, WarmupStats, str, int]:
    decoder = codec.decoder(uvquality=uvquality, seed=seed, phase_correction=enabled)
    input_kind, frames, _ = build_scenario_inputs(codec, scenario)
    digest = _digest_frames(frames)

    if input_kind == "data":
        us, stats = time_stream(decoder.decode_data, frames, cycles, scenario)
    elif input_kind == "hard":
        us, stats = time_stream(decoder.decode_frame, frames, cycles, scenario)
    elif input_kind == "soft":
        us, stats = time_stream(
            decoder.decode_soft_frame,
            frames,
            cycles,
            scenario,
            ambe_payloads=_payload_bits(codec) if codec.width == 49 else None,
        )
    elif input_kind == "repeat_mute":
        us, stats = time_repeat_mute(decoder.decode_data, frames, cycles, scenario)
    else:
        raise ValueError(f"Unknown input kind: {input_kind}")
    return us, stats, digest, len(frames)


def time_stream(
    decode: Callable[[T], DecodedData | DecodedFrame],
    frames: list[T],
    cycles: int,
    scenario: str = "data",
    *,
    ambe_payloads: list[list[int]] | None = None,
) -> tuple[float, WarmupStats]:
    status_counts: Counter[str] = Counter()
    c0_errors = 0
    total_errors = 0
    saw_error = False
    recovery_frames: list[int] = []
    zero_cost = ambe_payloads is not None and scenario in (
        "soft_single_error",
        "soft_multi_error",
        "soft_erasure",
    )
    for i, frame in enumerate(frames):
        result = decode(frame)
        if ambe_payloads is not None:
            # Compare both corrected words directly. D-STAR bit 24 is parity.
            expected = ambe_payloads[i % len(ambe_payloads)]
            if not isinstance(result, DecodedFrame) or result.bits[:24] != expected[:24]:
                raise ValueError(f"AMBE channel correction failed for {scenario}")
        if len(result.samples) != 160:
            raise ValueError(f"Unexpected sample length for {scenario} frame {i}")
        status = result.status or "ok"
        status_counts[status] += 1
        if isinstance(result, DecodedFrame):
            c0_errors += result.c0_errors
            total_errors += result.total_errors
            if result.total_errors > 0:
                saw_error = True
            elif saw_error and status == "ok":
                recovery_frames.append(i)
        if scenario in ("data", "hard", "soft") and not any(result.samples):
            raise ValueError(f"Unexpected silent warmup output for {scenario} frame {i}")

    stats = WarmupStats(
        status_counts=dict(status_counts),
        c0_errors=c0_errors,
        total_errors=total_errors,
        recovery_frames=recovery_frames,
    )
    if zero_cost:
        # A total weight of 0, 32 or 64 rounds to zero. Verify the flipped
        # C0 data bits were actually repaired in spite of that zero count.
        if stats.total_errors or stats.c0_errors or stats.status_counts != {"ok": len(frames)}:
            raise ValueError(f"Unexpected AMBE soft-decision verdict for {scenario}: {stats}")
    else:
        _validate_warmup(scenario, stats, len(frames))

    start = perf_counter_ns()
    for _ in range(cycles):
        for frame in frames:
            decode(frame)
    return (perf_counter_ns() - start) / (cycles * len(frames) * 1000), stats


def time_repeat_mute(
    decode: Callable[..., DecodedData],
    frames: list[tuple[list[int], int, int]],
    cycles: int,
    scenario: str,
) -> tuple[float, WarmupStats]:
    status_counts: Counter[str] = Counter()
    saw_flag = False
    recovery_frames: list[int] = []
    for i, (bits, errs, errs2) in enumerate(frames):
        result = decode(bits, errs=errs, errs2=errs2)
        if len(result.samples) != 160:
            raise ValueError(f"Unexpected sample length for {scenario} frame {i}")
        status = result.status or "ok"
        status_counts[status] += 1
        if "R" in status or "M" in status:
            saw_flag = True
        elif saw_flag and status == "ok":
            recovery_frames.append(i)

    stats = WarmupStats(
        status_counts=dict(status_counts),
        c0_errors=0,
        total_errors=0,
        recovery_frames=recovery_frames,
    )
    _validate_warmup(scenario, stats, len(frames))

    start = perf_counter_ns()
    for _ in range(cycles):
        for bits, errs, errs2 in frames:
            decode(bits, errs=errs, errs2=errs2)
    return (perf_counter_ns() - start) / (cycles * len(frames) * 1000), stats


def _all_scenarios(include_noisy: bool) -> list[str]:
    base = ["data", "hard", "soft"]
    return base + list(NOISY_SCENARIOS) if include_noisy else base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=CODECS)
    parser.add_argument(
        "--scenario",
        action="append",
        choices=["data", "hard", "soft", *NOISY_SCENARIOS],
        help="run only the specified scenario(s)",
    )
    parser.add_argument("--clean-only", action="store_true", help="skip noisy-channel scenarios")
    parser.add_argument("--cycles", type=int, default=10, help="input cycles per round")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--uvquality", type=int, default=DEFAULT_UVQUALITY)
    parser.add_argument("--json", type=Path, help="write raw timings and environment details")
    args = parser.parse_args()
    if min(args.cycles, args.rounds) < 1:
        parser.error("cycles and rounds must be positive")

    scenarios = args.scenario if args.scenario else _all_scenarios(not args.clean_only)
    rows: list[dict[str, Any]] = []
    print("codec     scenario             phase   us/frame   frames/s   realtime  errs")
    for name, codec in CODECS.items():
        if args.codec and args.codec != name:
            continue
        for scenario in scenarios:
            input_kind = (
                "data"
                if scenario == "data"
                else (
                    "repeat_mute"
                    if scenario == "repeat_mute"
                    else ("hard" if scenario == "hard" else "soft")
                )
            )
            timings: dict[bool, list[float]] = {True: [], False: []}
            last_stats: dict[bool, WarmupStats] = {}
            digest = ""
            seq_len = 0
            for r in range(args.rounds):
                for enabled in (True, False) if r % 2 == 0 else (False, True):
                    us, stats, digest, seq_len = measure(
                        codec,
                        scenario,
                        enabled,
                        args.cycles,
                        seed=args.seed,
                        uvquality=args.uvquality,
                    )
                    timings[enabled].append(us)
                    last_stats[enabled] = stats
            for enabled, times in timings.items():
                us = median(times)
                fps = 1_000_000 / us
                phase = "on" if enabled else "off"
                st = last_stats[enabled]
                print(
                    f"{name:9} {scenario:20} {phase:5} {us:9.1f} {fps:10.1f} "
                    f"{fps / 50:9.2f}x  c0={st.c0_errors}/tot={st.total_errors}"
                )
                rows.append(
                    dict(
                        codec=name,
                        input=input_kind,
                        scenario=scenario,
                        phase_correction=enabled,
                        seed=args.seed,
                        uvquality=args.uvquality,
                        input_digest=digest,
                        frames_per_cycle=seq_len,
                        frames_per_round=seq_len * args.cycles,
                        c0_errors=st.c0_errors,
                        total_errors=st.total_errors,
                        status_counts=st.status_counts,
                        recovery_frames=st.recovery_frames,
                        us_per_frame=times,
                        median_us=us,
                        fps=fps,
                        realtime=fps / 50,
                    )
                )
    if args.json:
        report = dict(
            schema=SCHEMA_VERSION,
            python=platform.python_version(),
            platform=platform.platform(),
            processor=platform.processor() or platform.machine(),
            commit=_git_commit(),
            module_file=str(Path(pymbelib.__file__).resolve()),
            seed=args.seed,
            uvquality=args.uvquality,
            rounds=args.rounds,
            cycles=args.cycles,
            frames_per_round=args.cycles * 4,
            results=rows,
        )
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
