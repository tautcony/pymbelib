"""Time hard and soft ECC for clean words, single/multi errors, and erasures."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
import json
from pathlib import Path
import platform
from statistics import median
from timeit import Timer
from typing import Any

from pymbelib import ecc


def _make_case(original: list[int], case: str) -> tuple[list[int], list[ecc.SoftBit]]:
    bits = original.copy()
    if case == "clean":
        return bits, ecc.soft_bits_from_hard(bits)
    if case == "single_error":
        bits[-1] ^= 1
        weighted = ecc.soft_bits_from_hard(bits)
        weighted[-1] = ecc.soft_bit_from_hard(bits[-1], 32)
        return bits, weighted
    if case == "multi_error":
        bits[-1] ^= 1
        bits[-2] ^= 1
        weighted = ecc.soft_bits_from_hard(bits)
        weighted[-1] = ecc.soft_bit_from_hard(bits[-1], 32)
        weighted[-2] = ecc.soft_bit_from_hard(bits[-2], 32)
        return bits, weighted
    if case == "erasure":
        bits[-1] ^= 1
        bits[-2] ^= 1
        weighted = ecc.soft_bits_from_hard(bits)
        weighted[-1] = ecc.soft_bit_from_hard(bits[-1], 0)
        weighted[-2] = ecc.soft_bit_from_hard(bits[-2], 0)
        return bits, weighted
    raise ValueError(f"Unknown ECC case: {case}")


def benchmark(
    encode: Callable[[list[int]], list[int]],
    hard: Callable[[list[int]], tuple[list[int], int] | tuple[list[int], int, bool]],
    soft: Callable[[list[ecc.SoftBit]], tuple[list[int], int]],
    width: int,
    rounds: int,
    words: int,
) -> list[dict[str, Any]]:
    original = encode([i % 2 for i in range(width)])
    rows: list[dict[str, Any]] = []
    for case in ("clean", "single_error", "multi_error", "erasure"):
        bits, weighted = _make_case(original, case)
        soft_recovered = soft(weighted)[0] == original
        hard_recovered = hard(bits)[0] == original
        if case in ("clean", "single_error") and (not hard_recovered or not soft_recovered):
            raise ValueError(f"Failed to recover {hard.__name__} {case} codeword")
        hard_us = median(Timer(partial(hard, bits)).repeat(rounds, words)) * 1e6 / words
        soft_us = median(Timer(partial(soft, weighted)).repeat(rounds, words)) * 1e6 / words
        print(f"{hard.__name__:28} {case:12} {hard_us:10.2f} {soft_us:10.2f}")
        rows.append(
            dict(
                code=hard.__name__,
                case=case,
                hard_us=hard_us,
                soft_us=soft_us,
                hard_recovered=hard_recovered,
                soft_recovered=soft_recovered,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--words", type=int, default=200)
    parser.add_argument("--json", type=Path, help="write raw timings and environment details")
    args = parser.parse_args()
    if min(args.rounds, args.words) < 1:
        parser.error("rounds and words must be positive")
    print("code                         case            hard_us    soft_us")
    rows: list[dict[str, Any]] = []
    rows.extend(
        benchmark(
            ecc.golay2312_encode, ecc.golay2312, ecc.golay2312_soft, 12, args.rounds, args.words
        )
    )
    rows.extend(
        benchmark(
            ecc.golay2412_encode, ecc.golay2412, ecc.golay2412_soft, 12, args.rounds, args.words
        )
    )
    rows.extend(
        benchmark(
            ecc.hamming1511_encode,
            ecc.hamming1511,
            ecc.hamming1511_soft,
            11,
            args.rounds,
            args.words,
        )
    )
    rows.extend(
        benchmark(
            ecc.imbe7100x4400_hamming1511_encode,
            ecc.imbe7100x4400_hamming1511,
            ecc.imbe7100x4400_hamming1511_soft,
            11,
            args.rounds,
            args.words,
        )
    )
    if args.json:
        report = dict(
            schema=2,
            python=platform.python_version(),
            platform=platform.platform(),
            rounds=args.rounds,
            words=args.words,
            results=rows,
        )
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
