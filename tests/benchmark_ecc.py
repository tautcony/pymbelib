"""Time hard and soft ECC for clean words and single data-bit errors."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from statistics import median
from timeit import Timer

from pymbelib import ecc


def benchmark(
    encode: Callable[[list[int]], list[int]],
    hard: Callable[[list[int]], tuple[list[int], int] | tuple[list[int], int, bool]],
    soft: Callable[[list[ecc.SoftBit]], tuple[list[int], int]],
    width: int,
    rounds: int,
    words: int,
) -> None:
    original = encode([i % 2 for i in range(width)])
    for errors in (0, 1):
        bits = original.copy()
        bits[-1] ^= errors
        weighted = ecc.soft_bits_from_hard(bits)
        if errors:
            weighted[-1] = ecc.soft_bit_from_hard(bits[-1], 32)
        if hard(bits)[0] != original or soft(weighted)[0] != original:
            raise ValueError(f"Failed to recover {hard.__name__} codeword")
        hard_us = median(Timer(partial(hard, bits)).repeat(rounds, words)) * 1e6 / words
        soft_us = median(Timer(partial(soft, weighted)).repeat(rounds, words)) * 1e6 / words
        print(f"{hard.__name__:28} {errors:6} {hard_us:10.2f} {soft_us:10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--words", type=int, default=200)
    args = parser.parse_args()
    if min(args.rounds, args.words) < 1:
        parser.error("rounds and words must be positive")
    print("code                         errors    hard_us    soft_us")
    benchmark(ecc.golay2312_encode, ecc.golay2312, ecc.golay2312_soft, 12, args.rounds, args.words)
    benchmark(ecc.golay2412_encode, ecc.golay2412, ecc.golay2412_soft, 12, args.rounds, args.words)
    benchmark(
        ecc.hamming1511_encode, ecc.hamming1511, ecc.hamming1511_soft, 11, args.rounds, args.words
    )
    benchmark(
        ecc.imbe7100x4400_hamming1511_encode,
        ecc.imbe7100x4400_hamming1511,
        ecc.imbe7100x4400_hamming1511_soft,
        11,
        args.rounds,
        args.words,
    )


if __name__ == "__main__":
    main()
