"""ECC lookup tables ported from mbelib-neo ecc_const.h and mbe_ecc_codebooks.h."""

from __future__ import annotations

import itertools

HAMMING_GENERATOR: tuple[int, ...] = (0x7F08, 0x78E4, 0x66D2, 0x55B1)

IMBE7100X4400_HAMMING_GENERATOR: tuple[int, ...] = (0x7AC8, 0x3D64, 0x1EB2, 0x7591)

GOLAY_GENERATOR: tuple[int, ...] = (
    0x63A,
    0x31D,
    0x7B4,
    0x3DA,
    0x1ED,
    0x6CC,
    0x366,
    0x1B3,
    0x6E3,
    0x54B,
    0x49F,
    0x475,
)


def _build_hamming_matrix(generator: tuple[int, ...]) -> tuple[int, ...]:
    """Derive the 16-entry Hamming(15,11) syndrome -> single-bit error mask LUT."""
    table = [0] * 16
    for pos in range(15):
        syndrome = 0
        for row_idx, gen in enumerate(generator):
            if (gen >> pos) & 1:
                syndrome |= 1 << (3 - row_idx)
        table[syndrome] = 1 << pos
    return tuple(table)


def _build_golay_matrix(generator: tuple[int, ...]) -> tuple[int, ...]:
    """Derive the 2048-entry Golay(23,12) syndrome -> data-error lookup table.

    Because Golay(23,12) is a perfect code, every 11-bit syndrome uniquely maps
    to one 23-bit error pattern of Hamming weight <= 3:
    C(23,0) + C(23,1) + C(23,2) + C(23,3) = 2048.
    Only the 12-bit data portion (error >> 11) is stored.
    """
    syndrome_bits = tuple(1 << i for i in range(11)) + tuple(reversed(generator))
    table = [0] * (1 << 11)
    for weight in range(1, 4):
        for positions in itertools.combinations(range(23), weight):
            syndrome = 0
            error = 0
            for pos in positions:
                syndrome ^= syndrome_bits[pos]
                error |= 1 << pos
            table[syndrome] = error >> 11
    return tuple(table)


def _build_hamming_codebook(generator: tuple[int, ...]) -> tuple[int, ...]:
    """Build all 2048 valid 15-bit Hamming(15,11) codewords (data in bits 4..14)."""
    words: list[int] = []
    for data in range(1 << 11):
        word = data << 4
        parity = 0
        for row_idx, gen in enumerate(generator):
            if (word & gen).bit_count() & 1:
                parity |= 1 << (3 - row_idx)
        words.append(word | parity)
    return tuple(words)


def _build_golay2312_codebook(generator: tuple[int, ...]) -> tuple[int, ...]:
    """Build all 4096 valid 23-bit Golay(23,12) codewords (data in bits 11..22)."""
    rev_gen = tuple(reversed(generator))
    words: list[int] = []
    for data in range(1 << 12):
        parity = 0
        for bit_idx in range(12):
            if (data >> bit_idx) & 1:
                parity ^= rev_gen[bit_idx]
        words.append((data << 11) | parity)
    return tuple(words)


def _build_golay2412_codebook(golay2312_words: tuple[int, ...]) -> tuple[int, ...]:
    """Build all 4096 valid 24-bit extended Golay(24,12) codewords.

    Bit 0 is the overall even-parity bit; bits 1..23 are the Golay(23,12) word.
    """
    return tuple(((w << 1) | (w.bit_count() & 1)) for w in golay2312_words)


HAMMING_MATRIX: tuple[int, ...] = _build_hamming_matrix(HAMMING_GENERATOR)
IMBE7100X4400_HAMMING_MATRIX: tuple[int, ...] = _build_hamming_matrix(
    IMBE7100X4400_HAMMING_GENERATOR
)
GOLAY_MATRIX: tuple[int, ...] = _build_golay_matrix(GOLAY_GENERATOR)

# Standard Hamming uses bits 2, 4–6 and 8–14 as the index for breaking ties.
HAMMING_CODEBOOK: tuple[int, ...] = tuple(
    sorted(_build_hamming_codebook(HAMMING_GENERATOR), key=lambda word: word & 0x7F74)
)
IMBE7100X4400_HAMMING_CODEBOOK: tuple[int, ...] = _build_hamming_codebook(
    IMBE7100X4400_HAMMING_GENERATOR
)
GOLAY2312_CODEBOOK: tuple[int, ...] = _build_golay2312_codebook(GOLAY_GENERATOR)
GOLAY2412_CODEBOOK: tuple[int, ...] = _build_golay2412_codebook(GOLAY2312_CODEBOOK)
