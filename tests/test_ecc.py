"""Tests for hard- and soft-decision ECC (Golay 23/12, Golay 24/12, Hamming 15/11)."""

from __future__ import annotations

import random

import pytest

from pymbelib.ecc import (
    SoftBit,
    check_golay_block,
    golay2312,
    golay2312_encode,
    golay2312_soft,
    golay2412,
    golay2412_encode,
    golay2412_soft,
    hamming1511,
    hamming1511_encode,
    hamming1511_soft,
    imbe7100x4400_hamming1511,
    imbe7100x4400_hamming1511_encode,
    imbe7100x4400_hamming1511_soft,
    soft_bit_from_hard,
    soft_bit_from_llr,
    soft_bits_from_hard,
    soft_bits_from_llr,
)
from pymbelib.ecc.const import (
    GOLAY2312_CODEBOOK,
    GOLAY2412_CODEBOOK,
    HAMMING_CODEBOOK,
    IMBE7100X4400_HAMMING_CODEBOOK,
)
from pymbelib.ecc.soft import (
    _GOLAY2312_MIN_DIST,
    _GOLAY2412_MIN_DIST,
    _HAMMING1511_MIN_DIST,
    _byte_costs,
    _soft_search,
)


def _reference_soft_search(
    received: int,
    hard_seed: int,
    bits: list[SoftBit],
    codebook: tuple[int, ...],
    width: int,
) -> int:
    """Rank every word by cost, hard-decision preference, masked changes and index."""
    weights = [sb.reliability for sb in bits[:width]]

    def _cost(cw: int) -> int:
        diff = received ^ cw
        total = 0
        for i in range(width):
            if diff & (1 << i):
                total += weights[i]
        return total

    mask = {15: 0x7FFF, 23: 0x7FF800, 24: 0xFFF000}[width]
    return min(
        codebook, key=lambda cw: (_cost(cw), cw != hard_seed, ((cw ^ received) & mask).bit_count())
    )


def test_hamming1511_corrects_every_single_bit_position() -> None:
    """Verify the fixed HAMMING_MATRIX corrects single-bit errors at all 15 positions."""
    data = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0]
    cw = hamming1511_encode(data)

    decoded, errs = hamming1511(cw)
    assert errs == 0
    assert decoded == cw

    for pos in range(15):
        corrupted = list(cw)
        corrupted[pos] ^= 1
        fixed, errs = hamming1511(corrupted)
        assert errs == 1
        assert fixed == cw, f"Failed to correct standard Hamming(15,11) bit {pos}"


def test_imbe7100_hamming1511_corrects_every_single_bit_position() -> None:
    """Verify IMBE7100X4400_HAMMING_MATRIX corrects single-bit errors at all 15 positions."""
    data = [0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
    cw = imbe7100x4400_hamming1511_encode(data)

    decoded, errs = imbe7100x4400_hamming1511(cw)
    assert errs == 0
    assert decoded == cw

    for pos in range(15):
        corrupted = list(cw)
        corrupted[pos] ^= 1
        fixed, errs = imbe7100x4400_hamming1511(corrupted)
        assert errs == 1
        assert fixed == cw, f"Failed to correct ProVoice Hamming(15,11) bit {pos}"


def test_golay2312_and_check_golay_block() -> None:
    data = [1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0]
    cw = golay2312_encode(data)

    out, errs = golay2312(cw)
    assert errs == 0
    assert out[11:23] == cw[11:23]

    corrupted = list(cw)
    for pos in (11, 15, 22):
        corrupted[pos] ^= 1
    out, errs = golay2312(corrupted)
    assert errs == 3
    assert out[11:23] == cw[11:23]

    block = sum((b & 1) << i for i, b in enumerate(corrupted))
    expected_data = sum((b & 1) << (11 - idx) for idx, b in enumerate(data))
    assert check_golay_block(block) == expected_data


def test_golay2412_detects_4bit_errors() -> None:
    data = [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
    cw = golay2412_encode(data)

    assert sum(cw) % 2 == 0
    out, data_errs, uncorrectable = golay2412(cw)
    assert data_errs == 0
    assert uncorrectable is False
    assert out[12:24] == cw[12:24]

    c3 = list(cw)
    for pos in (1, 12, 23):
        c3[pos] ^= 1
    out, data_errs, uncorrectable = golay2412(c3)
    assert data_errs == 2
    assert uncorrectable is False
    assert out[12:24] == cw[12:24]

    c4 = list(cw)
    for pos in (0, 1, 12, 23):
        c4[pos] ^= 1
    _, _, uncorrectable = golay2412(c4)
    assert uncorrectable is True


def test_soft_bit_helpers_and_validation() -> None:
    assert soft_bit_from_hard(1, 200) == SoftBit(1, 200)
    assert soft_bit_from_hard(0, 999) == SoftBit(0, 255)
    assert soft_bit_from_llr(0.0) == SoftBit(0, 0)
    assert soft_bit_from_llr(120.4) == SoftBit(1, 120)
    assert soft_bit_from_llr(-400.0) == SoftBit(0, 255)
    assert soft_bits_from_hard([0, 1], 100) == [SoftBit(0, 100), SoftBit(1, 100)]
    assert soft_bits_from_llr([-10.0, 0.0, 25.0]) == [
        SoftBit(0, 10),
        SoftBit(0, 0),
        SoftBit(1, 25),
    ]

    with pytest.raises(ValueError):
        SoftBit(2, 100)
    with pytest.raises(ValueError):
        SoftBit(0, 256)


def test_soft_ecc_recovers_beyond_hard_radius() -> None:
    h_data = [1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1]
    h_cw = hamming1511_encode(h_data)
    soft_h = soft_bits_from_hard(h_cw, reliability=255)
    soft_h[4] = SoftBit(h_cw[4] ^ 1, 5)
    soft_h[5] = SoftBit(h_cw[5] ^ 1, 5)
    fixed_h, diffs_h = hamming1511_soft(soft_h)
    assert fixed_h == h_cw
    assert diffs_h == 2

    p_cw = imbe7100x4400_hamming1511_encode(h_data)
    soft_p = soft_bits_from_hard(p_cw, reliability=255)
    soft_p[6] = SoftBit(p_cw[6] ^ 1, 2)
    soft_p[7] = SoftBit(p_cw[7] ^ 1, 2)
    fixed_p, diffs_p = imbe7100x4400_hamming1511_soft(soft_p)
    assert fixed_p == p_cw
    assert diffs_p == 2

    g_data = [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1]
    g24 = golay2412_encode(g_data)
    soft_g24 = soft_bits_from_hard(g24, reliability=255)
    for pos in (0, 5, 14, 22):
        soft_g24[pos] = SoftBit(g24[pos] ^ 1, 4)
    fixed_g24, diffs_g24 = golay2412_soft(soft_g24)
    assert fixed_g24 == g24
    assert diffs_g24 == 2

    g23 = golay2312_encode(g_data)
    soft_g23 = soft_bits_from_hard(g23, reliability=255)
    for pos in (2, 11, 15, 20):
        soft_g23[pos] = SoftBit(g23[pos] ^ 1, 3)
    fixed_g23, diffs_g23 = golay2312_soft(soft_g23)
    assert fixed_g23[11:23] == g23[11:23]
    assert diffs_g23 == 3


@pytest.mark.parametrize("width", [0, 7, 8])
def test_byte_costs_match_weighted_distance(width: int) -> None:
    weights = [0, 1, 255, 18, 49, 0, 100, 247][:width]
    for received in range(1 << width):
        assert _byte_costs(received, weights) == [
            sum(w for bit, w in enumerate(weights) if (received ^ candidate) & (1 << bit))
            for candidate in range(1 << width)
        ]


@pytest.mark.parametrize("width", [15, 23, 24])
def test_soft_search_tie_order(width: int) -> None:
    codebook = (1, 2, 1 << (width - 1))
    seed = codebook[-1]
    bits = soft_bits_from_hard([0] * width)
    assert _soft_search(0, seed, bits, codebook, width) == seed
    bits[0] = bits[1] = SoftBit(0, 0)
    assert _soft_search(0, seed, bits, codebook, width) == codebook[0]


@pytest.mark.parametrize(
    ("codebook", "width", "min_dist"),
    [
        (GOLAY2312_CODEBOOK, 23, _GOLAY2312_MIN_DIST),
        (GOLAY2412_CODEBOOK, 24, _GOLAY2412_MIN_DIST),
        (HAMMING_CODEBOOK, 15, _HAMMING1511_MIN_DIST),
        (IMBE7100X4400_HAMMING_CODEBOOK, 15, _HAMMING1511_MIN_DIST),
    ],
)
def test_codebook_min_distance_verified(
    codebook: tuple[int, ...], width: int, min_dist: int
) -> None:
    assert codebook[0] == 0
    assert min(cw.bit_count() for cw in codebook if cw != 0) == min_dist
    assert max(cw.bit_length() for cw in codebook) <= width


@pytest.mark.parametrize(
    ("codebook", "width", "min_dist"),
    [
        (GOLAY2312_CODEBOOK, 23, _GOLAY2312_MIN_DIST),
        (GOLAY2412_CODEBOOK, 24, _GOLAY2412_MIN_DIST),
        (HAMMING_CODEBOOK, 15, _HAMMING1511_MIN_DIST),
        (IMBE7100X4400_HAMMING_CODEBOOK, 15, _HAMMING1511_MIN_DIST),
    ],
)
def test_soft_search_matches_reference_random_and_edge_cases(
    codebook: tuple[int, ...], width: int, min_dist: int
) -> None:
    rng = random.Random(2026)
    seed_cw = codebook[17]
    # All-erasure and uniform single-bit flips across every position
    all_erased = [SoftBit((seed_cw >> i) & 1, 0) for i in range(width)]
    assert _soft_search(seed_cw, seed_cw, all_erased, codebook, width, min_dist) == seed_cw
    for pos in range(width):
        rec = seed_cw ^ (1 << pos)
        bits = [SoftBit((rec >> i) & 1, 255) for i in range(width)]
        bits[pos] = SoftBit((rec >> pos) & 1, 32)
        expected = _reference_soft_search(rec, seed_cw, bits, codebook, width)
        assert _soft_search(rec, seed_cw, bits, codebook, width, min_dist) == expected
        # Error bit erased
        bits[pos] = SoftBit((rec >> pos) & 1, 0)
        expected = _reference_soft_search(rec, seed_cw, bits, codebook, width)
        assert _soft_search(rec, seed_cw, bits, codebook, width, min_dist) == expected

    # 1,000 fixed-seed randomized cases spanning weights, flips, and seeds
    mask = (1 << width) - 1
    for _ in range(1000):
        hs = codebook[rng.randrange(len(codebook))]
        rec = (hs ^ (rng.getrandbits(width) & rng.getrandbits(width))) & mask
        mode = rng.randrange(4)
        if mode == 0:
            bits = [SoftBit((rec >> i) & 1, rng.randrange(0, 256)) for i in range(width)]
        elif mode == 1:
            # Uniform reliability
            rel = rng.choice((0, 1, 32, 128, 255))
            bits = [SoftBit((rec >> i) & 1, rel) for i in range(width)]
        elif mode == 2:
            # Heavy errors beyond hard correction radius with low confidence
            bits = [SoftBit((rec >> i) & 1, 200) for i in range(width)]
            for _ in range(rng.randint(1, 5)):
                p = rng.randrange(width)
                rec ^= 1 << p
                bits[p] = SoftBit((rec >> p) & 1, rng.randrange(0, 40))
        else:
            # Sparse zero weights
            bits = [
                SoftBit((rec >> i) & 1, 0 if rng.random() < 0.25 else rng.randrange(1, 256))
                for i in range(width)
            ]
        expected = _reference_soft_search(rec, hs, bits, codebook, width)
        actual = _soft_search(rec, hs, bits, codebook, width, min_dist)
        assert actual == expected


# Fixed tie cases were cross-checked against mbelib-neo v2.6.16.
def test_golay2312_soft_prefers_fewer_masked_changes() -> None:
    received = 0x4629BB
    weights = [255, 3, 255, 2, 2, 2, 0, 1, 1, 0, 0, 0, 255, 3, 2, 3, 2, 1, 0, 1, 255, 2, 2]
    bits = [SoftBit((received >> i) & 1, w) for i, w in enumerate(weights)]
    out, diffs = golay2312_soft(bits)
    assert sum(bit << i for i, bit in enumerate(out)) == 0x4269BB
    assert diffs == 2


def test_golay2412_soft_prefers_fewer_masked_changes() -> None:
    received = 0x16F448
    weights = [3, 3, 1, 1, 2, 0, 255, 255, 255, 3, 1, 0, 255, 1, 1, 2, 2, 0, 2, 3, 3, 2, 0, 2]
    bits = [SoftBit((received >> i) & 1, w) for i, w in enumerate(weights)]
    out, diffs = golay2412_soft(bits)
    assert sum(bit << i for i, bit in enumerate(out)) == 0x97DC48
    assert diffs == 3


def test_hamming1511_soft_prefers_fewer_masked_changes() -> None:
    received = 0x6C5B
    weights = [0, 1, 3, 255, 3, 3, 0, 0, 3, 255, 1, 3, 3, 255, 0]
    bits = [SoftBit((received >> i) & 1, w) for i, w in enumerate(weights)]
    out, diffs = hamming1511_soft(bits)
    assert sum(bit << i for i, bit in enumerate(out)) == 0x2CDB
    assert diffs == 2


def test_imbe7100x4400_hamming1511_soft_prefers_fewer_masked_changes() -> None:
    received = 0x739E
    weights = [2, 1, 0, 0, 255, 2, 0, 2, 0, 0, 0, 2, 3, 3, 0]
    bits = [SoftBit((received >> i) & 1, w) for i, w in enumerate(weights)]
    out, diffs = imbe7100x4400_hamming1511_soft(bits)
    assert sum(bit << i for i, bit in enumerate(out)) == 0x7196
    assert diffs == 2


@pytest.mark.parametrize("weight", [0, 1])
def test_soft_search_prefers_fewer_changes_before_codebook_index(weight: int) -> None:
    bits = soft_bits_from_hard([0] * 15)
    bits[0] = SoftBit(0, weight)
    bits[1] = SoftBit(0, 0)
    bits[2] = SoftBit(0, weight)
    codebook = (3, 1, 4, 8)
    assert _soft_search(0, 8, bits, codebook, 15) == 1
    assert _soft_search(0, 3, bits, codebook, 15) == 3


def test_hamming_tie_uses_data_bit_index_after_equal_diffs() -> None:
    received = 0x131F
    weights = [2, 2, 0, 3, 2, 0, 0, 0, 255, 2, 2, 0, 2, 2, 0]
    bits = [SoftBit((received >> i) & 1, w) for i, w in enumerate(weights)]
    out, diffs = hamming1511_soft(bits)
    assert sum(bit << i for i, bit in enumerate(out)) == 0x13BF
    assert diffs == 2


@pytest.mark.parametrize("second", [1, 2, 3])
@pytest.mark.parametrize("weight", [0, 32, 128])
def test_soft_search_cheapest_pair_must_be_valid(second: int, weight: int) -> None:
    # Seed differs at bit 4. The two cheapest flips may or may not fix the syndrome.
    received = 1 << 4
    bits = [SoftBit((received >> i) & 1, 255) for i in range(15)]
    bits[0] = bits[second] = SoftBit(0, weight)
    expected = _reference_soft_search(received, 0, bits, HAMMING_CODEBOOK, 15)
    assert _soft_search(received, 0, bits, HAMMING_CODEBOOK, 15, 3) == expected
