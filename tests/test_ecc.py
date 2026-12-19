"""Tests for hard- and soft-decision ECC (Golay 23/12, Golay 24/12, Hamming 15/11)."""

from __future__ import annotations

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
from pymbelib.ecc.soft import _byte_costs, _soft_search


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

    # 0 errors
    out, errs = golay2312(cw)
    assert errs == 0
    assert out[11:23] == cw[11:23]

    # 3 errors in data bits
    corrupted = list(cw)
    for pos in (11, 15, 22):
        corrupted[pos] ^= 1
    out, errs = golay2312(corrupted)
    assert errs == 3
    assert out[11:23] == cw[11:23]

    # Integer check_golay_block returns 12-bit data word
    block = sum((b & 1) << i for i, b in enumerate(corrupted))
    expected_data = sum((b & 1) << (11 - idx) for idx, b in enumerate(data))
    assert check_golay_block(block) == expected_data


def test_golay2412_detects_4bit_errors() -> None:
    data = [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
    cw = golay2412_encode(data)

    # Clean codeword has even parity
    assert sum(cw) % 2 == 0
    out, data_errs, uncorrectable = golay2412(cw)
    assert data_errs == 0
    assert uncorrectable is False
    assert out[12:24] == cw[12:24]

    # 3-bit error in inner Golay(23,12) -> correctable
    c3 = list(cw)
    for pos in (1, 12, 23):
        c3[pos] ^= 1
    out, data_errs, uncorrectable = golay2412(c3)
    assert data_errs == 2
    assert uncorrectable is False
    assert out[12:24] == cw[12:24]

    # 4-bit error (3 inner + bit 0, or 4 inner) -> detected as uncorrectable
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
    # Hamming(15,11): 2 flipped bits with low reliability (erased) recovered by soft search.
    h_data = [1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1]
    h_cw = hamming1511_encode(h_data)
    soft_h = soft_bits_from_hard(h_cw, reliability=255)
    soft_h[4] = SoftBit(h_cw[4] ^ 1, 5)
    soft_h[5] = SoftBit(h_cw[5] ^ 1, 5)
    fixed_h, diffs_h = hamming1511_soft(soft_h)
    assert fixed_h == h_cw
    assert diffs_h == 2

    # ProVoice Hamming(15,11) soft recovery
    p_cw = imbe7100x4400_hamming1511_encode(h_data)
    soft_p = soft_bits_from_hard(p_cw, reliability=255)
    soft_p[6] = SoftBit(p_cw[6] ^ 1, 2)
    soft_p[7] = SoftBit(p_cw[7] ^ 1, 2)
    fixed_p, diffs_p = imbe7100x4400_hamming1511_soft(soft_p)
    assert fixed_p == p_cw
    assert diffs_p == 2

    # Golay(24,12): 4 flipped bits with low reliability recovered by soft search.
    g_data = [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1]
    g24 = golay2412_encode(g_data)
    soft_g24 = soft_bits_from_hard(g24, reliability=255)
    for pos in (0, 5, 14, 22):
        soft_g24[pos] = SoftBit(g24[pos] ^ 1, 4)
    fixed_g24, diffs_g24 = golay2412_soft(soft_g24)
    assert fixed_g24 == g24
    assert diffs_g24 == 2  # only bits 14 and 22 are in data_mask (12..23)

    # Golay(23,12): 4 low-reliability flips recovered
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
