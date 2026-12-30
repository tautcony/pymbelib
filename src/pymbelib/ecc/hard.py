"""Hard-decision ECC routines ported from mbelib-neo (ecc/ecc.c)."""

from __future__ import annotations

from collections.abc import Sequence

from .const import (
    GOLAY2312_CODEBOOK,
    GOLAY_MATRIX,
    HAMMING_GENERATOR,
    HAMMING_MATRIX,
    IMBE7100X4400_HAMMING_GENERATOR,
    IMBE7100X4400_HAMMING_MATRIX,
)

_GOLAY_DATA_BITS = 12
_GOLAY_PARITY_BITS = 11
_GOLAY_CODEWORD_BITS = _GOLAY_DATA_BITS + _GOLAY_PARITY_BITS
_GOLAY_PARITY_MASK = (1 << _GOLAY_PARITY_BITS) - 1
_GOLAY_DATA_MASK = (1 << _GOLAY_DATA_BITS) - 1

_HAMMING_DATA_BITS = 11
_HAMMING_PARITY_BITS = 4
_HAMMING_CODEWORD_BITS = _HAMMING_DATA_BITS + _HAMMING_PARITY_BITS


def _pack_lsb_bits(bits: Sequence[int], width: int) -> int:
    value = 0
    for i in range(width - 1, -1, -1):
        value = (value << 1) | (bits[i] & 1)
    return value


def _unpack_lsb_bits(value: int, width: int) -> list[int]:
    return [(value >> i) & 1 for i in range(width)]


def check_golay_block(block: int) -> int:
    """Decode and error-correct a 23-bit Golay(23,12) codeword.

    Args:
        block: 23-bit codeword integer with 12 data bits in ``[22:11]`` and
            11 parity bits in ``[10:0]``.

    Returns:
        Error-corrected 12-bit data word (masked to ``0xFFF``).
    """
    data = (block >> _GOLAY_PARITY_BITS) & _GOLAY_DATA_MASK
    syndrome = (GOLAY2312_CODEBOOK[data] ^ block) & _GOLAY_PARITY_MASK
    return data ^ GOLAY_MATRIX[syndrome]


def golay2312(in_bits: Sequence[int]) -> tuple[list[int], int]:
    """Decode a 23-bit LSB-indexed Golay(23,12) codeword.

    ``in_bits[22..11]`` holds the 12 data bits (index 22 is MSB) and
    ``in_bits[10..0]`` holds the 11 parity bits. Received parity bits are
    preserved unchanged (matching ``mbelib-neo``).
    """
    if len(in_bits) < _GOLAY_CODEWORD_BITS:
        raise ValueError(f"Expected at least {_GOLAY_CODEWORD_BITS} bits, got {len(in_bits)}")

    block = _pack_lsb_bits(in_bits, _GOLAY_CODEWORD_BITS)
    original_data = (block >> _GOLAY_PARITY_BITS) & _GOLAY_DATA_MASK
    corrected_data = check_golay_block(block)

    corrected_block = (corrected_data << _GOLAY_PARITY_BITS) | (block & _GOLAY_PARITY_MASK)
    errors = (original_data ^ corrected_data).bit_count()
    return _unpack_lsb_bits(corrected_block, _GOLAY_CODEWORD_BITS), errors


def golay2412(in_bits: Sequence[int]) -> tuple[list[int], int, bool]:
    """Decode a 24-bit extended Golay(24,12) word.

    Bit ``0`` is the overall even-parity bit and bits ``1..23`` are the
    Golay(23,12) codeword (bits ``12..23`` are the 12 data bits).

    Returns ``(corrected_24_bits, data_error_count, uncorrectable)``.
    When the inner Golay(23,12) correction flips 3 total bits and the overall
    parity check still fails, a 4-bit error is detected and ``uncorrectable``
    is ``True`` (matching ``mbelib-neo``).
    """
    if len(in_bits) < 24:
        raise ValueError(f"Expected at least 24 bits, got {len(in_bits)}")

    block = _pack_lsb_bits(in_bits, 24)
    inner_block = block >> 1
    corrected_data = check_golay_block(inner_block)
    data_errs = ((inner_block >> _GOLAY_PARITY_BITS) ^ corrected_data).bit_count()
    total_inner_errs = (GOLAY2312_CODEBOOK[corrected_data] ^ inner_block).bit_count()
    post_parity = (block.bit_count() ^ total_inner_errs) & 1
    uncorrectable = total_inner_errs == 3 and post_parity == 1

    corrected_inner = (corrected_data << _GOLAY_PARITY_BITS) | (inner_block & _GOLAY_PARITY_MASK)
    out = [block & 1, *_unpack_lsb_bits(corrected_inner, _GOLAY_CODEWORD_BITS)]
    return out, data_errs, uncorrectable


def golay2312_encode(data_bits: Sequence[int]) -> list[int]:
    """Encode 12 MSB-first data bits into a Golay(23,12) codeword."""
    if len(data_bits) != _GOLAY_DATA_BITS:
        raise ValueError(f"Expected {_GOLAY_DATA_BITS} data bits, got {len(data_bits)}")

    data_val = 0
    for raw_bit in data_bits:
        data_val = (data_val << 1) | (raw_bit & 1)
    block = GOLAY2312_CODEBOOK[data_val]
    return _unpack_lsb_bits(block, _GOLAY_CODEWORD_BITS)


def golay2412_encode(data_bits: Sequence[int]) -> list[int]:
    """Encode 12 MSB-first data bits into an extended Golay(24,12) codeword."""
    codeword = golay2312_encode(data_bits)
    return [sum(codeword) & 1, *codeword]


def _decode_hamming1511(
    in_bits: Sequence[int],
    generator: tuple[int, ...],
    matrix: tuple[int, ...],
) -> tuple[list[int], int]:
    if len(in_bits) < _HAMMING_CODEWORD_BITS:
        raise ValueError(f"Expected at least {_HAMMING_CODEWORD_BITS} bits, got {len(in_bits)}")

    block = _pack_lsb_bits(in_bits, _HAMMING_CODEWORD_BITS)
    error = _hamming_error_mask(block, generator, matrix)
    return _unpack_lsb_bits(block ^ error, _HAMMING_CODEWORD_BITS), 1 if error else 0


def _hamming_error_mask(block: int, generator: tuple[int, ...], matrix: tuple[int, ...]) -> int:
    syndrome = 0
    for mask in generator:
        syndrome = (syndrome << 1) | ((block & mask).bit_count() & 1)
    return matrix[syndrome]


def _encode_hamming1511(data_bits: Sequence[int], generator: Sequence[int]) -> list[int]:
    if len(data_bits) != _HAMMING_DATA_BITS:
        raise ValueError(f"Expected {_HAMMING_DATA_BITS} data bits, got {len(data_bits)}")

    data_val = 0
    for bit in data_bits:
        data_val = (data_val << 1) | (bit & 1)
    shifted = data_val << _HAMMING_PARITY_BITS

    parity = 0
    for mask in generator:
        parity = (parity << 1) | ((shifted & mask).bit_count() & 1)

    return _unpack_lsb_bits(shifted | parity, _HAMMING_CODEWORD_BITS)


def hamming1511(in_bits: Sequence[int]) -> tuple[list[int], int]:
    """Decode a 15-bit LSB-indexed Hamming(15,11) codeword (IMBE-7200 layout)."""
    return _decode_hamming1511(in_bits, HAMMING_GENERATOR, HAMMING_MATRIX)


def hamming1511_encode(data_bits: Sequence[int]) -> list[int]:
    """Encode 11 MSB-first data bits into a Hamming(15,11) codeword (IMBE-7200 layout)."""
    return _encode_hamming1511(data_bits, HAMMING_GENERATOR)


def imbe7100x4400_hamming1511(in_bits: Sequence[int]) -> tuple[list[int], int]:
    """Decode a 15-bit LSB-indexed Hamming(15,11) codeword (IMBE-7100 ProVoice layout)."""
    return _decode_hamming1511(
        in_bits,
        IMBE7100X4400_HAMMING_GENERATOR,
        IMBE7100X4400_HAMMING_MATRIX,
    )


def imbe7100x4400_hamming1511_encode(data_bits: Sequence[int]) -> list[int]:
    """Encode 11 MSB-first data bits into an IMBE-7100 Hamming(15,11) codeword."""
    return _encode_hamming1511(data_bits, IMBE7100X4400_HAMMING_GENERATOR)
