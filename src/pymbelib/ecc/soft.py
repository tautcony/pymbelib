"""Soft-decision ECC routines ported from mbelib-neo (ecc/ecc_soft.c)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .const import (
    GOLAY2312_CODEBOOK,
    GOLAY2412_CODEBOOK,
    HAMMING_CODEBOOK,
    HAMMING_GENERATOR,
    HAMMING_MATRIX,
    IMBE7100X4400_HAMMING_CODEBOOK,
    IMBE7100X4400_HAMMING_GENERATOR,
    IMBE7100X4400_HAMMING_MATRIX,
)
from .hard import (
    _GOLAY_CODEWORD_BITS,
    _HAMMING_CODEWORD_BITS,
    _decode_hamming1511,
    _pack_lsb_bits,
    _unpack_lsb_bits,
    golay2312,
)


@dataclass(frozen=True, slots=True)
class SoftBit:
    """Hard bit decision paired with an 8-bit reliability weight (0..255).

    Matches ``mbe_soft_bit`` in ``mbelib-neo``: ``bit`` is ``0`` or ``1``, and
    ``reliability`` is ``0`` (erasure / maximum uncertainty) through ``255``
    (maximum confidence).
    """

    bit: int
    reliability: int = 255

    def __post_init__(self) -> None:
        if self.bit not in (0, 1):
            raise ValueError(f"SoftBit.bit must be 0 or 1, got {self.bit}")
        if not 0 <= self.reliability <= 255:
            raise ValueError(f"SoftBit.reliability must be in 0..255, got {self.reliability}")


def soft_bit_from_hard(bit: int, reliability: int = 255) -> SoftBit:
    """Create a :class:`SoftBit` from a hard bit (0/1) and reliability (0..255)."""
    return SoftBit(bit=bit & 1, reliability=max(0, min(255, reliability)))


def soft_bit_from_llr(llr: float) -> SoftBit:
    """Convert a signed log-likelihood ratio to a :class:`SoftBit`.

    Positive ``llr`` maps to ``bit=1``, negative to ``bit=0``, and ``0.0`` to
    an erasure (``bit=0, reliability=0``). Magnitude is clamped to ``0..255``.
    """
    if llr == 0.0:
        return SoftBit(bit=0, reliability=0)
    bit = 1 if llr > 0.0 else 0
    mag = int(round(abs(llr)))
    return SoftBit(bit=bit, reliability=min(255, mag))


def soft_bits_from_hard(bits: Sequence[int], reliability: int = 255) -> list[SoftBit]:
    """Convert a sequence of hard bits to a list of :class:`SoftBit`."""
    rel = max(0, min(255, reliability))
    return [SoftBit(bit=b & 1, reliability=rel) for b in bits]


def soft_bits_from_llr(llrs: Sequence[float]) -> list[SoftBit]:
    """Convert a sequence of log-likelihood ratios to a list of :class:`SoftBit`."""
    return [soft_bit_from_llr(v) for v in llrs]


def _byte_cost_tables(
    received: int, weights: Sequence[int], width: int
) -> tuple[list[int], list[int], list[int]]:
    """Precompute 3x256 lookup tables mapping byte XOR diffs to weighted costs."""
    t0 = [0] * 256
    t1 = [0] * 256
    t2 = [0] * 256
    for b in range(8):
        if b < width:
            w = weights[b]
            rbit = (received >> b) & 1
            for val in range(256):
                if ((val >> b) & 1) != rbit:
                    t0[val] += w
        b1 = b + 8
        if b1 < width:
            w = weights[b1]
            rbit = (received >> b1) & 1
            for val in range(256):
                if ((val >> b) & 1) != rbit:
                    t1[val] += w
        b2 = b + 16
        if b2 < width:
            w = weights[b2]
            rbit = (received >> b2) & 1
            for val in range(256):
                if ((val >> b) & 1) != rbit:
                    t2[val] += w
    return t0, t1, t2


def _soft_search(
    received: int,
    hard_seed: int,
    weights: Sequence[int],
    codebook: tuple[int, ...],
    width: int,
) -> int:
    """Exact minimum-weight codebook search seeded by the hard decision.

    Ties are broken in favor of ``hard_seed``, then lowest codebook index,
    matching ``mbelib-neo`` ``mbe_ecc_soft_search``.
    """
    t0, t1, t2 = _byte_cost_tables(received, weights, width)
    best_word = hard_seed
    best_cost = t0[hard_seed & 0xFF] + t1[(hard_seed >> 8) & 0xFF] + t2[hard_seed >> 16]
    if best_cost == 0:
        return best_word

    for cw in codebook:
        cost = t0[cw & 0xFF] + t1[(cw >> 8) & 0xFF] + t2[cw >> 16]
        if cost < best_cost:
            best_cost = cost
            best_word = cw
            if best_cost == 0:
                break
    return best_word


def golay2312_soft(in_bits: Sequence[SoftBit]) -> tuple[list[int], int]:
    """Soft-decision Golay(23,12) decoder matching ``mbe_golay2312Soft``.

    Returns ``(corrected_23_bits, data_error_count)``. Received parity bits
    (``0..10``) are preserved unchanged while data bits (``11..22``) are taken
    from the minimum-cost codeword.
    """
    if len(in_bits) < _GOLAY_CODEWORD_BITS:
        raise ValueError(f"golay2312_soft expects at least 23 bits, got {len(in_bits)}")

    hard_in = [sb.bit for sb in in_bits[:23]]
    hard_out, _ = golay2312(hard_in)
    hard_data = _pack_lsb_bits(hard_out, 23) >> 11
    hard_seed = GOLAY2312_CODEBOOK[hard_data]

    received = _pack_lsb_bits(hard_in, 23)
    weights = [sb.reliability for sb in in_bits[:23]]
    best = _soft_search(received, hard_seed, weights, GOLAY2312_CODEBOOK, 23)

    data_mask = 0x7FF800
    diffs = ((best ^ received) & data_mask).bit_count()
    merged = (best & data_mask) | (received & ~data_mask)
    return _unpack_lsb_bits(merged, 23), diffs


def golay2412_soft(in_bits: Sequence[SoftBit]) -> tuple[list[int], int]:
    """Soft-decision extended Golay(24,12) decoder matching ``mbe_golay2412_soft``.

    Bit ``0`` is the overall parity bit; bits ``1..23`` are the Golay(23,12)
    word (data in bits ``12..23``). Returns ``(corrected_24_bits, data_diffs)``.
    """
    if len(in_bits) < 24:
        raise ValueError(f"golay2412_soft expects at least 24 bits, got {len(in_bits)}")

    hard_in_23 = [sb.bit for sb in in_bits[1:24]]
    hard_out_23, _ = golay2312(hard_in_23)
    hard_data = _pack_lsb_bits(hard_out_23, 23) >> 11
    hard_seed = GOLAY2412_CODEBOOK[hard_data]

    received = _pack_lsb_bits([sb.bit for sb in in_bits[:24]], 24)
    weights = [sb.reliability for sb in in_bits[:24]]
    best = _soft_search(received, hard_seed, weights, GOLAY2412_CODEBOOK, 24)

    data_mask = 0xFFF000
    diffs = ((best ^ received) & data_mask).bit_count()
    return _unpack_lsb_bits(best, 24), diffs


def _hamming1511_soft(
    in_bits: Sequence[SoftBit],
    generator: tuple[int, ...],
    matrix: tuple[int, ...],
    codebook: tuple[int, ...],
) -> tuple[list[int], int]:
    if len(in_bits) < _HAMMING_CODEWORD_BITS:
        raise ValueError(f"hamming1511_soft expects at least 15 bits, got {len(in_bits)}")

    hard_in = [sb.bit for sb in in_bits[:15]]
    hard_out, _ = _decode_hamming1511(hard_in, generator, matrix)
    hard_data = _pack_lsb_bits(hard_out, 15) >> 4
    hard_seed = codebook[hard_data]

    received = _pack_lsb_bits(hard_in, 15)
    weights = [sb.reliability for sb in in_bits[:15]]
    best = _soft_search(received, hard_seed, weights, codebook, 15)

    diffs = (best ^ received).bit_count()
    return _unpack_lsb_bits(best, 15), diffs


def hamming1511_soft(in_bits: Sequence[SoftBit]) -> tuple[list[int], int]:
    """Soft-decision standard Hamming(15,11) decoder matching ``mbe_hamming1511Soft``."""
    return _hamming1511_soft(
        in_bits,
        HAMMING_GENERATOR,
        HAMMING_MATRIX,
        HAMMING_CODEBOOK,
    )


def imbe7100x4400_hamming1511_soft(
    in_bits: Sequence[SoftBit],
) -> tuple[list[int], int]:
    """Soft-decision IMBE-7100 Hamming(15,11) decoder."""
    return _hamming1511_soft(
        in_bits,
        IMBE7100X4400_HAMMING_GENERATOR,
        IMBE7100X4400_HAMMING_MATRIX,
        IMBE7100X4400_HAMMING_CODEBOOK,
    )
