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
    _hamming_error_mask,
    _unpack_lsb_bits,
    check_golay_block,
)

# Verified minimum Hamming distances of the bundled linear codebooks.
_GOLAY2312_MIN_DIST = 7
_GOLAY2412_MIN_DIST = 8
_HAMMING1511_MIN_DIST = 3
_DATA_MASKS = {15: 0x7FFF, 23: 0x7FF800, 24: 0xFFF000}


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


def _pack_soft_bits(bits: Sequence[SoftBit], width: int) -> int:
    value = 0
    for i in range(width - 1, -1, -1):
        value = (value << 1) | bits[i].bit
    return value


def _byte_costs(received: int, weights: Sequence[int]) -> list[int]:
    """Build costs indexed by candidate byte, doubling the table for each bit."""
    costs = [0]
    for bit, weight in enumerate(weights):
        flipped = [cost + weight for cost in costs]
        if received & (1 << bit):
            costs = flipped + costs
        else:
            costs.extend(flipped)
    return costs


def _soft_search(
    received: int,
    hard_seed: int,
    bits: Sequence[SoftBit],
    codebook: tuple[int, ...],
    width: int,
    min_distance: int = 0,
) -> int:
    """Exact minimum-weight codebook search seeded by the hard decision.

    On ties, prefer the hard seed, then fewer changes under the data mask,
    then the lowest codebook index. When ``min_distance > 0``
    is provided for a verified codebook, uses the triangle-inequality lower
    bound to skip the full codebook scan whenever no other codeword can beat
    ``hard_seed``.
    """
    if received == hard_seed:
        return hard_seed

    # Sum only the weights of bits where hard_seed differs from received.
    diff = received ^ hard_seed
    best_cost = 0
    diff_count = 0
    while diff:
        lsb = diff & -diff
        best_cost += bits[lsb.bit_length() - 1].reliability
        diff ^= lsb
        diff_count += 1
    if best_cost == 0:
        return hard_seed

    weights = [sb.reliability for sb in bits[:width]]
    if min_distance > 0 and diff_count < min_distance:
        need = min_distance - diff_count
        ordered = sorted(weights)
        lower_bound = sum(ordered[:need])
        if best_cost <= lower_bound:
            return hard_seed

        # If even replacing the most expensive of the cheapest required flips
        # ties or exceeds the seed cost, only that exact set can win.
        if lower_bound - ordered[need - 1] + ordered[need] >= best_cost:
            candidate = received
            for i, weight in enumerate(weights):
                if weight <= ordered[need - 1]:
                    candidate ^= 1 << i
            return candidate if candidate in codebook else hard_seed

    t0 = _byte_costs(received, weights[:8])
    t1 = _byte_costs(received >> 8, weights[8:16])
    t2 = _byte_costs(received >> 16, weights[16:width])
    data_mask = _DATA_MASKS[width]
    best_word = hard_seed
    # The seed wins every tie. A non-seed with zero cost can still lose on diffs.
    best_diffs = -1
    for cw in codebook:
        cost = t0[cw & 0xFF]
        if cost > best_cost:
            continue
        cost += t1[(cw >> 8) & 0xFF]
        if cost > best_cost:
            continue
        cost += t2[cw >> 16]
        if cost > best_cost:
            continue
        diffs = ((cw ^ received) & data_mask).bit_count()
        if cost < best_cost or diffs < best_diffs:
            best_cost = cost
            best_diffs = diffs
            best_word = cw
    return best_word


def golay2312_soft(in_bits: Sequence[SoftBit]) -> tuple[list[int], int]:
    """Soft-decision Golay(23,12) decoder matching ``mbe_golay2312Soft``.

    Returns ``(corrected_23_bits, data_error_count)``. Received parity bits
    (``0..10``) are preserved unchanged while data bits (``11..22``) are taken
    from the minimum-cost codeword.
    """
    if len(in_bits) < _GOLAY_CODEWORD_BITS:
        raise ValueError(f"golay2312_soft expects at least 23 bits, got {len(in_bits)}")

    received = _pack_soft_bits(in_bits, 23)
    hard_seed = GOLAY2312_CODEBOOK[check_golay_block(received)]
    best = _soft_search(received, hard_seed, in_bits, GOLAY2312_CODEBOOK, 23, _GOLAY2312_MIN_DIST)

    data_mask = _DATA_MASKS[23]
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

    received = _pack_soft_bits(in_bits, 24)
    hard_seed = GOLAY2412_CODEBOOK[check_golay_block(received >> 1)]
    best = _soft_search(received, hard_seed, in_bits, GOLAY2412_CODEBOOK, 24, _GOLAY2412_MIN_DIST)

    data_mask = _DATA_MASKS[24]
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

    received = _pack_soft_bits(in_bits, 15)
    hard_seed = received ^ _hamming_error_mask(received, generator, matrix)
    best = _soft_search(received, hard_seed, in_bits, codebook, 15, _HAMMING1511_MIN_DIST)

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
