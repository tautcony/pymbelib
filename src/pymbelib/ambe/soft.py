"""AMBE soft channel decoding and mbelib-neo 2.6.16 frame acceptance."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from ..core import ProcessFlag, ProcessResult
from ..ecc import SoftBit, check_golay_block
from ..ecc.const import GOLAY2312_CODEBOOK, GOLAY2412_CODEBOOK
from ..ecc.soft import _pack_soft_bits, _soft_search


@lru_cache(maxsize=4096)
def _c1_sequence(data: int) -> int:
    """C1 scrambling mask, including the 24th PRNG bit for D-STAR parity."""
    state = data << 4
    mask = 0
    for _ in range(24):
        state = (173 * state + 13849) & 0xFFFF
        mask = (mask << 1) | (state >> 15)
    return mask


def _decode_word(cells: Sequence[SoftBit], mask: int, extended: bool) -> tuple[int, int]:
    # Only the received bits are scrambled. The search reads the original
    # reliabilities, so no second array of SoftBit objects is needed.
    width = 24 if extended else 23
    received = _pack_soft_bits(cells, width) ^ mask
    book = GOLAY2412_CODEBOOK if extended else GOLAY2312_CODEBOOK
    seed = book[check_golay_block(received >> int(extended))]
    word = _soft_search(received, seed, cells, book, width, 8 if extended else 7)
    return word >> (width - 12), word ^ received


def _changed_cost(weights: list[int], changed: int) -> int:
    cost = 0
    while changed:
        bit = changed & -changed
        cost += weights[bit.bit_length() - 1]
        changed ^= bit
    return cost


def _c0_tied(weights: list[int], changed: int) -> bool:
    # Toggling C0's top data bit complements C1's scrambling sequence.
    # C1 cannot break a tie between these two C0 codewords.
    neighbor = GOLAY2412_CODEBOOK[0x800]
    if not changed & neighbor:
        return False
    balance = blanks = 0
    while neighbor:
        bit = neighbor & -neighbor
        w = weights[bit.bit_length() - 1]
        sign = -1 if changed & bit else 1
        balance += sign * w
        if not w:
            blanks += sign
        neighbor ^= bit
    return balance == 0 and blanks <= 0


def _distance(weights: list[int], changed: int, scale: int) -> int:
    # Scale by eight so an erasure contributes exactly 1/8 of the reference
    # confidence. Squaring then gives an integer distance scaled by 64.
    total = 0
    for i, weight in enumerate(weights):
        confidence = 8 * min(weight, scale) if weight else scale
        delta = 8 * scale + (confidence if changed & (1 << i) else -confidence)
        total += delta * delta
    return total


def _reject(w0: list[int], w1: list[int], changed0: int, changed1: int, has_cost: bool) -> bool:
    if _c0_tied(w0, changed0):
        return True
    if len(w0) - w0.count(0) < 12 or len(w1) - w1.count(0) < 12:
        return 2 * changed0.bit_count() + changed1.bit_count() > 8
    if not has_cost:
        return False
    scale = sorted(w0 + w1)[-12]
    distance = 2 * _distance(w0, changed0, scale) + _distance(w1, changed1, scale)
    return distance > 33 * 64 * scale * scale


def decode_ambe_soft_bits(
    frame: Sequence[Sequence[SoftBit]], *, dstar: bool
) -> tuple[list[int], ProcessResult]:
    """Return 49 parameter bits and the channel verdict without advancing audio state.

    Set dstar for AMBE-2400. Cell [2][10] then supplies scrambled C1 parity.
    In both formats the returned bit 24 retains the received value.
    """
    if len(frame) != 4 or any(len(row) != 24 for row in frame):
        raise ValueError("Expected a 4x24 AMBE soft frame")
    c0, c1, c2, c3 = frame
    data0, changed0 = _decode_word(c0, 0, True)
    mask = _c1_sequence(data0)
    cells1 = [c2[10], *c1[:23]] if dstar else c1[:23]
    data1, changed1 = _decode_word(cells1, mask if dstar else mask >> 1, dstar)
    bits = [(data0 >> i) & 1 for i in range(11, -1, -1)]
    bits += [(data1 >> i) & 1 for i in range(11, -1, -1)]
    bits += [sb.bit for sb in c2[10::-1]]
    bits += [sb.bit for sb in c3[13::-1]]

    flags = ProcessFlag.SOFT_INPUT | ProcessFlag.C0_VALID
    if not (changed0 or changed1):
        return bits, ProcessResult(flags=flags)
    w0 = [sb.reliability for sb in c0]
    w1 = [sb.reliability for sb in cells1]
    cost0 = _changed_cost(w0, changed0)
    cost1 = _changed_cost(w1, changed1)
    # Each word rounds independently, after the acceptance decision has
    # considered even changes too small to contribute a full error.
    errors = (cost0 + 127) // 255
    total = errors + (cost1 + 127) // 255
    if _reject(w0, w1, changed0, changed1, bool(cost0 or cost1)):
        flags |= ProcessFlag.SOFT_REJECTED
    return bits, ProcessResult(errors, total, flags)
