"""D-STAR 9-byte air-interface interleaving tables and pack/unpack helpers.

Ported from ``mbelib-neo/src/ambe/dstar_frame.c``.
"""

from __future__ import annotations

from collections.abc import Sequence

DSTAR_FRAME_BYTES = 9

# Canonical D-STAR air-interface interleaving tables from mbelib-neo dstar_frame.c.
# fmt: off
DSTAR_DW: tuple[int, ...] = (
    0, 0, 3, 2, 1, 1, 0, 0, 1, 1, 0, 0, 3, 2, 1, 1, 3, 2, 1, 1, 0, 0, 3, 2,
    0, 0, 3, 2, 1, 1, 0, 0, 1, 1, 0, 0, 3, 2, 1, 1, 3, 2, 1, 1, 0, 0, 3, 2,
    0, 0, 3, 2, 1, 1, 0, 0, 1, 1, 0, 0, 3, 2, 1, 1, 3, 3, 2, 1, 0, 0, 3, 3,
)
DSTAR_DX: tuple[int, ...] = (
    10, 22, 11, 9, 10, 22, 11, 23, 8, 20, 9, 21, 10, 8, 9, 21, 8, 6, 7, 19,
    8, 20, 9, 7, 6, 18, 7, 5, 6, 18, 7, 19, 4, 16, 5, 17, 6, 4, 5, 17, 4, 2,
    3, 15, 4, 16, 5, 3, 2, 14, 3, 1, 2, 14, 3, 15, 0, 12, 1, 13, 2, 0, 1, 13,
    0, 12, 10, 11, 0, 12, 1, 13,
)
# fmt: on


def unpack_dstar_bytes(frame_bytes: bytes) -> list[list[int]]:
    """Unpack a 9-byte (72-bit) D-STAR air-interface frame into ``ambe_fr[4][24]``.

    Uses the canonical ``dstar_dW`` / ``dstar_dX`` interleaving map and LSB-first
    bit order per byte from ``mbelib-neo/src/ambe/dstar_frame.c``.
    """
    if len(frame_bytes) != DSTAR_FRAME_BYTES:
        raise ValueError(
            f"D-STAR AMBE frame must be {DSTAR_FRAME_BYTES} bytes (72 bits), got {len(frame_bytes)}"
        )

    ambe_fr = [[0] * 24 for _ in range(4)]
    for i in range(72):
        bit = (frame_bytes[i >> 3] >> (i & 7)) & 1
        ambe_fr[DSTAR_DW[i]][DSTAR_DX[i]] = bit
    return ambe_fr


def pack_dstar_bytes(ambe_fr: Sequence[Sequence[int]]) -> bytes:
    """Pack ``ambe_fr[4][24]`` into a 9-byte (72-bit) D-STAR air-interface frame.

    Uses the canonical ``dstar_dW`` / ``dstar_dX`` interleaving map and LSB-first
    bit order per byte from ``mbelib-neo/src/ambe/dstar_frame.c``.
    """
    if len(ambe_fr) != 4 or any(
        len(row) != 24 or any(b not in (0, 1) for b in row) for row in ambe_fr
    ):
        raise ValueError("Expected a 4x24 D-STAR frame of binary cells")
    out = bytearray(DSTAR_FRAME_BYTES)
    for i in range(72):
        if ambe_fr[DSTAR_DW[i]][DSTAR_DX[i]] & 1:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)
