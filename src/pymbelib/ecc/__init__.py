"""Forward error correction (Golay & Hamming, hard and soft decision)."""

from __future__ import annotations

from .hard import (
    check_golay_block,
    golay2312,
    golay2312_encode,
    golay2412,
    golay2412_encode,
    hamming1511,
    hamming1511_encode,
    imbe7100x4400_hamming1511,
    imbe7100x4400_hamming1511_encode,
)
from .soft import (
    SoftBit,
    golay2312_soft,
    golay2412_soft,
    hamming1511_soft,
    imbe7100x4400_hamming1511_soft,
    soft_bit_from_hard,
    soft_bit_from_llr,
    soft_bits_from_hard,
    soft_bits_from_llr,
)

__all__ = [
    "SoftBit",
    "soft_bit_from_hard",
    "soft_bit_from_llr",
    "soft_bits_from_hard",
    "soft_bits_from_llr",
    "check_golay_block",
    "golay2312",
    "golay2312_encode",
    "golay2312_soft",
    "golay2412",
    "golay2412_encode",
    "golay2412_soft",
    "hamming1511",
    "hamming1511_encode",
    "hamming1511_soft",
    "imbe7100x4400_hamming1511",
    "imbe7100x4400_hamming1511_encode",
    "imbe7100x4400_hamming1511_soft",
]
