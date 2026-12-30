"""Shared types, bit/PRNG helpers, IDCT builders, and base decoder for MBE codecs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag
import math
import random
from typing import NamedTuple

from ..ecc import SoftBit
from .parms import MbeParms, init_mbe_parms
from .pcm import float_to_short


class FrameStatus(IntEnum):
    """Parameter-decoding classification compatible with mbelib-neo return codes."""

    VOICE = 0
    SILENCE = 1
    ERROR = 2
    TONE = 3


class ProcessFlag(IntFlag):
    """Structured frame outcome flags matching ``mbe_process_result.flags``."""

    NONE = 0
    SOFT_INPUT = 0x0001
    C0_VALID = 0x0002
    C4_VALID = 0x0004
    TONE = 0x0010
    ERASURE = 0x0020
    REPEAT = 0x0040
    MUTE = 0x0080
    SILENCE = 0x0100
    PROVOICE = 0x0200
    C0_UNCORRECTABLE = 0x0400
    SOFT_REJECTED = 0x0800


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """Structured diagnostic result mirroring ``mbe_process_result`` in mbelib-neo."""

    c0_errors: int = 0
    total_errors: int = 0
    flags: ProcessFlag = ProcessFlag.NONE
    status: str = ""


def format_process_result(result: ProcessResult) -> str:
    """Format a :class:`ProcessResult` into the compact mbelib status string."""
    if result.status:
        return result.status
    parts: list[str] = []
    if result.flags & ProcessFlag.MUTE:
        parts.append("M")
    if result.flags & ProcessFlag.REPEAT:
        parts.append("R")
    if result.flags & ProcessFlag.TONE:
        parts.append("T")
    if result.flags & ProcessFlag.SILENCE:
        parts.append("S")
    if result.flags & ProcessFlag.ERASURE:
        parts.append("E")
    if result.total_errors > 0:
        parts.append("=" * min(result.total_errors, 32))
    return "".join(parts)


class DecodedData(NamedTuple):
    """Decoded 160-sample int16 audio frame and status string (tuple-unpackable)."""

    samples: list[int]
    status: str


class DecodedDataFloat(NamedTuple):
    """Decoded 160-sample float audio frame and status string (tuple-unpackable)."""

    samples: list[float]
    status: str


class DecodedFrame(NamedTuple):
    """Full frame decode result returning int16 PCM samples (tuple-unpackable)."""

    samples: list[int]
    bits: list[int]
    c0_errors: int
    total_errors: int
    status: str


class DecodedFrameFloat(NamedTuple):
    """Full frame decode result returning float PCM samples (tuple-unpackable)."""

    samples: list[float]
    bits: list[int]
    c0_errors: int
    total_errors: int
    status: str


def extract_bits(bits: Sequence[int], indices: tuple[int, ...]) -> int:
    """Gather bits at ``indices`` (MSB-first) into an unsigned integer."""
    value = 0
    for idx in indices:
        value = (value << 1) | (bits[idx] & 1)
    return value


def extract_int_msb(bits: Iterable[int]) -> int:
    """Pack a sequence of bits (MSB-first) into an unsigned integer."""
    value = 0
    for bit in bits:
        value = (value << 1) | (bit & 1)
    return value


def xor_prng_rows(
    frame: list[list[int]],
    seed: int,
    row_widths: tuple[tuple[int, int], ...],
) -> None:
    """XOR rows of ``frame`` in-place with the mbelib LCG pseudo-random bit stream."""
    state = (16 * seed) & 0xFFFF
    for row_idx, width in row_widths:
        row = frame[row_idx]
        for j in range(width - 1, -1, -1):
            state = (173 * state + 13849) & 0xFFFF
            row[j] = (row[j] & 1) ^ (state >> 15)


def xor_prng_soft_rows(
    frame: list[list[SoftBit]],
    seed: int,
    row_widths: tuple[tuple[int, int], ...],
) -> None:
    """XOR rows of a soft-bit ``frame`` in-place with the mbelib LCG bit stream."""
    state = (16 * seed) & 0xFFFF
    for row_idx, width in row_widths:
        row = frame[row_idx]
        for j in range(width - 1, -1, -1):
            state = (173 * state + 13849) & 0xFFFF
            mask = state >> 15
            if mask:
                sb = row[j]
                row[j] = SoftBit(bit=sb.bit ^ 1, reliability=sb.reliability)


def build_idct_cos_table(
    size: int,
    *,
    start_k: int = 1,
    max_k: int | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Precompute scaled IDCT cosine rows for transform length ``size``."""
    end_k = size if max_k is None else min(size, max_k)
    return tuple(
        tuple(
            (1.0 if k == 1 else 2.0) * math.cos((math.pi * (k - 1) * (j - 0.5)) / size)
            for k in range(start_k, end_k + 1)
        )
        for j in range(1, size + 1)
    )


def interpolate_prev_log2_ml(
    cur_mp: MbeParms, prev_mp: MbeParms, *, copy_zero: bool = True
) -> tuple[list[float], float]:
    """Extend ``prev_mp`` when ``L > prev_L`` and linearly interpolate ``prev_mp.log2Ml``."""
    L = cur_mp.L
    prev_L = prev_mp.L
    prev_Ml = prev_mp.Ml
    prev_log2Ml = prev_mp.log2Ml

    if prev_L < L:
        last_m = prev_Ml[prev_L]
        last_log2m = prev_log2Ml[prev_L]
        for l in range(prev_L + 1, L + 1):
            prev_Ml[l] = last_m
            prev_log2Ml[l] = last_log2m
    if copy_zero:
        prev_log2Ml[0] = prev_log2Ml[1]
        prev_Ml[0] = prev_Ml[1]

    interp = [0.0] * (L + 1)
    sum_interp = 0.0
    ratio_l = prev_L / L
    max_k = max(prev_L, L)
    for l in range(1, L + 1):
        flok = ratio_l * l
        intk = int(flok)
        delta = flok - intk
        next_k = intk + 1 if intk < max_k else max_k
        v = ((1.0 - delta) * prev_log2Ml[intk]) + (delta * prev_log2Ml[next_k])
        interp[l] = v
        sum_interp += v

    return interp, sum_interp


class BaseMbeDecoder:
    """Unified stateful decoder interface shared by all AMBE and IMBE codecs."""

    _frame_processor_f: Callable[..., DecodedFrameFloat]
    _soft_frame_processor_f: Callable[..., DecodedFrameFloat]
    _data_processor_f: Callable[..., DecodedDataFloat]

    def __init__(
        self, uvquality: int = 3, seed: int | None = None, *, phase_correction: bool = True
    ) -> None:
        """Set unvoiced synthesis quality, optional random seed and phase correction.

        Set phase_correction=False to use accumulated harmonic phases directly.
        The setting persists across reset() and error recovery.
        """
        self.uvquality = uvquality
        self.rng = random.Random(seed) if seed is not None else None
        self.cur_mp = MbeParms()
        self.prev_mp = MbeParms(phase_correction=phase_correction)
        self.prev_mp_enhanced = MbeParms()
        self.reset()

    def reset(self) -> None:
        """Reset all internal vocoder parameter states to initial defaults."""
        init_mbe_parms(self.cur_mp, self.prev_mp, self.prev_mp_enhanced)

    def decode_data_f(
        self, data_bits: Sequence[int], errs: int = 0, errs2: int = 0
    ) -> DecodedDataFloat:
        """Decode unframed data bits into 160 float PCM samples (20 ms @ 8 kHz)."""
        return self._data_processor_f(
            data_bits,
            self.cur_mp,
            self.prev_mp,
            self.prev_mp_enhanced,
            errs=errs,
            errs2=errs2,
            uvquality=self.uvquality,
            rng=self.rng,
        )

    def decode_data(self, data_bits: Sequence[int], errs: int = 0, errs2: int = 0) -> DecodedData:
        """Decode unframed data bits into 160 signed 16-bit PCM samples."""
        float_buf, status = self.decode_data_f(data_bits, errs=errs, errs2=errs2)
        return DecodedData(float_to_short(float_buf), status)

    def decode_frame_f(self, frame: Sequence[Sequence[int]]) -> DecodedFrameFloat:
        """Decode a channel-encoded frame (non-destructively) into float PCM samples."""
        fr_copy = [list(row) for row in frame]
        return self._frame_processor_f(
            fr_copy,
            self.cur_mp,
            self.prev_mp,
            self.prev_mp_enhanced,
            uvquality=self.uvquality,
            rng=self.rng,
        )

    def decode_frame(self, frame: Sequence[Sequence[int]]) -> DecodedFrame:
        """Decode a channel-encoded frame (non-destructively) into int16 PCM samples."""
        float_buf, bits, c0_errs, total_errs, status = self.decode_frame_f(frame)
        return DecodedFrame(float_to_short(float_buf), bits, c0_errs, total_errs, status)

    def decode_soft_frame_f(self, frame: Sequence[Sequence[SoftBit]]) -> DecodedFrameFloat:
        """Decode a soft-decision channel frame into float PCM samples."""
        fr_copy = [list(row) for row in frame]
        return self._soft_frame_processor_f(
            fr_copy,
            self.cur_mp,
            self.prev_mp,
            self.prev_mp_enhanced,
            uvquality=self.uvquality,
            rng=self.rng,
        )

    def decode_soft_frame(self, frame: Sequence[Sequence[SoftBit]]) -> DecodedFrame:
        """Decode a soft-decision channel frame into int16 PCM samples."""
        float_buf, bits, c0_errs, total_errs, status = self.decode_soft_frame_f(frame)
        return DecodedFrame(float_to_short(float_buf), bits, c0_errs, total_errs, status)
