"""Tone synthesis routines ported from mbelib-neo (mbe_tone.h & core/mbelib.c)."""

from __future__ import annotations

from collections.abc import Sequence
import math

from .parms import MbeParms
from .pcm import float_to_short

MBE_TONE_GRID_BITS: int = 19
_MBE_TONE_STEP_SHIFT: int = 32 - MBE_TONE_GRID_BITS  # 13
_TWO_PI_OVER_2_32: float = (2.0 * math.pi) / 4294967296.0
_HALF_PI: float = math.pi * 0.5
_SQRT2_FULL_SCALE_DIV_7: float = (math.sqrt(2.0) * 32768.0) / 7.0

# Dual-tone table for tone IDs 128..163: (f0_steps, l1, l2).
_DUAL_TONE_TABLE: tuple[tuple[int, int, int], ...] = (
    (5145, 12, 17),
    (11369, 4, 7),
    (4588, 10, 19),
    (5702, 8, 17),
    (7206, 7, 11),
    (12562, 4, 7),
    (4599, 11, 21),
    (4657, 12, 17),
    (7968, 7, 11),
    (13894, 4, 7),
    (7629, 6, 14),
    (6301, 8, 17),
    (4653, 12, 23),
    (15352, 4, 7),
    (8807, 7, 9),
    (8805, 7, 11),
    (4478, 12, 17),
    (9883, 4, 7),
    (4445, 9, 17),
    (5667, 7, 15),
    (6278, 7, 11),
    (10939, 4, 7),
    (4437, 10, 19),
    (4898, 10, 14),
    (6940, 7, 11),
    (6080, 8, 14),
    (6655, 6, 14),
    (5506, 8, 17),
    (4445, 11, 21),
    (6704, 8, 14),
    (7668, 7, 9),
    (7700, 7, 11),
    (5753, 4, 5),
    (4642, 6, 7),
    (7995, 4, 5),
    (4588, 5, 7),
)

# D-STAR DTMF tone ID mapping for IDs 128..143 -> AMBE+2 dual-tone IDs.
_DSTAR_DTMF_MAP: tuple[int, ...] = (
    129,
    132,
    135,
    142,
    130,
    133,
    136,
    128,
    131,
    134,
    137,
    143,
    138,
    139,
    140,
    141,
)

# D-STAR tone volume bit positions in the 49-bit AMBE-2400 payload (MSB -> LSB).
DSTAR_TONE_VOLUME_BITS: tuple[int, ...] = (12, 13, 14, 15, 16, 44, 45, 17)


def is_valid_ambe2450_tone_id(tone_id: int) -> bool:
    """Return True if ``tone_id`` is a valid AMBE+2 single or dual tone ID."""
    return (5 <= tone_id <= 122) or (128 <= tone_id <= 163)


def is_valid_dstar_tone_id(tone_id: int) -> bool:
    """Return True if ``tone_id`` is a valid D-STAR AMBE-2400 tone ID."""
    return (5 <= tone_id <= 122) or (128 <= tone_id <= 147)


def map_dstar_tone_id(tone_id: int) -> int | None:
    """Map a D-STAR tone ID to the unified AMBE+2 tone ID space, or None if invalid."""
    if 5 <= tone_id <= 122:
        return tone_id
    if 128 <= tone_id <= 143:
        return _DSTAR_DTMF_MAP[tone_id - 128]
    if 144 <= tone_id <= 147:
        return tone_id + 16
    return None


def _tone_steps(unified_id: int) -> tuple[int, int] | None:
    """Return ``(m1, m2)`` grid step counts (``m2 == 0`` for single tones)."""
    if 5 <= unified_id <= 122:
        l_val = unified_id // 16 + 1
        m1 = l_val * ((2048 * unified_id) // l_val)
        return m1, 0
    if 128 <= unified_id <= 163:
        f0, l1, l2 = _DUAL_TONE_TABLE[unified_id - 128]
        return f0 * l1, f0 * l2
    return None


def _phase_sine(phase_u32: int) -> float:
    return math.sin(phase_u32 * _TWO_PI_OVER_2_32 - _HALF_PI)


def _render_tone_samples(m1: int, m2: int, amplitude: float, mp: MbeParms | None) -> list[float]:
    """Render 160 tone samples with phase continuity stored in ``mp.tone_phase``."""
    step1 = (m1 << _MBE_TONE_STEP_SHIFT) & 0xFFFFFFFF
    step2 = (m2 << _MBE_TONE_STEP_SHIFT) & 0xFFFFFFFF
    p1 = mp.tone_phase & 0xFFFFFFFF if mp is not None else 0
    p2 = mp.tone_phase2 & 0xFFFFFFFF if mp is not None else 0

    out = [0.0] * 160
    if m2 == 0:
        for n in range(160):
            out[n] = amplitude * _phase_sine(p1)
            p1 = (p1 + step1) & 0xFFFFFFFF
    else:
        half_amp = amplitude * 0.5
        for n in range(160):
            out[n] = half_amp * (_phase_sine(p1) + _phase_sine(p2))
            p1 = (p1 + step1) & 0xFFFFFFFF
            p2 = (p2 + step2) & 0xFFFFFFFF

    if mp is not None:
        mp.tone_phase = p1
        mp.tone_phase2 = p2
    return out


def synthesize_tone_f(
    tone_id: int,
    ad: int,
    cur_mp: MbeParms | None = None,
) -> list[float]:
    """Synthesize a 160-sample AMBE+2 (2450) tone frame as float PCM."""
    steps = _tone_steps(tone_id)
    if steps is None:
        return [0.0] * 160
    ad_clamped = max(0, min(127, ad))
    level_db = -2.523 + (90.3 / 127.0) * (ad_clamped - 127)
    amplitude = _SQRT2_FULL_SCALE_DIV_7 * (10.0 ** (level_db / 20.0))
    return _render_tone_samples(steps[0], steps[1], amplitude, cur_mp)


def synthesize_tone(
    tone_id: int,
    ad: int,
    cur_mp: MbeParms | None = None,
) -> list[int]:
    """Synthesize a 160-sample AMBE+2 (2450) tone frame as signed 16-bit PCM."""
    return float_to_short(synthesize_tone_f(tone_id, ad, cur_mp))


def synthesize_tone_dstar_f(
    tone_id: int,
    volume: int,
    cur_mp: MbeParms | None = None,
) -> list[float]:
    """Synthesize a 160-sample D-STAR (AMBE-2400) tone frame as float PCM."""
    unified = map_dstar_tone_id(tone_id)
    if unified is None:
        return [0.0] * 160
    steps = _tone_steps(unified)
    if steps is None:
        return [0.0] * 160
    vol_clamped = max(0, min(255, volume))
    level_db = 3.540 + 0.35495 * (vol_clamped - 255)
    amplitude = _SQRT2_FULL_SCALE_DIV_7 * (10.0 ** (level_db / 20.0))
    return _render_tone_samples(steps[0], steps[1], amplitude, cur_mp)


def synthesize_tone_dstar(
    tone_id: int,
    volume: int,
    cur_mp: MbeParms | None = None,
) -> list[int]:
    """Synthesize a 160-sample D-STAR (AMBE-2400) tone frame as signed 16-bit PCM."""
    return float_to_short(synthesize_tone_dstar_f(tone_id, volume, cur_mp))


def extract_dstar_tone_volume(ambe_d: Sequence[int]) -> int:
    """Extract the 8-bit D-STAR tone volume from a 49-bit AMBE-2400 payload."""
    val = 0
    for idx in DSTAR_TONE_VOLUME_BITS:
        val = (val << 1) | (ambe_d[idx] & 1)
    return val
