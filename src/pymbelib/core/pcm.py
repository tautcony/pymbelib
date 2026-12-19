"""Float-to-int16 PCM conversion ported from mbelib-neo (core/mbe_pcm_convert.c)."""

from __future__ import annotations

from collections.abc import Sequence
import math

_SHORT_HEADROOM_LIMIT: float = 32767.0 * 0.95


def float_to_short(float_buf: Sequence[float]) -> list[int]:
    """Convert float PCM samples to int16 using mbelib-neo 95% headroom clamping.

    NaN maps to ``0``; values are multiplied by ``7.0``, clamped to
    ``[-31128.65, 31128.65]`` (``±32767 * 0.95``), and truncated toward zero.
    """
    limit = _SHORT_HEADROOM_LIMIT
    out: list[int] = []
    for sample in float_buf:
        if math.isnan(sample):
            out.append(0)
            continue
        scaled = sample * 7.0
        if scaled > limit:
            scaled = limit
        elif scaled < -limit:
            scaled = -limit
        out.append(int(scaled))
    return out


def float_to_short_nearest(float_buf: Sequence[float]) -> list[int]:
    """Convert float PCM samples to full-scale int16 with round-to-nearest.

    Matches ``mbe_floattoshort_nearest`` in ``mbelib-neo``: NaN maps to ``0``,
    values are multiplied by ``7.0``, clamped to ``[-32768.0, 32767.0]``, and
    rounded to nearest integer with halves rounded away from zero.
    """
    out: list[int] = []
    for sample in float_buf:
        if math.isnan(sample):
            out.append(0)
            continue
        scaled = sample * 7.0
        if scaled >= 32767.0:
            out.append(32767)
        elif scaled <= -32768.0:
            out.append(-32768)
        elif scaled >= 0.0:
            out.append(int(scaled + 0.5))
        else:
            out.append(int(scaled - 0.5))
    return out
