"""Core vocoder constants and synthesis window."""

from __future__ import annotations

MBELIB_VERSION: str = "2.6.15"

# 321-point symmetric trapezoidal synthesis window:
# 56 zeros + 49 ramp + 111 ones + 49 reverse ramp + 56 zeros.
_RAMP: tuple[float, ...] = tuple(i / 50 for i in range(1, 50))
WS: tuple[float, ...] = (0.0,) * 56 + _RAMP + (1.0,) * 111 + _RAMP[::-1] + (0.0,) * 56

# High-band spectral enhancement gains from mbelib-neo.
HIGH_BAND_GAIN_IMBE: float = 1.25892541
HIGH_BAND_GAIN_AMBE: float = 1.33352143

# Adaptive smoothing & repeat defaults (core/mbe_adaptive.c).
DEFAULT_LOCAL_ENERGY: float = 75000.0
MIN_LOCAL_ENERGY: float = 10000.0
DEFAULT_AMPLITUDE_THRESHOLD: int = 20480
MAX_FRAME_REPEATS: int = 4

# Float PCM clipping bounds (core/mbe_pcm_convert.c & core/mbelib.c).
MBE_FLOAT_MAX_HEADROOM: float = (32767.0 * 0.95) / 7.0
MBE_FLOAT_MAX_FULL_SCALE: float = 32767.0 / 7.0
MBE_FLOAT_MIN_FULL_SCALE: float = -32768.0 / 7.0


def print_version() -> str:
    """Return the reference mbelib-neo version string."""
    return MBELIB_VERSION


def max_frame_repeats() -> int:
    """Return the maximum consecutive frame repeats before muting."""
    return MAX_FRAME_REPEATS
