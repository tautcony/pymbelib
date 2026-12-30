"""MBE parameter state, lifecycle helpers, and spectral amplitude enhancement."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from struct import Struct

from .const import DEFAULT_AMPLITUDE_THRESHOLD, DEFAULT_LOCAL_ENERGY


@dataclass
class MbeParms:
    """Vocoder frame parameter state mirroring ``mbe_parms`` in ``mbelib-neo``."""

    w0: float = 0.09278
    L: int = 30
    K: int = 10
    Vl: list[int] = field(default_factory=lambda: [0] * 57)
    Ml: list[float] = field(default_factory=lambda: [0.0] * 57)
    log2Ml: list[float] = field(default_factory=lambda: [0.0] * 57)
    PHIl: list[float] = field(default_factory=lambda: [0.0] * 57)
    PSIl: list[float] = field(default_factory=lambda: [0.0] * 57)
    gamma: float = 0.0
    un: int = 0
    repeat_count: int = 0
    local_energy: float = DEFAULT_LOCAL_ENERGY
    amplitude_threshold: int = DEFAULT_AMPLITUDE_THRESHOLD
    error_rate: float = 0.0
    error_count_total: int = 0
    error_count4: int = 0
    muting_threshold: float = 0.05
    swn: int = 0
    tone_phase: int = 0
    tone_phase2: int = 0
    phase_correction: bool = True
    dstar_error_level: float = 0.0

    @property
    def repeat(self) -> int:
        """Backward-compatible alias for :attr:`repeat_count`."""
        return self.repeat_count

    @repeat.setter
    def repeat(self, value: int) -> None:
        self.repeat_count = value


def reset_adaptive_smoothing(mp: MbeParms) -> None:
    """Reset adaptive smoothing and error tracking fields on ``mp``."""
    mp.local_energy = DEFAULT_LOCAL_ENERGY
    mp.amplitude_threshold = DEFAULT_AMPLITUDE_THRESHOLD
    mp.error_rate = 0.0
    mp.dstar_error_level = 0.0
    mp.error_count_total = 0
    mp.error_count4 = 0
    mp.repeat_count = 0


def init_mbe_parms(
    cur_mp: MbeParms,
    prev_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
) -> None:
    """Reset signal state in all buffers, preserving phase correction from prev_mp."""
    prev_mp.w0 = 0.09278
    prev_mp.L = 30
    prev_mp.K = 10
    prev_mp.gamma = 0.0
    for l in range(57):
        prev_mp.Ml[l] = 0.0
        prev_mp.Vl[l] = 0
        prev_mp.log2Ml[l] = 0.0
        prev_mp.PHIl[l] = 0.0
        prev_mp.PSIl[l] = math.pi / 2.0
    prev_mp.un = 0
    prev_mp.swn = 0
    prev_mp.tone_phase = 0
    prev_mp.tone_phase2 = 0
    prev_mp.muting_threshold = 0.05
    reset_adaptive_smoothing(prev_mp)
    copy_mbe_parms(prev_mp, cur_mp)
    copy_mbe_parms(prev_mp, prev_mp_enhanced)


def copy_mbe_parms(src: MbeParms, dst: MbeParms) -> None:
    """Copy all vocoder parameters from ``src`` into ``dst``."""
    dst.w0 = src.w0
    dst.L = src.L
    dst.K = src.K
    dst.Vl[:] = src.Vl
    dst.Ml[:] = src.Ml
    dst.log2Ml[:] = src.log2Ml
    dst.PHIl[:] = src.PHIl
    dst.PSIl[:] = src.PSIl
    dst.gamma = src.gamma
    dst.un = src.un
    dst.repeat_count = src.repeat_count
    dst.local_energy = src.local_energy
    dst.amplitude_threshold = src.amplitude_threshold
    dst.error_rate = src.error_rate
    dst.dstar_error_level = src.dstar_error_level
    dst.error_count_total = src.error_count_total
    dst.error_count4 = src.error_count4
    dst.muting_threshold = src.muting_threshold
    dst.swn = src.swn
    dst.tone_phase = src.tone_phase
    dst.tone_phase2 = src.tone_phase2
    dst.phase_correction = src.phase_correction


def move_mbe_parms(cur_mp: MbeParms, prev_mp: MbeParms) -> None:
    """Advance ``cur_mp`` into ``prev_mp`` (alias of :func:`copy_mbe_parms`)."""
    copy_mbe_parms(cur_mp, prev_mp)


def last_mbe_parms(cur_mp: MbeParms, prev_mp: MbeParms) -> None:
    """Copy ``prev_mp`` into ``cur_mp`` for frame repeat concealment."""
    copy_mbe_parms(prev_mp, cur_mp)


use_last_mbe_parms = last_mbe_parms


_FLOAT = Struct("f")


def _float32(value: float) -> float:
    """Match the separate binary32 roundings used for upstream decisions."""
    return float(_FLOAT.unpack(_FLOAT.pack(value))[0])


_DECAY = _float32(0.95)


def update_error_stats(
    mp: MbeParms,
    total_errors: int,
    c4_errors: int = 0,
    *,
    rate_scale: float = 0.000365,
) -> None:
    """Update IIR bit-error rate and frame error counters on ``mp``."""
    mp.error_count_total = total_errors
    mp.error_count4 = c4_errors
    previous = _float32(_DECAY * _float32(mp.error_rate))
    increment = _float32(_float32(rate_scale) * total_errors)
    mp.error_rate = _float32(previous + increment)


def spectral_amp_enhance_with_rm0(cur_mp: MbeParms, *, high_band_gain: float = 1.0) -> float:
    """Apply spectral amplitude enhancement and return the pre-enhancement ``Rm0``.

    Matches ``mbe_spectralAmpEnhance`` in ``mbelib-neo``:
    - Sanitizes negative / NaN / Inf ``Ml[1..L]`` to ``0.0``.
    - Uses overflow-safe normalization ``r = Rm1 / Rm0`` and ``M_l / sqrt(Rm0)``.
    - Applies optional high-band boost ``high_band_gain`` (``1.0`` preserves
      total spectral energy; IMBE uses ``1.25892541``, AMBE uses ``1.33352143``).
    """
    L = cur_mp.L
    w0 = cur_mp.w0
    Ml = cur_mp.Ml

    for l in range(1, L + 1):
        m = Ml[l]
        if not math.isfinite(m) or m < 0.0:
            Ml[l] = 0.0

    rm0 = 0.0
    rm1 = 0.0
    for l in range(1, L + 1):
        m2 = Ml[l] * Ml[l]
        rm0 += m2
        rm1 += math.cos(w0 * l) * m2

    if rm0 <= 0.0:
        return 0.0

    r = rm1 / rm0
    denom = 1.0 - r * r
    if denom <= 1e-12:
        return rm0

    inv_sqrt_rm0 = 1.0 / math.sqrt(rm0)
    sum_enhanced_sq = 0.0
    for l in range(1, L + 1):
        m = Ml[l]
        if m == 0.0:
            continue
        cos_w0l = math.cos(w0 * l)
        num_ratio = 1.0 + r * r - 2.0 * r * cos_w0l
        if num_ratio <= 0.0 or w0 <= 0.0:
            weight = 1.0
        else:
            t1 = (0.96 * math.pi * num_ratio) / (w0 * denom)
            weight = math.sqrt(m * inv_sqrt_rm0) * (t1**0.25)
            if weight > 1.2:
                weight = 1.2
            elif weight < 0.5:
                weight = 0.5
        if high_band_gain != 1.0 and (w0 * l) > (math.pi * 0.5):
            weight *= high_band_gain
        Ml[l] = m * weight
        sum_enhanced_sq += Ml[l] * Ml[l]

    if sum_enhanced_sq > 0.0:
        scale = math.sqrt(rm0 / sum_enhanced_sq)
        for l in range(1, L + 1):
            Ml[l] *= scale

    return rm0


def spectral_amp_enhance(cur_mp: MbeParms, *, high_band_gain: float = 1.0) -> None:
    """Apply spectral amplitude enhancement in-place to ``cur_mp``."""
    spectral_amp_enhance_with_rm0(cur_mp, high_band_gain=high_band_gain)
