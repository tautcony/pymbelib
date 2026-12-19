"""TIA-102 / mbelib-neo adaptive spectral smoothing (core/mbe_adaptive.c)."""

from __future__ import annotations

import math

from .const import DEFAULT_AMPLITUDE_THRESHOLD, MIN_LOCAL_ENERGY
from .parms import MbeParms

_LOCAL_ENERGY_ALPHA: float = 0.95
_LOCAL_ENERGY_BETA: float = 0.05
_ERROR_THRESHOLD_ENTRY: float = 0.0125
_ERROR_THRESHOLD_LOW: float = 0.005
_ADAPTIVE_GAIN: float = 45.255
_ADAPTIVE_EXPONENT: float = 277.26
_ADAPTIVE_ALT: float = 1.414
_AMPLITUDE_BASE: int = 6000
_AMPLITUDE_PENALTY_PER_ERROR: int = 300


def apply_adaptive_smoothing(cur_mp: MbeParms, prev_mp: MbeParms) -> None:
    """Apply TIA-102 / mbelib-neo adaptive spectral smoothing to ``cur_mp``.

    Ported from ``mbelib-neo/src/core/mbe_adaptive.c``. Smooths spectral
    magnitudes and caps amplitude spikes when channel error rates rise.
    """
    L = cur_mp.L
    if L <= 0:
        return

    frame_energy = 0.0
    for l in range(1, L + 1):
        m = cur_mp.Ml[l]
        if math.isfinite(m) and m > 0.0:
            frame_energy += m * m

    local_energy = _LOCAL_ENERGY_ALPHA * prev_mp.local_energy + _LOCAL_ENERGY_BETA * frame_energy
    if local_energy < MIN_LOCAL_ENERGY:
        local_energy = MIN_LOCAL_ENERGY
    cur_mp.local_energy = local_energy

    er = cur_mp.error_rate
    if er > _ERROR_THRESHOLD_ENTRY:
        thresh = max(
            1000,
            _AMPLITUDE_BASE - _AMPLITUDE_PENALTY_PER_ERROR * cur_mp.error_count_total,
        )
    elif er > _ERROR_THRESHOLD_LOW:
        t = (er - _ERROR_THRESHOLD_LOW) / (_ERROR_THRESHOLD_ENTRY - _ERROR_THRESHOLD_LOW)
        thresh = int(DEFAULT_AMPLITUDE_THRESHOLD * (1.0 - t) + _AMPLITUDE_BASE * t)
    else:
        thresh = DEFAULT_AMPLITUDE_THRESHOLD
    cur_mp.amplitude_threshold = thresh

    if er > _ERROR_THRESHOLD_LOW or cur_mp.error_count_total > 0:
        exp_arg = -_ADAPTIVE_EXPONENT * max(0.0, er - _ERROR_THRESHOLD_LOW)
        gain_factor = _ADAPTIVE_GAIN * math.exp(exp_arg)
        energy_ratio = math.sqrt(local_energy / max(frame_energy, 1.0))
        scale = min(1.0, max(1.0 / _ADAPTIVE_ALT, min(gain_factor, energy_ratio)))
        if scale < 1.0:
            for l in range(1, L + 1):
                cur_mp.Ml[l] *= scale

    max_amp = float(cur_mp.amplitude_threshold)
    for l in range(1, L + 1):
        if cur_mp.Ml[l] > max_amp:
            cur_mp.Ml[l] = max_amp
