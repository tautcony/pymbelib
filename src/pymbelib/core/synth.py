"""Speech, silence, and comfort-noise synthesis."""

from __future__ import annotations

import math
import random

from .const import MBE_FLOAT_MAX_HEADROOM, WS
from .parms import MbeParms, copy_mbe_parms, spectral_amp_enhance
from .pcm import float_to_short

# Comfort noise constants (Java Random 48-bit LCG).
_LCG_MULTIPLIER: int = 0x5DEECE66D
_LCG_ADDEND: int = 0xB
_LCG_MASK: int = (1 << 48) - 1
_COMFORT_NOISE_AMPLITUDE: float = (0.003 * 32767.0) / 7.0

# Voiced phase-regeneration kernel parameters (core/mbelib.c).
_PHASE_KERNEL_HALF_LEN: int = 19
_PHASE_KERNEL_SCALE: float = 0.44
_PHASE_KERNEL_EXTRAP: float = 0.72
_PHASE_MIN_MAG: float = 1e-6
_PHASE_WEIGHTS = tuple(_PHASE_KERNEL_EXTRAP**d for d in range(_PHASE_KERNEL_HALF_LEN + 1))

# Skip zero window taps and reuse the sample offsets in each harmonic.
_CURRENT_WINDOW = tuple((n, float(n), WS[n]) for n in range(160) if WS[n])
_PREVIOUS_WINDOW = tuple((n, float(n), WS[n + 160]) for n in range(160) if WS[n + 160])
_VOICED_WINDOW = tuple((n, t - 160.0, w) for n, t, w in _CURRENT_WINDOW)


def synthesize_silence_f() -> list[float]:
    """Return 160 samples of float silence."""
    return [0.0] * 160


def synthesize_silence() -> list[int]:
    """Return 160 samples of int16 silence."""
    return [0] * 160


def synthesize_comfort_noise_f(mp: MbeParms | None = None) -> list[float]:
    """Synthesize 160 samples of low-level comfort noise matching ``mbelib-neo``.

    Uses a 48-bit Java-compatible LCG persisted in ``mp.swn`` when ``mp`` is
    provided, with amplitude ``(0.003 * 32767.0) / 7.0``.
    """
    state = (mp.swn & _LCG_MASK) if mp is not None else 0
    out = [0.0] * 160
    for n in range(160):
        state = (state * _LCG_MULTIPLIER + _LCG_ADDEND) & _LCG_MASK
        u = ((state >> 24) / 8388608.0) - 1.0
        out[n] = u * _COMFORT_NOISE_AMPLITUDE
    if mp is not None:
        mp.swn = state
    return out


def synthesize_comfort_noise(mp: MbeParms | None = None) -> list[int]:
    """Synthesize 160 samples of int16 comfort noise."""
    return float_to_short(synthesize_comfort_noise_f(mp))


def _regenerate_voiced_phases(cur_mp: MbeParms, prev_mp: MbeParms) -> None:
    """Accumulate phases in PSIl and optionally blend neighboring voiced phases in PHIl."""
    L = cur_mp.L
    w0 = cur_mp.w0
    prev_w0 = prev_mp.w0
    Ml = cur_mp.Ml

    for l in range(1, L + 1):
        cur_mp.PSIl[l] = prev_mp.PSIl[l] + (w0 + prev_w0) * l * 80.0
        cur_mp.PHIl[l] = cur_mp.PSIl[l]

    if cur_mp.phase_correction and L >= 8:
        cos = math.cos
        sin = math.sin
        hypot = math.hypot
        atan2 = math.atan2
        Vl = cur_mp.Vl
        PSIl = cur_mp.PSIl
        PHIl = cur_mp.PHIl
        weights = _PHASE_WEIGHTS
        min_mag = _PHASE_MIN_MAG
        active: list[tuple[int, float, float, float]] = []
        for k in range(1, L + 1):
            m_k = Ml[k]
            if Vl[k] and m_k > min_mag:
                phi = PSIl[k]
                active.append((k, m_k, cos(phi), sin(phi)))
        if active:
            blend_keep = 1.0 - _PHASE_KERNEL_SCALE
            blend_reg = _PHASE_KERNEL_SCALE
            half_len = _PHASE_KERNEL_HALF_LEN
            for l, _m_l, _c_l, _s_l in active:
                lo = l - half_len
                hi = l + half_len
                acc_re = 0.0
                acc_im = 0.0
                for k, m_k, c_k, s_k in active:
                    if k < lo:
                        continue
                    if k > hi:
                        break
                    w = weights[l - k if l >= k else k - l] * m_k
                    acc_re += w * c_k
                    acc_im += w * s_k
                mag = hypot(acc_re, acc_im)
                if mag > min_mag:
                    reg_phi = atan2(acc_im, acc_re)
                    PHIl[l] = blend_keep * PSIl[l] + blend_reg * reg_phi


def _mix_unvoiced(
    out: list[float],
    window: tuple[tuple[int, float, float], ...],
    oscillators: list[tuple[float, float, float]],
) -> None:
    """Accumulate each sample locally, preserving oscillator order and rounding."""
    cos = math.cos
    for n, t, w in window:
        sample = out[n]
        if w == 1.0:
            for amp, phase, freq in oscillators:
                sample += amp * cos(phase + freq * t)
        else:
            for amp, phase, freq in oscillators:
                sample += w * amp * cos(phase + freq * t)
        out[n] = sample


def synthesize_speech_f(
    cur_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    uvquality: int = 3,
    rng: random.Random | None = None,
    *,
    high_band_gain: float = 1.0,
) -> list[float]:
    """Synthesize 160 float PCM samples (20 ms @ 8 kHz) from MBE parameters.

    Includes Nyquist harmonic guards (``w0 * l < pi``), voiced phase
    regeneration, unvoiced band-limited noise oscillators, ``1/7`` scaling,
    and headroom clipping.
    """
    if not 1 <= uvquality <= 64:
        uvquality = 3

    cur_enh = MbeParms()
    copy_mbe_parms(cur_mp, cur_enh)
    spectral_amp_enhance(cur_enh, high_band_gain=high_band_gain)

    _regenerate_voiced_phases(cur_enh, prev_mp_enhanced)

    L = cur_enh.L
    prev_L = prev_mp_enhanced.L
    w0 = cur_enh.w0
    prev_w0 = prev_mp_enhanced.w0
    Vl = cur_enh.Vl
    prev_Vl = prev_mp_enhanced.Vl
    Ml = cur_enh.Ml
    prev_Ml = prev_mp_enhanced.Ml
    PHIl = cur_enh.PHIl
    prev_PHIl = prev_mp_enhanced.PHIl

    out = [0.0] * 160

    cos = math.cos
    interpolate = abs(w0 - prev_w0) < 0.1 * w0
    max_L = max(L, prev_L)
    two_pi = 2.0 * math.pi
    for l in range(1, max_L + 1):
        cur_voiced = l <= L and Vl[l] == 1 and (w0 * l) < math.pi
        prev_voiced = l <= prev_L and prev_Vl[l] == 1 and (prev_w0 * l) < math.pi

        if not cur_voiced and not prev_voiced:
            continue

        c_m = Ml[l] if cur_voiced else 0.0
        p_m = prev_Ml[l] if prev_voiced else 0.0

        if cur_voiced and prev_voiced and interpolate:
            d_m = (c_m - p_m) / 160.0
            half_dw = 0.5 * ((w0 - prev_w0) * l / 160.0)
            base_w = prev_w0 * l
            phi0 = prev_PHIl[l]
            for n in range(160):
                amp = p_m + d_m * n
                phase = phi0 + (base_w + half_dw * n) * n
                out[n] += amp * cos(phase)
        else:
            if prev_voiced:
                pw0l = prev_w0 * l
                p_phi = prev_PHIl[l]
                for n, t, w in _PREVIOUS_WINDOW:
                    out[n] += w * p_m * cos(p_phi + pw0l * t)
            if cur_voiced:
                cw0l = w0 * l
                c_phi = PHIl[l]
                for n, t, w in _VOICED_WINDOW:
                    out[n] += w * c_m * cos(c_phi + cw0l * t)

    uv_scale = 1.0 / math.sqrt(uvquality)
    uniform = rng.uniform if rng is not None else random.uniform
    for count, voiced, magnitudes, fundamental, window in (
        (L, Vl, Ml, w0, _CURRENT_WINDOW),
        (prev_L, prev_Vl, prev_Ml, prev_w0, _PREVIOUS_WINDOW),
    ):
        oscillators = []
        for l in range(1, count + 1):
            if voiced[l] == 0 and magnitudes[l] > 0.0 and (fundamental * l) < math.pi:
                amp = magnitudes[l] * uv_scale
                for q in range(uvquality):
                    freq = fundamental * (l + (q + 0.5) / uvquality - 0.5)
                    if freq <= 0.0 or freq >= math.pi:
                        continue
                    oscillators.append((amp, uniform(-1.0, 1.0) * two_pi, freq))

                # Bound temporary storage even at maximum uvquality.
                if len(oscillators) >= 128:
                    _mix_unvoiced(out, window, oscillators)
                    oscillators.clear()
        if oscillators:
            _mix_unvoiced(out, window, oscillators)

    inv_seven = 1.0 / 7.0
    clip_lim = MBE_FLOAT_MAX_HEADROOM
    for n in range(160):
        v = out[n] * inv_seven
        if v > clip_lim:
            v = clip_lim
        elif v < -clip_lim:
            v = -clip_lim
        out[n] = v

    copy_mbe_parms(cur_enh, prev_mp_enhanced)
    return out


def synthesize_speech(
    cur_mp: MbeParms,
    prev_mp_enhanced: MbeParms,
    uvquality: int = 3,
    rng: random.Random | None = None,
    *,
    high_band_gain: float = 1.0,
) -> list[int]:
    """Synthesize 160 signed 16-bit PCM samples from MBE parameters."""
    return float_to_short(
        synthesize_speech_f(
            cur_mp,
            prev_mp_enhanced,
            uvquality=uvquality,
            rng=rng,
            high_band_gain=high_band_gain,
        )
    )
