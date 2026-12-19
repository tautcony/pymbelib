"""Generate SHA-256 numerical regression digests for D-STAR and synthetic streams."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
from typing import Any

from benchmark_decode import CODECS, DEFAULT_SEED, DEFAULT_UVQUALITY, build_scenario_inputs
from benchmark_dstar import DEFAULT_RECORDING, split_frames
from pymbelib import Ambe2400Decoder, float_to_short
from pymbelib.ambe.dstar import unpack_dstar_bytes

REGRESSION_SCENARIOS = (
    "data",
    "hard",
    "soft",
    "soft_single_error",
    "soft_erasure",
    "soft_burst_recovery",
)
DEFAULT_BASELINE_PATH = Path(__file__).with_name("regression_baseline.json")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _frame_energy(samples: list[float], pcm: list[int], index: int) -> float:
    if not all(map(math.isfinite, samples)):
        raise AssertionError(f"Non-finite audio at frame {index}")
    if float_to_short(samples) != pcm:
        raise AssertionError(f"Float and int16 decoders disagree at frame {index}")
    return math.fsum(x * x for x in samples)


def digest_dstar_stream(
    frames: list[bytes],
    drop_every: int,
    phase_correction: bool,
    *,
    seed: int = DEFAULT_SEED,
    uvquality: int = DEFAULT_UVQUALITY,
) -> dict[str, Any]:
    d_int = Ambe2400Decoder(uvquality=uvquality, seed=seed, phase_correction=phase_correction)
    d_flt = Ambe2400Decoder(uvquality=uvquality, seed=seed, phase_correction=phase_correction)
    h_pcm = hashlib.sha256()
    energies: list[float] = []
    h_meta = hashlib.sha256()
    counts: Counter[str] = Counter()
    for i, frame in enumerate(frames):
        if drop_every and i % drop_every >= drop_every - 4:
            ri_d = d_int.decode_data([0] * 49, errs=4, errs2=4)
            rf_d = d_flt.decode_data_f([0] * 49, errs=4, errs2=4)
            status_i, status_f = ri_d.status, rf_d.status
            samples_i, samples_f = ri_d.samples, rf_d.samples
            c0, tot = 0, 0
        else:
            unpacked = unpack_dstar_bytes(frame)
            ri_f = d_int.decode_dstar_bytes(frame)
            rf_f = d_flt.decode_frame_f(unpacked)
            status_i, status_f = ri_f.status, rf_f.status
            samples_i, samples_f = ri_f.samples, rf_f.samples
            c0, tot = ri_f.c0_errors, ri_f.total_errors
        if status_i != status_f:
            raise AssertionError(f"Status mismatch at frame {i}: {status_i!r} vs {status_f!r}")
        if len(samples_i) != 160 or len(samples_f) != 160:
            raise AssertionError(f"Length mismatch at frame {i}")
        h_pcm.update(struct.pack("<160h", *samples_i))
        energies.append(_frame_energy(samples_f, samples_i, i))
        h_meta.update(f"{i}:{status_i}:{c0}:{tot};".encode())
        counts[status_i or "ok"] += 1
    return dict(
        frames=len(frames),
        pcm_sha256=h_pcm.hexdigest(),
        float_rms=math.sqrt(math.fsum(energies) / (len(energies) * 160)),
        meta_sha256=h_meta.hexdigest(),
        statuses=dict(sorted(counts.items())),
    )


def digest_codec_scenario(
    codec_name: str,
    scenario: str,
    phase_correction: bool,
    *,
    seed: int = DEFAULT_SEED,
    uvquality: int = DEFAULT_UVQUALITY,
) -> dict[str, Any]:
    codec = CODECS[codec_name]
    kind, inputs, _ = build_scenario_inputs(codec, scenario)
    d_int = codec.decoder(uvquality=uvquality, seed=seed, phase_correction=phase_correction)
    d_flt = codec.decoder(uvquality=uvquality, seed=seed, phase_correction=phase_correction)
    h_pcm = hashlib.sha256()
    energies: list[float] = []
    h_meta = hashlib.sha256()
    for i, inp in enumerate(inputs):
        if kind == "data":
            ri_d = d_int.decode_data(inp)
            rf_d = d_flt.decode_data_f(inp)
            status_i, status_f = ri_d.status, rf_d.status
            samples_i, samples_f = ri_d.samples, rf_d.samples
            c0, tot = 0, 0
        elif kind == "hard":
            ri_f = d_int.decode_frame(inp)
            rf_f = d_flt.decode_frame_f(inp)
            status_i, status_f = ri_f.status, rf_f.status
            samples_i, samples_f = ri_f.samples, rf_f.samples
            c0, tot = ri_f.c0_errors, ri_f.total_errors
        else:
            ri_f = d_int.decode_soft_frame(inp)
            rf_f = d_flt.decode_soft_frame_f(inp)
            status_i, status_f = ri_f.status, rf_f.status
            samples_i, samples_f = ri_f.samples, rf_f.samples
            c0, tot = ri_f.c0_errors, ri_f.total_errors
        if status_i != status_f:
            raise AssertionError(
                f"{codec_name}/{scenario} status mismatch at frame {i}: {status_i!r} vs {status_f!r}"
            )
        if len(samples_i) != 160 or len(samples_f) != 160:
            raise AssertionError(f"{codec_name}/{scenario} length mismatch at frame {i}")
        h_pcm.update(struct.pack("<160h", *samples_i))
        energies.append(_frame_energy(samples_f, samples_i, i))
        h_meta.update(f"{i}:{status_i}:{c0}:{tot};".encode())
    return dict(
        frames=len(inputs),
        pcm_sha256=h_pcm.hexdigest(),
        float_rms=math.sqrt(math.fsum(energies) / (len(energies) * 160)),
        meta_sha256=h_meta.hexdigest(),
    )


def build_baseline(
    recording_path: Path = DEFAULT_RECORDING,
    *,
    seed: int = DEFAULT_SEED,
    uvquality: int = DEFAULT_UVQUALITY,
) -> dict[str, Any]:
    raw = recording_path.read_bytes()
    frames = split_frames(raw)
    dstar_refs: dict[str, Any] = {}
    for drop in (0, 50):
        for phase in (True, False):
            key = f"drop{drop}_phase{'on' if phase else 'off'}"
            dstar_refs[key] = digest_dstar_stream(
                frames, drop, phase, seed=seed, uvquality=uvquality
            )
    codec_refs: dict[str, Any] = {}
    for name in CODECS:
        for scenario in REGRESSION_SCENARIOS:
            for phase in (True, False):
                key = f"{name}/{scenario}/{'on' if phase else 'off'}"
                codec_refs[key] = digest_codec_scenario(
                    name, scenario, phase, seed=seed, uvquality=uvquality
                )
    return dict(
        baseline_commit=_git_commit(),
        seed=seed,
        uvquality=uvquality,
        recording_sha256=hashlib.sha256(raw).hexdigest(),
        dstar=dstar_refs,
        codecs=codec_refs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=DEFAULT_RECORDING)
    parser.add_argument("--output", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--uvquality", type=int, default=DEFAULT_UVQUALITY)
    args = parser.parse_args()
    report = build_baseline(args.recording, seed=args.seed, uvquality=args.uvquality)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
