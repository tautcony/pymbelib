"""Measure traceable memory usage, peak bytes, and GC activity across decoder lifecycles."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import subprocess
import tracemalloc
from typing import Any

from benchmark_decode import CODECS, DEFAULT_SEED, DEFAULT_UVQUALITY, build_scenario_inputs
import pymbelib


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _gc_counts() -> list[int]:
    return list(gc.get_count())


def _top_diff_lines(
    before: tracemalloc.Snapshot, after: tracemalloc.Snapshot, limit: int = 10
) -> list[dict[str, Any]]:
    stats = after.compare_to(before, "lineno")
    rows: list[dict[str, Any]] = []
    for stat in stats[:limit]:
        if stat.size_diff <= 0:
            continue
        frame = stat.traceback[0]
        rows.append(
            dict(
                file=frame.filename,
                line=frame.lineno,
                size_diff_bytes=stat.size_diff,
                count_diff=stat.count_diff,
            )
        )
    return rows


def run_memory_benchmark(
    codec_name: str,
    scenario: str,
    instances: int,
    frames_per_instance: int,
    sample_every: int,
    *,
    phase_correction: bool = True,
    seed: int = DEFAULT_SEED,
    uvquality: int = DEFAULT_UVQUALITY,
) -> dict[str, Any]:
    codec = CODECS[codec_name]
    input_kind, inputs, _ = build_scenario_inputs(codec, scenario)
    if not inputs:
        raise ValueError(f"Empty input stream for {codec_name}/{scenario}")

    def _decode_one(dec: Any, item: Any) -> None:
        if input_kind == "data":
            dec.decode_data(item)
        elif input_kind == "hard":
            dec.decode_frame(item)
        elif input_kind == "soft":
            dec.decode_soft_frame(item)
        elif input_kind == "repeat_mute":
            bits, errs, errs2 = item
            dec.decode_data(bits, errs=errs, errs2=errs2)

    gc.collect()
    tracemalloc.start()
    try:
        # Phase 1: decoder creation
        snap_before_create = tracemalloc.take_snapshot()
        decoders = [
            codec.decoder(uvquality=uvquality, seed=seed + idx, phase_correction=phase_correction)
            for idx in range(instances)
        ]
        gc.collect()
        snap_after_create = tracemalloc.take_snapshot()
        create_cur, create_peak = tracemalloc.get_traced_memory()
        create_diff = sum(
            s.size_diff for s in snap_after_create.compare_to(snap_before_create, "lineno")
        )

        # Warmup one full input cycle per instance without storing outputs.
        for dec in decoders:
            for item in inputs:
                _decode_one(dec, item)

        gc.collect()
        tracemalloc.reset_peak()
        snap_steady_start = tracemalloc.take_snapshot()
        start_cur, _ = tracemalloc.get_traced_memory()
        gc_start = _gc_counts()

        # Phase 2: steady-state round-robin decoding
        total_frames = instances * frames_per_instance
        samples: list[dict[str, Any]] = []
        n_inputs = len(inputs)
        for step in range(1, total_frames + 1):
            inst_idx = (step - 1) % instances
            frame_idx = ((step - 1) // instances) % n_inputs
            _decode_one(decoders[inst_idx], inputs[frame_idx])
            if sample_every and (step % sample_every == 0 or step == total_frames):
                cur_b, peak_b = tracemalloc.get_traced_memory()
                samples.append(
                    dict(
                        frame=step,
                        current_bytes=cur_b,
                        peak_bytes=peak_b,
                        gc_counts=_gc_counts(),
                    )
                )

        steady_cur, steady_peak = tracemalloc.get_traced_memory()
        gc.collect()
        snap_steady_end = tracemalloc.take_snapshot()
        steady_post_gc_cur, _ = tracemalloc.get_traced_memory()
        top_growth = _top_diff_lines(snap_steady_start, snap_steady_end)

        # Flag if 3 consecutive sample windows strictly increase in live bytes.
        monotonic_growth_warning = False
        if len(samples) >= 4:
            cur_series = [s["current_bytes"] for s in samples]
            for i in range(len(cur_series) - 3):
                if cur_series[i] < cur_series[i + 1] < cur_series[i + 2] < cur_series[i + 3]:
                    monotonic_growth_warning = True
                    break

        # Phase 3: destruction and GC reclamation
        decoders.clear()
        gc.collect()
        after_destroy_cur, _ = tracemalloc.get_traced_memory()
        gc_end = _gc_counts()
    finally:
        tracemalloc.stop()

    return dict(
        codec=codec_name,
        scenario=scenario,
        phase_correction=phase_correction,
        instances=instances,
        frames_per_instance=frames_per_instance,
        total_frames=total_frames,
        sample_every=sample_every,
        create_net_bytes=create_diff,
        create_per_instance_bytes=create_diff / instances,
        create_current_bytes=create_cur,
        create_peak_bytes=create_peak,
        steady_start_bytes=start_cur,
        steady_end_bytes=steady_cur,
        steady_post_gc_bytes=steady_post_gc_cur,
        steady_peak_bytes=steady_peak,
        steady_net_diff_bytes=steady_post_gc_cur - start_cur,
        destroy_post_gc_bytes=after_destroy_cur,
        gc_counts_start=gc_start,
        gc_counts_end=gc_end,
        monotonic_growth_warning=monotonic_growth_warning,
        samples=samples,
        top_growth_lines=top_growth,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=CODECS, default="ambe2400")
    parser.add_argument("--scenario", default="soft_single_error")
    parser.add_argument("--instances", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--frames", type=int, default=10_000, help="frames per instance")
    parser.add_argument("--sample-every", type=int, default=1_000)
    parser.add_argument("--no-phase-correction", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--uvquality", type=int, default=DEFAULT_UVQUALITY)
    parser.add_argument("--json", type=Path, help="write memory report as JSON")
    args = parser.parse_args()
    if args.frames < 1 or args.sample_every < 1 or any(n < 1 for n in args.instances):
        parser.error("instances, frames, and sample-every must be positive")

    results: list[dict[str, Any]] = []
    print("instances  frames  create/inst(B)  steady_net(B)  peak(B)  destroy(B)  warn")
    for n in args.instances:
        row = run_memory_benchmark(
            args.codec,
            args.scenario,
            n,
            args.frames,
            args.sample_every,
            phase_correction=not args.no_phase_correction,
            seed=args.seed,
            uvquality=args.uvquality,
        )
        results.append(row)
        print(
            f"{n:9} {row['total_frames']:7} {row['create_per_instance_bytes']:15.1f} "
            f"{row['steady_net_diff_bytes']:14} {row['steady_peak_bytes']:8} "
            f"{row['destroy_post_gc_bytes']:11}  {row['monotonic_growth_warning']}"
        )

    if args.json:
        report = dict(
            schema=1,
            note=(
                "tracemalloc covers traceable Python allocations only; "
                "snapshot diffs measure net live bytes rather than cumulative per-frame allocations."
            ),
            python=platform.python_version(),
            platform=platform.platform(),
            commit=_git_commit(),
            module_file=str(Path(pymbelib.__file__).resolve()),
            codec=args.codec,
            scenario=args.scenario,
            results=results,
        )
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
