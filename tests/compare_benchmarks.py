"""Compare two benchmark_decode JSON reports, optionally failing on slower cases."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import Any


def measurements(report: dict[str, Any]) -> dict[str, float]:
    values = {}
    for row in report["results"]:
        phase = "on" if row["phase_correction"] else "off"
        key = f"{row['codec']}/{row['input']}/{phase}"
        us = float(row["median_us"])
        if key in values or not isfinite(us) or us <= 0:
            raise ValueError(f"Duplicate or invalid measurement: {key}")
        values[key] = us
    if not values:
        raise ValueError("Empty report")
    return values


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    for field in ("python", "platform", "rounds", "frames_per_round"):
        if before[field] != after[field]:
            raise ValueError(f"Incompatible {field}: {before[field]} vs {after[field]}")
    old, new = measurements(before), measurements(after)
    if old.keys() != new.keys():
        raise ValueError("Different benchmark cases")
    return {key: (new[key] - us) * 100 / us for key, us in old.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--fail-above", type=float, help="maximum allowed increase in percent")
    args = parser.parse_args()
    limit = args.fail_above
    if limit is not None and (limit < 0 or not isfinite(limit)):
        parser.error("limit must be finite and nonnegative")
    try:
        changes = compare(
            json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text())
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    for case, change in sorted(changes.items(), key=lambda item: -item[1]):
        print(f"{case:24} {change:+8.2f}%")
    if limit is not None and max(changes.values()) > limit:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
