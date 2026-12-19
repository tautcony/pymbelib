"""Compare two benchmark_decode JSON reports, optionally failing on slower cases."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import Any


def _schema_version(report: dict[str, Any]) -> int:
    return int(report.get("schema", 1))


def measurements(report: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    schema = _schema_version(report)
    for row in report["results"]:
        phase = "on" if row["phase_correction"] else "off"
        if schema >= 2:
            scenario = row["scenario"]
            key = f"{row['codec']}/{scenario}/{phase}"
        else:
            key = f"{row['codec']}/{row['input']}/{phase}"
        us = float(row["median_us"])
        if key in values or not isfinite(us) or us <= 0:
            raise ValueError(f"Duplicate or invalid measurement: {key}")
        values[key] = us
    if not values:
        raise ValueError("Empty report")
    return values


def _check_input_digests(before: dict[str, Any], after: dict[str, Any]) -> None:
    if _schema_version(before) < 2:
        return

    def _digests(report: dict[str, Any]) -> dict[str, str]:
        return {
            f"{row['codec']}/{row['scenario']}/{'on' if row['phase_correction'] else 'off'}": str(
                row.get("input_digest", "")
            )
            for row in report["results"]
        }

    old_d = _digests(before)
    new_d = _digests(after)
    for key, digest in old_d.items():
        if key in new_d and digest != new_d[key]:
            raise ValueError(f"Input digest mismatch for {key}: {digest} vs {new_d[key]}")


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    before_schema = _schema_version(before)
    after_schema = _schema_version(after)
    if before_schema != after_schema:
        raise ValueError(
            f"Incompatible report schema: {before_schema} vs {after_schema}; "
            "re-collect both reports with the same benchmark script"
        )
    fields: tuple[str, ...] = ("python", "platform", "rounds", "frames_per_round")
    if before_schema >= 2:
        fields = (*fields, "seed", "uvquality")
    for field in fields:
        if before[field] != after[field]:
            raise ValueError(f"Incompatible {field}: {before[field]} vs {after[field]}")
    old, new = measurements(before), measurements(after)
    if old.keys() != new.keys():
        missing = sorted(old.keys() - new.keys())
        extra = sorted(new.keys() - old.keys())
        raise ValueError(f"Different benchmark cases (missing={missing}, extra={extra})")
    _check_input_digests(before, after)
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
            json.loads(args.baseline.read_text(encoding="utf-8")),
            json.loads(args.candidate.read_text(encoding="utf-8")),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    for case, change in sorted(changes.items(), key=lambda item: -item[1]):
        print(f"{case:36} {change:+8.2f}%")
    if limit is not None and max(changes.values()) > limit:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
