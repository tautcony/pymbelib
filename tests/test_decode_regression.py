"""Full-stream D-STAR audio and multi-codec numerical regression tests."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import math
import os
from typing import Any

import pytest

from benchmark_decode import CODECS
from benchmark_dstar import DEFAULT_RECORDING, split_frames
from generate_regression_digests import (
    DEFAULT_BASELINE_PATH,
    REGRESSION_SCENARIOS,
    _frame_energy,
    digest_codec_scenario,
    digest_dstar_stream,
)

EXPECTED_RECORDING_SHA256 = "0ed9c1317e4e222597d28f293bed91c43b529aefae75dbb2385d69521209a569"


def compare_sample_streams(
    expected: Sequence[Sequence[int]] | Sequence[Sequence[float]],
    actual: Sequence[Sequence[int]] | Sequence[Sequence[float]],
) -> tuple[int, int, float, int] | None:
    """Return (first_frame, first_sample, max_abs_err, diff_count) if streams differ."""
    if len(expected) != len(actual):
        return (min(len(expected), len(actual)), 0, float("inf"), abs(len(expected) - len(actual)))
    first: tuple[int, int] | None = None
    max_err = 0.0
    diffs = 0
    for f_idx, (exp_f, act_f) in enumerate(zip(expected, actual, strict=True)):
        if len(exp_f) != len(act_f):
            return (f_idx, min(len(exp_f), len(act_f)), float("inf"), 1)
        for s_idx, (e, a) in enumerate(zip(exp_f, act_f, strict=True)):
            if e != a:
                diffs += 1
                if first is None:
                    first = (f_idx, s_idx)
                err = abs(float(a) - float(e))
                if err > max_err:
                    max_err = err
    if first is None:
        return None
    return (first[0], first[1], max_err, diffs)


def _load_baseline() -> dict[str, object]:
    return json.loads(DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _assert_regression(key: str, actual: dict[str, Any], expected: dict[str, Any]) -> None:
    # libm rounding varies between platforms. Only the floating-point RMS is approximate.
    rms = pytest.approx(expected["float_rms"], rel=1e-9, abs=1e-10)
    assert actual == {**expected, "float_rms": rms}, f"Regression mismatch for {key}"


def test_sample_diff_reporter_detects_single_sample_change() -> None:
    expected = [[0, 1, 2], [3, 4, 5]]
    actual = [[0, 1, 2], [3, 7, 5]]
    assert compare_sample_streams(expected, expected) is None
    assert compare_sample_streams(expected, actual) == (1, 1, 3.0, 1)


def test_codec_numerical_regression_against_baseline() -> None:
    baseline = _load_baseline()
    codec_refs = baseline["codecs"]
    assert isinstance(codec_refs, dict)
    seed = int(baseline["seed"])  # type: ignore[call-overload]
    uvquality = int(baseline["uvquality"])  # type: ignore[call-overload]
    for name in CODECS:
        for scenario in REGRESSION_SCENARIOS:
            for phase in (True, False):
                key = f"{name}/{scenario}/{'on' if phase else 'off'}"
                expected = codec_refs[key]
                actual = digest_codec_scenario(
                    name, scenario, phase, seed=seed, uvquality=uvquality
                )
                _assert_regression(key, actual, expected)


@pytest.mark.skipif(
    not DEFAULT_RECORDING.exists() and not os.environ.get("CI"),
    reason="Checkout-only D-STAR recording",
)
@pytest.mark.parametrize("drop_every", [0, 50])
@pytest.mark.parametrize("phase_correction", [True, False])
def test_full_dstar_recording_regression(drop_every: int, phase_correction: bool) -> None:
    assert DEFAULT_RECORDING.exists(), f"Missing required recording: {DEFAULT_RECORDING}"
    raw = DEFAULT_RECORDING.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_RECORDING_SHA256
    frames = split_frames(raw)
    assert len(frames) == 2444

    baseline = _load_baseline()
    dstar_refs = baseline["dstar"]
    assert isinstance(dstar_refs, dict)
    key = f"drop{drop_every}_phase{'on' if phase_correction else 'off'}"
    expected = dstar_refs[key]
    actual = digest_dstar_stream(
        frames,
        drop_every,
        phase_correction,
        seed=int(baseline["seed"]),  # type: ignore[call-overload]
        uvquality=int(baseline["uvquality"]),  # type: ignore[call-overload]
    )
    if drop_every == 50:
        assert actual["statuses"] == {"====R": 144, "====RM": 48, "ok": 2252}
    _assert_regression(key, actual, expected)


def test_regression_tolerates_only_float_roundoff() -> None:
    ref = digest_codec_scenario("ambe2400", "data", True)
    rounded = math.nextafter(ref["float_rms"], math.inf)
    _assert_regression("roundoff", dict(ref, float_rms=rounded), ref)
    for field, value in (
        ("float_rms", ref["float_rms"] + 1),
        ("pcm_sha256", "0" * 64),
        ("meta_sha256", "0" * 64),
    ):
        with pytest.raises(AssertionError, match="Regression mismatch"):
            _assert_regression(field, {**ref, field: value}, ref)


def test_float_path_rejects_nonfinite_and_mismatched_samples() -> None:
    with pytest.raises(AssertionError, match="Non-finite"):
        _frame_energy([math.nan], [0], 0)
    with pytest.raises(AssertionError, match="disagree"):
        _frame_energy([1.0], [0], 0)
