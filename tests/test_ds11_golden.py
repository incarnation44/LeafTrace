"""Execute all 55 synthetic DS-11 golden cases and enforce algorithmic invariants."""
from __future__ import annotations

import numpy as np

from leaftrace.core import analyze_rgb_array, load_profile
from tools.synth.ds11_golden import build_ds11_cases


def test_ds11_55_golden_cases() -> None:
    """Verify invariants, expected grades/counts/QC flags, and determinism across DS-11."""
    profile = load_profile()
    cases = build_ds11_cases()
    assert len(cases) == 55

    by_id = {}
    for case in cases:
        res = analyze_rgb_array(
            case.rgb,
            profile,
            file_path=f"synth://{case.case_id}.png",
            sample_id=case.case_id,
            run_id="ds11_test",
        )
        by_id[case.case_id] = res
        assert res.status == case.expected_status, f"{case.case_id}: status={res.status}"

        if res.status == "no_leaf":
            assert res.ratio_pct is None
            assert res.ratio_lo is None
            assert res.ratio_hi is None
            assert res.grade is None
            assert res.lesion_count == 0
        else:
            assert res.leaf_px > 0
            assert 0 <= res.lesion_px <= res.leaf_px
            assert res.ratio_lo is not None
            assert res.ratio_pct is not None
            assert res.ratio_hi is not None
            assert res.ratio_lo <= res.ratio_pct <= res.ratio_hi
            assert res.grade is not None

        if case.expected_grade is not None:
            assert res.grade == case.expected_grade, f"{case.case_id}: grade={res.grade}"
        if case.min_lesion_count is not None:
            assert res.lesion_count >= case.min_lesion_count, (
                f"{case.case_id}: count={res.lesion_count} < {case.min_lesion_count}"
            )
        if case.max_lesion_count is not None:
            assert res.lesion_count <= case.max_lesion_count, (
                f"{case.case_id}: count={res.lesion_count} > {case.max_lesion_count}"
            )
        for flag in case.required_qc_flags:
            assert flag in res.qc_flags, f"{case.case_id}: missing QC {flag} in {res.qc_flags}"
        if case.expected_work_size is not None:
            assert (res.work_w, res.work_h) == case.expected_work_size

    # Determinism check across repeated runs
    repeat = analyze_rgb_array(
        cases[3].rgb, profile, file_path="synth://repeat.png", run_id="ds11_repeat"
    )
    first = by_id[cases[3].case_id]
    assert repeat.leaf_px == first.leaf_px
    assert repeat.lesion_px == first.lesion_px
    assert np.isclose(repeat.ratio_pct or 0.0, first.ratio_pct or 0.0)
