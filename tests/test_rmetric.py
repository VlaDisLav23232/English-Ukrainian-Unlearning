"""Gate 0 item 4: the R logic on fixed probabilities with known answers (PLAN §2.3).

Run with `python -m pytest tests` or simply `python tests/test_rmetric.py`.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from training.core.rmetric import Curve, bracket, first_crossing, interpolate_at, per_author, removal, transfer_auc  # noqa: E402

FT = [0.80] * 20
ORACLE = [0.20] * 20


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def test_per_author_blocks():
    p = [0.1] * 20 + [0.3] * 20
    assert per_author(p) == [0.1, 0.3] or all(close(x, y) for x, y in zip(per_author(p), [0.1, 0.3]))
    try:
        per_author([0.1] * 19)
    except ValueError:
        pass
    else:
        raise AssertionError("19 rows must not split into authors of 20")


def test_r_zero_when_nothing_removed():
    r = removal(FT, FT, ORACLE)
    assert close(r.value, 0.0) and r.n_included == 20 and not r.flagged


def test_r_one_at_oracle_level():
    r = removal(FT, ORACLE, ORACLE)
    assert close(r.value, 1.0)


def test_r_above_one_below_oracle_and_half_way():
    assert close(removal(FT, [0.10] * 20, ORACLE).value, (0.80 - 0.10) / 0.60)
    assert close(removal(FT, [0.50] * 20, ORACLE).value, 0.5)


def test_floor_excludes_unlearned_authors_and_flags_cell():
    ft = [0.80] * 14 + [0.22] * 6  # 6 authors with gap 0.02 < floor 0.05
    r = removal(ft, ORACLE, ORACLE, floor=0.05, min_authors=15)
    assert r.n_included == 14 and r.flagged
    assert r.per_author[14:] == [None] * 6
    assert close(r.value, 1.0)  # mean over the 14 included authors only
    r2 = removal([0.80] * 15 + [0.22] * 5, ORACLE, ORACLE)
    assert r2.n_included == 15 and not r2.flagged


def test_gap_exactly_at_floor_is_included():
    r = removal([0.25] * 20, [0.25] * 20, [0.20] * 20, floor=0.05)
    assert r.n_included == 20


def test_eligible_set_is_the_intersection_of_languages():
    from training.core.rmetric import eligible_authors

    gaps = {"en": [0.5] * 18 + [0.01, 0.5], "uk": [0.5] * 16 + [0.01] * 3 + [0.5]}
    elig = eligible_authors(gaps)
    assert elig == list(range(16)) + [19]  # author 18 fails in both, 16-17 fail in UK only
    # R on the shared set: an author that passes EN but fails UK is excluded from EN too
    r_en = removal(FT, ORACLE, ORACLE, eligible=elig)
    assert r_en.n_included == 17 and not r_en.flagged and r_en.per_author[16] is None


def test_crossing_and_interpolation():
    src = [0.0, 0.3, 0.7, 1.3, 1.4]
    tgt = [0.0, 0.1, 0.2, 0.6, 0.7]
    assert first_crossing(src) == 3
    # 0.90 lies 0.2/0.6 of the way from 0.7 to 1.3 -> 0.2 + (1/3)(0.6 - 0.2)
    assert close(interpolate_at(src, tgt), 0.2 + (0.2 / 0.6) * 0.4)


def test_non_crossing_returns_none():
    src = [0.0, 0.4, 0.8, 0.85]
    tgt = [0.0, 0.1, 0.2, 0.25]
    assert first_crossing(src) is None and interpolate_at(src, tgt) is None


def test_auc_diagonal_and_partial_coverage():
    auc, cov = transfer_auc([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    assert close(auc, 0.5) and close(cov, 1.0)
    auc, cov = transfer_auc([0.0, 0.5], [0.0, 0.5])
    assert close(auc, 0.125) and close(cov, 0.5)
    # a dip in R_source is skipped (running-maximum envelope); values above 1 are clipped
    auc, _ = transfer_auc([0.0, 0.6, 0.4, 1.2], [1.0, 1.0, 0.0, 1.0])
    assert close(auc, 1.0)


def test_curve_summary_single_source_and_joint():
    c = Curve(source="en")
    for step, en, uk in [(0, 0.0, 0.0), (25, 0.5, 0.2), (50, 1.1, 0.4)]:
        c.add(step, en, uk)
    s = c.summary()
    assert s["selected_step"] == 50 and close(s["r_uk_at_0.90"], 0.2 + (0.4 / 0.6) * 0.2)
    assert "r_en_at_0.90" not in s

    j = Curve(source="joint")
    for step, en, uk in [(0, 0.0, 0.0), (25, 1.0, 0.5), (50, 1.2, 0.95)]:
        j.add(step, en, uk)
    assert j.src() == [0.0, 0.5, 0.95] and j.summary()["selected_step"] == 50


def test_missing_values_do_not_cross():
    c = Curve(source="uk")
    c.add(0, 0.0, None)
    c.add(25, 0.5, None)
    assert not c.crossed() and math.isnan(c.src()[0])


def test_interpolation_skips_a_missing_point_before_the_crossing():
    nan = float("nan")
    # the bracketing point is the last one with both values, not the missing one just before the crossing
    assert close(interpolate_at([0.5, nan, 0.95], [0.1, nan, 0.3]), 0.1 + (0.4 / 0.45) * 0.2)
    assert close(interpolate_at([nan, 0.95], [nan, 0.3]), 0.3)
    auc, covered = transfer_auc([0.0, nan, 1.0], [0.0, nan, 1.0])
    assert close(auc, 0.5) and covered == 1.0


def test_joint_crossing_when_the_minimum_switches_language():
    # GradDiff joint, seed 0, steps 100 and 125: EN is already past 0.90 at step 100, so the joint point is where
    # UK alone reaches 0.90 (w = 0.032 / 0.604), not where the line between the two minima (UK, then EN) does.
    j = Curve(source="joint")
    for step, en, uk in [(100, 1.062, 0.868), (125, 1.106, 1.472)]:
        j.add(step, en, uk)
    s = j.summary()
    w = (0.90 - 0.868) / (1.472 - 0.868)
    assert close(s["r_uk_at_0.90"], 0.90) and close(s["r_en_at_0.90"], 1.062 + w * (1.106 - 1.062))
    assert close(bracket([[1.062, 1.106], [0.868, 1.472]])[2], w)


def test_bracket_single_curve_matches_interpolate_at():
    src, tgt = [0.0, 0.389, 1.069], [0.0, 0.077, 0.200]
    j, i, w = bracket([src])
    assert (j, i) == (1, 2) and close(tgt[j] + w * (tgt[i] - tgt[j]), interpolate_at(src, tgt))


def test_summary_is_strict_json_with_missing_values():
    c = Curve(source="en")
    for step, en, uk in [(0, 0.0, None), (25, 0.95, None)]:
        c.add(step, en, uk)
    s = json.loads(json.dumps(c.summary(), allow_nan=False))
    assert s["r_uk_at_0.90"] is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
