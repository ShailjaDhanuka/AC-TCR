#!/usr/bin/env python
"""
tests/test_thresholds.py -- unit tests for the classification rule.

No data files, no model, no network: these run in under a second and are the
first thing to run after touching actcr/thresholds.py.

The Fisher-Jenks boundary tests exist because of a real defect. The earlier
pipeline compared `score >= jenks_breaks(x, 2)[1]`, and that break value is
the MAXIMUM OF THE LOWER CLASS, so the comparison moved it into the upper
class and made the lower class one element too small. It misclassified one
clonotype and one cell in the n=118 training data, always in the same
direction. test_break_matches_jenks_optimum would have caught it.

Run:  python tests/test_thresholds.py
      pytest tests/test_thresholds.py        (if pytest is installed)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from actcr.thresholds import (SINGLETON_PREFIX, SOURCE_COL, SOURCE_SINGLETON,
                              SOURCE_TCR, TOP_FRACTION, UNIT_COL,
                              classify_with_clonotypes,  # noqa: E402
                              classify_without_clonotypes, clonotype_scores,
                              fj_break_raw, fj_threshold, top_fraction_score)

SEP = np.array([0.10, 0.12, 0.15, 0.20, 0.22, 0.80, 0.82, 0.85, 0.90])


def _brute_force_split(x):
    """The Jenks optimum by exhaustive search: the lower-class size that
    minimises total within-class sum of squares."""
    x = np.sort(np.asarray(x, float))
    best = None
    for k in range(1, len(x)):
        lo, hi = x[:k], x[k:]
        ss = ((lo - lo.mean()) ** 2).sum() + ((hi - hi.mean()) ** 2).sum()
        if best is None or ss < best[0]:
            best = (ss, k)
    return best[1]


# ---------------------------------------------------------------------------
# Fisher-Jenks
# ---------------------------------------------------------------------------
def test_raw_break_is_max_of_lower_class():
    """Documents jenkspy's convention, which is the thing that misled the
    earlier code. If this ever fails, jenkspy changed and fj_threshold's
    correction has to be revisited."""
    assert fj_break_raw(SEP) == 0.22, fj_break_raw(SEP)


def test_threshold_is_min_of_upper_class():
    assert fj_threshold(SEP) == 0.80, fj_threshold(SEP)


def test_break_matches_jenks_optimum():
    """`score >= fj_threshold` must reproduce the optimal split exactly, for
    the obvious case and for a spread of random ones."""
    thr = fj_threshold(SEP)
    assert int((SEP < thr).sum()) == _brute_force_split(SEP) == 5

    rng = np.random.default_rng(0)
    for i in range(200):
        n = int(rng.integers(5, 60))
        x = np.concatenate([rng.normal(0.25, 0.08, n), rng.normal(0.75, 0.08, n)])
        x = np.clip(x, 0, 1)
        thr = fj_threshold(x)
        assert int((x < thr).sum()) == _brute_force_split(x), f"draw {i}"


def test_old_convention_was_off_by_one():
    """The specific defect, pinned so it cannot come back."""
    old = (SEP >= fj_break_raw(SEP)).sum()      # what the old code did
    new = (SEP >= fj_threshold(SEP)).sum()      # what this package does
    assert old == new + 1 == 5


def test_degenerate_inputs():
    assert fj_threshold([]) == 0.5
    assert fj_threshold([0.3, 0.3]) == 0.3          # <3 distinct -> median
    assert fj_threshold([0.2, 0.4]) == 0.30000000000000004 or \
        abs(fj_threshold([0.2, 0.4]) - 0.3) < 1e-9
    assert np.isfinite(fj_threshold([0.1, 0.1, 0.1, 0.9]))


def test_nan_is_ignored_not_propagated():
    with_nan = np.concatenate([SEP, [np.nan, np.nan]])
    assert fj_threshold(with_nan) == fj_threshold(SEP)


# ---------------------------------------------------------------------------
# Top-fraction aggregation
# ---------------------------------------------------------------------------
def test_top_fraction_always_takes_at_least_one_cell():
    """The rule the user asked for: never fewer than one cell per clonotype,
    whatever the clone size or the fraction."""
    for n in range(1, 200):
        for f in (0.01, 0.05, 0.25, 0.5, 1.0):
            k = max(1, int(np.ceil(n * f)))
            assert k >= 1
            v = np.linspace(0, 1, n)
            assert top_fraction_score(v, f) == v[-k:].mean()


def test_top_fraction_counts():
    """Rounded UP: 1-4 cells -> 1, 5-8 -> 2, 9-12 -> 3."""
    expect = {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 8: 2, 9: 3, 12: 3, 13: 4, 122: 31}
    for n, k in expect.items():
        assert max(1, int(np.ceil(n * TOP_FRACTION))) == k, n


def test_top_fraction_of_singleton_is_the_cell():
    assert top_fraction_score([0.73]) == 0.73


def test_full_fraction_is_the_plain_mean():
    v = np.array([0.1, 0.4, 0.9, 0.3])
    assert abs(top_fraction_score(v, 1.0) - v.mean()) < 1e-12


def test_top_fraction_is_never_below_the_mean():
    rng = np.random.default_rng(1)
    for _ in range(200):
        v = rng.random(int(rng.integers(1, 80)))
        assert top_fraction_score(v) >= v.mean() - 1e-12


def test_top_fraction_ignores_order():
    rng = np.random.default_rng(2)
    v = rng.random(37)
    assert abs(top_fraction_score(v) - top_fraction_score(rng.permutation(v))) < 1e-12


# ---------------------------------------------------------------------------
# End-to-end routes
# ---------------------------------------------------------------------------
def _toy():
    """Three clonotypes: one clearly reactive, two clearly not."""
    return pd.DataFrame({
        "cell_id": [f"c{i}" for i in range(12)],
        "clonotype_id": (["A"] * 6) + (["B"] * 4) + (["C"] * 2),
        "patient": ["p1"] * 10 + ["p2"] * 2,
        "P_TR": [0.9, 0.85, 0.8, 0.2, 0.15, 0.1,     # A: half high
                 0.12, 0.10, 0.09, 0.08,             # B: all low
                 0.05, 0.04],                        # C: all low
    })


def test_clonotype_route_shape_and_broadcast():
    cells, clono, thr = classify_with_clonotypes(_toy())
    assert len(clono) == 3
    assert set(clono.columns) >= {"clonotype_id", "clonotype_score", "n_cells",
                                  "n_cells_averaged", "call"}
    assert list(clono.sort_values("clonotype_id").n_cells) == [6, 4, 2]
    assert list(clono.sort_values("clonotype_id").n_cells_averaged) == [2, 1, 1]
    # every cell of a clonotype gets the same call
    for _, g in cells.groupby("clonotype_id"):
        assert g.reactivity_call.nunique() == 1
    assert cells.loc[cells.clonotype_id == "A", "reactivity_call"].iloc[0] == "Reactive"
    assert cells.loc[cells.clonotype_id == "B", "reactivity_call"].iloc[0] == "Bystander"


def test_clonotype_route_uses_top_quartile_not_mean():
    """Clonotype A is [.9 .85 .8 .2 .15 .1]: mean 0.500, top quartile (2 of 6
    cells, rounded up) 0.875. The rule has to be reading the latter."""
    _, clono, _ = classify_with_clonotypes(_toy())
    a = clono.set_index("clonotype_id").loc["A"]
    assert abs(a.mean_all_cells - 0.5) < 1e-9, a.mean_all_cells
    assert abs(a.clonotype_score - 0.875) < 1e-9, a.clonotype_score


def test_cell_without_a_clonotype_becomes_a_one_cell_clonotype():
    """A cell with no TCR is its own clonotype, scored on its own score.

    It must leave clonotype A (so A loses that cell), appear as its own row
    in the clonotype table, and come back with a real call -- never NaN,
    which downstream `.eq("Reactive")` would silently file as bystander.
    """
    df = _toy()
    df.loc[0, "clonotype_id"] = np.nan
    own = float(df.loc[0, "P_TR"])
    cells, clono, thr = classify_with_clonotypes(df)

    assert cells.reactivity_call.notna().all()
    assert cells.loc[0, SOURCE_COL] == SOURCE_SINGLETON
    assert (cells.loc[cells.index != 0, SOURCE_COL] == SOURCE_TCR).all()
    assert str(cells.loc[0, UNIT_COL]).startswith(SINGLETON_PREFIX)

    # scored on its own score, exactly as a real size-1 clonotype would be
    assert abs(cells.loc[0, "clonotype_score"] - own) < 1e-12
    row = clono.set_index(UNIT_COL).loc[cells.loc[0, UNIT_COL]]
    assert row.n_cells == 1 and row.n_cells_averaged == 1
    assert abs(row.clonotype_score - own) < 1e-12
    assert pd.isna(row["clonotype_id"])          # no real id to report

    # and it is called by the same break as everything else
    expected = "Reactive" if own >= thr else "Bystander"
    assert cells.loc[0, "reactivity_call"] == expected

    # the clonotype it left is one cell smaller, and it is counted in the break
    assert clono.set_index(UNIT_COL).loc["A"].n_cells == 5
    assert len(clono) == 4


def test_singleton_cells_count_towards_the_break():
    """The break is fitted on the singletons too, not just the real clones."""
    df = _toy()
    df.loc[[0, 1, 2], "clonotype_id"] = np.nan
    _, clono_on, _ = classify_with_clonotypes(df)
    _, clono_off, _ = classify_with_clonotypes(df, singleton_no_tcr=False)
    assert len(clono_on) == len(clono_off) + 3


def test_singleton_no_tcr_false_restores_the_old_behaviour():
    df = _toy()
    df.loc[0, "clonotype_id"] = np.nan
    cells, clono, _ = classify_with_clonotypes(df, singleton_no_tcr=False)
    assert pd.isna(cells.loc[0, "reactivity_call"])
    assert clono.set_index(UNIT_COL).loc["A"].n_cells == 5


def test_no_tcr_route_calls_every_cell_on_its_own_score():
    cells, thr = classify_without_clonotypes(_toy())
    assert cells.reactivity_call.notna().all()
    high = cells[cells.P_TR >= thr].reactivity_call.unique()
    assert list(high) == ["Reactive"]
    # unlike the clonotype route, one clonotype can now be split
    assert cells[cells.clonotype_id == "A"].reactivity_call.nunique() == 2


def test_no_clonotypes_at_all_is_a_clear_error():
    df = _toy()
    df["clonotype_id"] = np.nan
    try:
        classify_with_clonotypes(df)
    except ValueError as e:
        assert "--no-tcr" in str(e)
    else:
        raise AssertionError("expected a ValueError naming --no-tcr")


def test_clonotype_scores_carries_extra_columns():
    out = clonotype_scores(_toy(), extra={"patient": "patient"})
    assert "patient" in out.columns
    assert out.set_index("clonotype_id").loc["C", "patient"] == "p2"


# ---------------------------------------------------------------------------
def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:                        # noqa: BLE001
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
            failed.append(name)
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
