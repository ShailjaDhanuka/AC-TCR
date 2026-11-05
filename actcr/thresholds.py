"""
actcr.thresholds -- the classification rule, in one place.

The rule
--------
1. The model scores every cell: P_TR in [0, 1].
2. Each clonotype is summarised by the mean of its top quartile of cells,
   rounded up, never fewer than one cell.
3. A Fisher-Jenks 2-class natural break is fitted to those clonotype scores.
4. Clonotypes above the break are Reactive; the call is broadcast back to
   every cell of the clonotype.

Without TCR data there is no clonotype to aggregate over, so steps 2-4
collapse to a Fisher-Jenks break on the cell scores themselves. That is what
`--no-tcr` selects, and it is the only part of the pipeline it changes: the
11-gene model has no clonal feature, so the SCORES are identical either way.

Why the top quartile
--------------------
Reactivity is a property of the TCR and is shared by every cell carrying it.
The 11-gene score is a property of the cell's activation state and is not. In
clonotypes of >= 8 cells a median 59% of cells in reactive clones clear the
cell-level break, against 10% in bystander clones (random forest; 52% / 6% for
the elastic net). A reactive clone is therefore roughly half quiet cells and a
bystander clone is almost entirely quiet, so averaging ALL cells dilutes one
class and not the other. Taking the top fraction asks whether a clonotype
CONTAINS an activated subpopulation rather than whether it is activated on
average.

The quartile sits above the highest bystander upper quartile (23%) and below
the lowest reactive lower quartile (29%) across both models, and a sweep of
the fraction from 0.05 to 1.00 is flat for f <= 0.33 and declines steadily
above it. See to_delete_later/labelling_method_test_2026-11-02/.

The Fisher-Jenks boundary convention -- read this before changing it
--------------------------------------------------------------------
`jenkspy.jenks_breaks(x, n_classes=2)` returns [min, boundary, max], where
`boundary` is the LARGEST VALUE OF THE LOWER CLASS -- not the smallest of the
upper class. Comparing `score >= boundary` therefore puts that value into the
upper class and makes the lower class one element too small:

    x = [0.10 0.12 0.15 0.20 0.22 | 0.80 0.82 0.85 0.90]
    jenks_breaks(x, 2)      -> [0.1, 0.22, 0.9]
    x >= 0.22               -> lower class of 4   WRONG
    x >  0.22               -> lower class of 5   matches the Jenks optimum

Earlier revisions of this project used `>=` against that raw break, which
silently misclassified the single highest-scoring member of the lower class
on every call (one clonotype and one cell in the n=118 training data; it cost
0.0085 of clonotype accuracy for the random forest).

`fj_threshold` here returns the SMALLEST VALUE OF THE UPPER CLASS, so the
natural `score >= threshold` is exact. `fj_break_raw` returns jenkspy's own
value for anyone comparing against the old numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "TOP_FRACTION",
    "fj_break_raw",
    "fj_threshold",
    "top_fraction_score",
    "clonotype_scores",
    "classify_with_clonotypes",
    "classify_without_clonotypes",
]

TOP_FRACTION = 0.25
REACTIVE, BYSTANDER = "Reactive", "Bystander"


# ---------------------------------------------------------------------------
# Fisher-Jenks
# ---------------------------------------------------------------------------
def _jenks_lower_max(vals: np.ndarray) -> float:
    """Largest value of the lower class under a 2-class Fisher-Jenks split.

    jenkspy is used when installed so results match it bit for bit. For
    n_classes=2 the optimum is exact and cheap without it: minimise the total
    within-class sum of squared deviations over every split of the sorted
    values, which prefix sums turn into one O(n) scan.
    """
    try:
        import jenkspy
        return float(jenkspy.jenks_breaks(vals, n_classes=2)[1])
    except ImportError:
        pass
    x = np.sort(vals)
    n = len(x)
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    i = np.arange(1, n)                       # size of the lower class
    ss_lo = c2[i] - c1[i] ** 2 / i
    ss_hi = (c2[n] - c2[i]) - (c1[n] - c1[i]) ** 2 / (n - i)
    return float(x[i[np.argmin(ss_lo + ss_hi)] - 1])


def fj_break_raw(scores) -> float:
    """jenkspy's own break value: the maximum of the LOWER class.

    Use `fj_threshold` for classifying. This exists so older outputs, which
    compared `>=` against this value, remain reproducible.
    """
    vals = np.asarray(pd.Series(scores).dropna().values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.5
    if len(np.unique(vals)) < 3:
        return float(np.median(vals))
    return _jenks_lower_max(vals)


def fj_threshold(scores) -> float:
    """2-class Fisher-Jenks break, returned so that `score >= threshold` is
    exactly the upper class: the SMALLEST value of the upper class.

    Degenerate inputs (fewer than 3 distinct values) fall back to the median,
    which splits the data as evenly as a single cut can.
    """
    vals = np.asarray(pd.Series(scores).dropna().values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.5
    if len(np.unique(vals)) < 3:
        return float(np.median(vals))
    lower_max = _jenks_lower_max(vals)
    upper = vals[vals > lower_max]
    if upper.size == 0:                       # every value in the lower class
        return float(np.nextafter(lower_max, np.inf))
    return float(upper.min())


# ---------------------------------------------------------------------------
# Clonotype aggregation
# ---------------------------------------------------------------------------
def top_fraction_score(values, fraction: float = TOP_FRACTION) -> float:
    """Mean of the highest-scoring `fraction` of one clonotype's cells.

    The count is rounded UP and is never below 1, so a clonotype of any size
    -- a singleton included -- gets a score. At f=0.25: 1 cell for clones of
    1-4, 2 for 5-8, 3 for 9-12, and so on.
    """
    v = np.sort(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(v.size * fraction)))
    return float(v[-k:].mean())


def clonotype_scores(cells: pd.DataFrame, score_col: str = "P_TR",
                     clonotype_col: str = "clonotype_id",
                     fraction: float = TOP_FRACTION,
                     extra: dict | None = None) -> pd.DataFrame:
    """One row per clonotype: its top-fraction score, cell count and how many
    cells that score averaged. `extra` names obs columns to carry through by
    taking the first value within each clonotype (e.g. the patient).
    """
    g = cells.groupby(clonotype_col, observed=True)
    agg = {"n_cells": (score_col, "size"),
           "mean_all_cells": (score_col, "mean")}
    for out_col, src in (extra or {}).items():
        agg[out_col] = (src, "first")
    out = g.agg(**agg).reset_index()
    out["clonotype_score"] = g[score_col].apply(
        lambda v: top_fraction_score(v.values, fraction)).values
    out["n_cells_averaged"] = np.maximum(
        1, np.ceil(out["n_cells"] * fraction)).astype(int)
    return out


# ---------------------------------------------------------------------------
# The two classification routes
# ---------------------------------------------------------------------------
def _degenerate(frac: float, threshold: float, unit: str) -> bool:
    if 0.0 < frac < 1.0:
        return False
    print(f"WARNING: Fisher-Jenks break is degenerate at {unit} level "
          f"(threshold={threshold:.4f} calls {frac:.0%} Reactive) -- usually a "
          f"large tied point-mass in the score distribution. Falling back to "
          f"a fixed 0.5 cut.")
    return True


def classify_with_clonotypes(cells: pd.DataFrame, score_col: str = "P_TR",
                             clonotype_col: str = "clonotype_id",
                             fraction: float = TOP_FRACTION,
                             extra: dict | None = None):
    """Top-fraction score per clonotype, Fisher-Jenks on those, call broadcast
    back to the cells.

    Returns (cells_with_calls, clonotypes, threshold). `cells` gains
    `clonotype_score` and `reactivity_call`; `clonotypes` gains `call`.
    Cells whose clonotype is NaN get no call (NaN) -- they are not silently
    pooled into a pseudo-clone.
    """
    scored = cells[cells[clonotype_col].notna()]
    if scored.empty:
        raise ValueError(
            f"no cell has a clonotype in column '{clonotype_col}'. Pass "
            f"--no-tcr to classify on cell scores instead.")

    clono = clonotype_scores(scored, score_col, clonotype_col, fraction, extra)
    threshold = fj_threshold(clono["clonotype_score"].values)
    frac = float((clono["clonotype_score"] >= threshold).mean())
    if _degenerate(frac, threshold, "clonotype"):
        threshold = 0.5
    clono["call"] = np.where(clono["clonotype_score"] >= threshold,
                             REACTIVE, BYSTANDER)

    out = cells.copy()
    by_id = clono.set_index(clonotype_col)
    out["clonotype_score"] = out[clonotype_col].map(by_id["clonotype_score"])
    out["reactivity_call"] = out[clonotype_col].map(by_id["call"])

    n_no_tcr = int(out[clonotype_col].isna().sum())
    if n_no_tcr:
        print(f"NOTE: {n_no_tcr} of {len(out)} cells have no clonotype and are "
              f"left uncalled. Use --no-tcr to classify every cell on its own "
              f"score instead.")
    return out, clono, threshold


def classify_without_clonotypes(cells: pd.DataFrame, score_col: str = "P_TR"):
    """Fisher-Jenks straight on the cell scores, for data with no TCR.

    Returns (cells_with_calls, threshold).
    """
    s = pd.Series(cells[score_col].values, index=cells.index)
    threshold = fj_threshold(s)
    frac = float((s >= threshold).mean())
    if _degenerate(frac, threshold, "cell"):
        threshold = 0.5
    out = cells.copy()
    out["reactivity_call"] = np.where(s.values >= threshold, REACTIVE, BYSTANDER)
    return out, threshold
