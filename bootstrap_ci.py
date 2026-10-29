"""
bootstrap_ci.py

Confidence intervals for the clonotype/cell metrics, resampled at the unit
that is actually independent.

Why not bootstrap cells
-----------------------
The 3,990 labelled cells carry only 118 independent labels -- every cell of a
clone shares one TCR and therefore one ground truth. Resampling cells would
treat a 243-cell clone as 243 observations and return an interval roughly
sqrt(3990/118) ~ 5.8x too narrow. So the cluster bootstrap here resamples
CLONOTYPES with replacement and carries each clone's cells along with it. That
is true for the cell-level metrics too: a cell-level AUC computed on clonal
data still has only 118 independent units behind it.

Macro metrics are averages over patients, so their variability lives at the
patient level; those resample the 9 PATIENTS with replacement instead.

Thresholds are refit inside every draw
--------------------------------------
Fisher-Jenks is estimated from the data, so an accuracy interval that holds the
threshold fixed understates the uncertainty. Each bootstrap draw refits the
break on its own resampled scores. The intervals this produces are wider, and
honest about the threshold instability rather than hiding it.
"""
import numpy as np
import pandas as pd

import clonotype_metrics as cm

N_BOOT = 2000
SEED = 0


# The rates reported for every (unit, route). Kept in one place so the point
# estimate and its bootstrap interval can never be computed from different
# metric sets. "sensitivity" and "recall" are the same quantity; only one is
# emitted, and the figure names both.
RATE_KEYS = ("accuracy", "balanced_accuracy", "precision", "sensitivity",
             "specificity", "f1", "mcc", "gmean")


def block_metrics(prefix, y, score, call):
    """Every metric for one unit: the two threshold-free ranking numbers, then
    the rates read at `call`. Prefixed so clonotype and cell blocks coexist in
    one flat row."""
    r = cm.ranking_metrics(y, score)
    out = {f"{prefix}_auc_pooled": r["auc"], f"{prefix}_pr_auc": r["pr_auc"]}
    c = cm.counts_and_rates(y, call)
    out.update({f"{prefix}_{k}": c[k] for k in RATE_KEYS})
    out[f"{prefix}_acc"] = c["accuracy"]      # legacy name, kept for the older figures
    out.update({f"{prefix}_{k}": c[k] for k in ("TP", "FP", "TN", "FN")})
    return out


def fast_auc(y, s):
    """Rank-based AUC (Mann-Whitney U). Same value as roc_auc_score, but cheap
    enough to call a few hundred thousand times. NaN when single-class."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


class Resampler:
    """Pre-indexes one arm's out-of-fold predictions so a draw is pure numpy."""

    def __init__(self, oof, clono_col="clonotype_id", patient_col="held_out_patient"):
        oof = oof.reset_index(drop=True)
        self.cell_score = oof["P_TR"].to_numpy(float)
        self.cell_y = oof["y_true"].to_numpy(int)

        codes, self.clones = pd.factorize(oof[clono_col], sort=True)
        self.n_clones = len(self.clones)
        # cell positions belonging to each clone, so a draw is a gather
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(self.n_clones + 1))
        self.clone_cells = [order[bounds[i]:bounds[i + 1]] for i in range(self.n_clones)]

        g = oof.groupby(codes)
        self.clone_score = g["P_TR"].mean().to_numpy(float)
        self.clone_y = g["y_true"].first().to_numpy(int)
        self.clone_patient = g[patient_col].first().to_numpy()
        self.patients = np.unique(self.clone_patient)
        self.cell_patient = oof[patient_col].to_numpy()
        # Route 1 replaces a cell's score with its clone's mean; keep that
        # broadcast copy so the macro draw can score both routes.
        self.cell_clone_score = self.clone_score[codes]

    # ---- one draw, clonotype level
    def draw_clones(self, rng):
        return rng.integers(0, self.n_clones, self.n_clones)

    def cells_of(self, pick):
        return np.concatenate([self.clone_cells[i] for i in pick])


def _metrics_for_draw(R, pick):
    """Every pooled metric for one clonotype resample, both routes."""
    cs, cy = R.clone_score[pick], R.clone_y[pick]
    cells = R.cells_of(pick)
    xs, xy = R.cell_score[cells], R.cell_y[cells]

    # Route 1: average -> break on the clones -> broadcast to cells
    thr1 = cm.fj_threshold(cs)
    rep = np.repeat(np.arange(len(pick)), [len(R.clone_cells[i]) for i in pick])
    out = block_metrics("clono", cy, cs, (cs >= thr1).astype(int))
    out.update(block_metrics("r1_cell", xy, cs[rep], (cs[rep] >= thr1).astype(int)))

    # Route 2: break on the raw cells, no aggregation
    thr2 = cm.fj_threshold(xs)
    out.update(block_metrics("r2_cell", xy, xs, (xs >= thr2).astype(int)))
    return out


def _macro_for_draw(R, pats):
    """Macro AUCs for one PATIENT resample -- macro averages over patients, so
    that is where its variability lives."""
    cl, ce1, ce2 = [], [], []
    for p in pats:
        m = R.clone_patient == p
        if m.sum() and len(np.unique(R.clone_y[m])) == 2:
            cl.append(fast_auc(R.clone_y[m], R.clone_score[m]))
        mc = R.cell_patient == p
        if mc.sum() and len(np.unique(R.cell_y[mc])) == 2:
            ce1.append(fast_auc(R.cell_y[mc], R.cell_clone_score[mc]))
            ce2.append(fast_auc(R.cell_y[mc], R.cell_score[mc]))
    mean = lambda v: float(np.mean(v)) if v else np.nan
    return {"clono_auc_macro": mean(cl),
            "r1_cell_auc_macro": mean(ce1),
            "r2_cell_auc_macro": mean(ce2)}


def bootstrap(oof, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    """Percentile CIs for every metric. Returns {metric: (lo, hi)}."""
    R = Resampler(oof)
    rng = np.random.default_rng(seed)

    pooled = [_metrics_for_draw(R, R.draw_clones(rng)) for _ in range(n_boot)]
    macro = [_macro_for_draw(R, rng.choice(R.patients, len(R.patients), replace=True))
             for _ in range(n_boot)]

    ci = {}
    for rows in (pooled, macro):
        df = pd.DataFrame(rows)
        for col in df.columns:
            v = df[col].dropna().to_numpy()
            ci[col] = ((np.nanpercentile(v, 100 * alpha / 2),
                        np.nanpercentile(v, 100 * (1 - alpha / 2)))
                       if len(v) else (np.nan, np.nan))
    return ci
