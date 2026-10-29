"""
label_routes.py

Two ways to turn per-cell model scores into labels, compared head to head on
the same out-of-fold predictions.

Route 1 -- CLONOTYPE FIRST
  mean P_TR over each clone -> 118 clone scores -> Fisher-Jenks break on those
  118 -> one call per clone -> push the clone's score and call back down to all
  its cells.

Route 2 -- CELL FIRST
  Fisher-Jenks break on the 3,990 cell scores -> one call per cell. No
  averaging anywhere.

Both routes read the SAME LOGO-CV out-of-fold probabilities, so any difference
is the routing alone, never a different model or a different split.

Note on AUC: AUC is threshold-free -- it reads the continuous score and the
true label, so the Fisher-Jenks break never enters it. The two routes differ on
AUC only because Route 1 replaces each cell's own score with its clone's mean.
The break matters for ACCURACY, which is why both are reported.

Feature sets
------------
  12-feature  11 genes + clone_size_norm   (reuses results/model_comparison/
                                            oof_predictions_<arm>.csv)
  11-gene     11 genes only                (trained here, and SAVED)

Output
------
  results/label_routes/oof_11gene_<arm>.csv     per-cell scores, cached
  results/label_routes/label_routes_metrics.csv every metric, long form
  results/label_routes/clonotype_scores_<fs>_<arm>.csv
  results/label_routes/label_routes_cell.png       Route 1 vs Route 2, cell level
  results/label_routes/label_routes_clonotype.png  Route 1's clonotype level

Usage:
  python label_routes.py              # trains the 11-gene half if not cached
  python label_routes.py --reuse      # redraw from cache, no training
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                   # noqa: E402
import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402
from sklearn.metrics import roc_auc_score         # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bootstrap_ci as bci                        # noqa: E402
import clonotype_metrics as cm                    # noqa: E402
import model_comparison_clonotype as mcc          # noqa: E402
import predictcr_style_training as px             # noqa: E402
import training as t                              # noqa: E402

ARMS = ["elasticnet_lr", "random_forest", "xgboost"]
ARM_LABEL = {"elasticnet_lr": "Elastic-net\nLR", "random_forest": "Random\nforest",
             "xgboost": "XGBoost"}
# Same hues as plots_model_comparison.py -- colour follows the learner, so a
# reader carries one mapping across every figure in the manuscript.
ARM_COLOR = {"elasticnet_lr": "#2a78d6", "random_forest": "#1baf7a",
             "xgboost": "#e87ba4"}
FEATURE_SETS = [("12feat", "11 genes + clone_size_norm"),
                ("11gene", "11 genes only")]
CLONO_COL = "clonotype_id"
TEXT, MUTED, GRID = "#1f2328", "#5c6670", "#dde3ea"
H5AD = None


# ---------------------------------------------------------------- metrics
def macro_auc(df, score_col, group_col):
    """Mean AUC over groups that contain both classes. Single-class groups get
    no AUC -- averaging over the ones that have it is what 'macro' means here,
    and it is why the clonotype macro covers 7 patients, not 9."""
    aucs = []
    for _, g in df.groupby(group_col, observed=True):
        if g["y_true"].nunique() == 2:
            aucs.append(roc_auc_score(g["y_true"], g[score_col]))
    return (float(np.mean(aucs)) if aucs else np.nan), len(aucs)


def route1(oof):
    """Clonotype first: average, break on the 118, broadcast back to cells."""
    clono = (oof.groupby(CLONO_COL, observed=True)
                .agg(score=("P_TR", "mean"), y_true=("y_true", "first"),
                     patient=("held_out_patient", "first"), n_cells=("P_TR", "size"))
                .reset_index())
    thr = cm.fj_threshold(clono["score"].values)
    clono["call"] = (clono["score"] >= thr).astype(int)

    cells = oof.merge(clono[[CLONO_COL, "score", "call"]]
                      .rename(columns={"score": "clono_score", "call": "clono_call"}),
                      on=CLONO_COL, how="left")

    cl_macro, n_pt_cl = macro_auc(clono.rename(columns={"score": "s"}), "s", "patient")
    ce_macro, n_pt_ce = macro_auc(cells.rename(columns={"clono_score": "s"}), "s",
                                  "held_out_patient")
    m = bci.block_metrics("clono", clono["y_true"], clono["score"], clono["call"])
    m.update(bci.block_metrics("cell", cells["y_true"], cells["clono_score"],
                               cells["clono_call"]))
    m.update({"clono_auc_macro": cl_macro, "clono_macro_n_patients": n_pt_cl,
              "cell_auc_macro": ce_macro, "cell_macro_n_patients": n_pt_ce,
              "fj_threshold": thr, "n_units": len(clono)})
    return clono, thr, m


def route2(oof):
    """Cell first: break on the 3,990 raw cell scores. No averaging."""
    thr = cm.fj_threshold(oof["P_TR"].values)
    call = (oof["P_TR"] >= thr).astype(int)
    ce_macro, n_pt = macro_auc(oof.rename(columns={"P_TR": "s"}), "s", "held_out_patient")
    m = bci.block_metrics("cell", oof["y_true"], oof["P_TR"], call)
    m.update({"cell_auc_macro": ce_macro, "cell_macro_n_patients": n_pt,
              "fj_threshold": thr, "n_units": len(oof)})
    return thr, m


# ---------------------------------------------------------------- scores
def oof_12feat(arm):
    """The 12-feature run already exists -- model_comparison_clonotype.py uses
    training.py's default CLONAL_FEATURE_COL, so its cached out-of-fold
    predictions ARE the 12-feature ones. Reuse rather than retrain."""
    # The 12-feature comparison is historical: the elastic net on 11 genes is
    # what ships, so these cached predictions moved to the archive with the
    # rest of the 12-feature run. Kept reachable so the figure can be redrawn.
    p = (HERE / "to_delete_later" / "12feature_superseded_2026-10-29" / "results" / "model_comparison"
         / f"oof_predictions_{arm}.csv")
    if not p.exists():
        raise SystemExit(f"missing {p}; run model_comparison_clonotype.py first")
    return pd.read_csv(p)


def oof_11gene(arm, adata, cache_dir, reuse):
    p = cache_dir / f"oof_11gene_{arm}.csv"
    if p.exists():
        return pd.read_csv(p)
    if reuse:
        raise SystemExit(f"--reuse but {p} is missing; run without --reuse once")
    t.CLONAL_FEATURE_COL = None          # -> 11 panel genes only
    X, y, groups, feat = t.build_dataset(adata)
    assert "clone_size_norm" not in feat, "clonal feature leaked into the 11-gene matrix"
    _, oof = mcc.run_logo_cv(arm, X, y, groups)
    oof = px.attach_clonotypes(oof, str(H5AD), CLONO_COL)
    oof.to_csv(p, index=False)           # cached, so this never runs twice
    print(f"  saved {p}")
    return oof


# ---------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb"})


def _bars(ax, res, mkey, routes):
    """One x slot per (feature set, arm); routes sit side by side inside it, so
    the comparison the figure exists to make is adjacent, never split across
    panels. Returns the x of the divider between the two feature sets."""
    centres, labels, x = [], [], 0.0
    divider = None
    for fi, (fs, _fslab) in enumerate(FEATURE_SETS):
        if fi == 1:
            divider = x - 0.42
        for arm in ARMS:
            for j, route in enumerate(routes):
                r = res[(res.arm == arm) & (res.feature_set == fs)
                        & (res.route == route)]
                if r.empty or pd.isna(r.iloc[0][mkey]):
                    continue
                v = float(r.iloc[0][mkey])
                pos = x + j * 0.40
                ax.bar(pos, v, 0.36, color=ARM_COLOR[arm],
                       alpha=1.0 if j == 0 else 0.42,
                       hatch=None if j == 0 else "///",
                       edgecolor="white", linewidth=1.0, zorder=3)
                top = v
                lo_c, hi_c = f"{mkey}_lo", f"{mkey}_hi"
                if lo_c in r and pd.notna(r.iloc[0].get(lo_c)):
                    lo, hi = float(r.iloc[0][lo_c]), float(r.iloc[0][hi_c])
                    ax.errorbar(pos, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]],
                                fmt="none", ecolor=TEXT, elinewidth=1.1,
                                capsize=2.6, capthick=1.1, zorder=4)
                    top = hi
                # Direct value label on every bar: validate_palette flags
                # RF<->XGB at deutan dE 6.1, inside the 6-8 floor band, which
                # is legal only with a secondary encoding. It sits above the
                # whisker, never on it.
                ax.text(pos, top + 0.012, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.6, color=TEXT, rotation=90, zorder=5)
            centres.append(x + 0.20 * (len(routes) - 1))
            labels.append(ARM_LABEL[arm])
            x += 1.15
        x += 0.55
    ax.set_xticks(centres)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_xlim(-0.55, x - 0.75)
    ax.set_ylim(0, 1.16)          # headroom for the whisker + its rotated label
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    # Chance is the reference an AUC is read against; accuracy is read against
    # the majority class (63 of 118 TR = 0.534), close enough that one line
    # serves both without implying false precision.
    ax.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=2)
    if divider is not None:
        ax.axvline(divider, color=GRID, lw=1.3, zorder=1)
    return divider


def _fs_headers(ax, divider):
    """Name the two feature-set blocks under the axis, so the x ticks carry
    only the learner and nothing is read off position alone."""
    lo = ax.get_xlim()[0]
    ax.text((lo + divider) / 2, -0.135, "11 genes + clone_size_norm",
            ha="center", va="top", fontsize=7.8, color=MUTED,
            transform=ax.get_xaxis_transform())
    ax.text((divider + ax.get_xlim()[1]) / 2, -0.135, "11 genes only",
            ha="center", va="top", fontsize=7.8, color=MUTED,
            transform=ax.get_xaxis_transform())


def figure_cell(res, out_png, dpi):
    """Route 1 vs Route 2 at CELL level -- the only unit where both routes
    produce a number, so the only fair head-to-head."""
    _style()
    panels = [("cell_auc_pooled", "Cell AUC (pooled, 3,990 cells)"),
              ("cell_auc_macro", "Cell AUC (macro, per patient)"),
              ("cell_acc", "Cell accuracy (at each route's own FJ break)")]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 6.4))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.73, bottom=0.21, wspace=0.15)
    for ax, (mkey, mlab) in zip(axes, panels):
        d = _bars(ax, res, mkey, ["clonotype_first", "cell_first"])
        _fs_headers(ax, d)
        ax.set_title(mlab, fontsize=10.4, loc="left", pad=8)
        ax.set_ylabel("metric value", fontsize=9)
    fig.suptitle("Two ways to label, one set of scores: clonotype-first vs cell-first",
                 x=0.05, y=0.965, ha="left", fontsize=15.5, weight="bold")
    fig.text(0.05, 0.900,
             "Both routes read the SAME LOGO-CV out-of-fold probabilities, so every difference here is the routing alone -- "
             "not a different model, not a different split.",
             fontsize=8.9, color=MUTED)
    fig.text(0.05, 0.865,
             "AUC is threshold-free, so the two routes differ on AUC only because Route 1 replaces each cell's own score with "
             "its clone's mean. The Fisher-Jenks break moves ACCURACY, not AUC.",
             fontsize=8.9, color=MUTED)
    fig.text(0.05, 0.830,
             "Whiskers are 95% percentile CIs from 2,000 cluster-bootstrap draws resampling CLONOTYPES (patients for the macro panel), "
             "with Fisher-Jenks refit in every draw. Resampling the 3,990 cells would understate these by roughly 5.8x. Dashed line = chance.",
             fontsize=8.4, color=MUTED, style="italic")
    h = [plt.Rectangle((0, 0), 1, 1, fc="#8d99a6", ec="white"),
         plt.Rectangle((0, 0), 1, 1, fc="#8d99a6", ec="white", alpha=0.42, hatch="///")]
    fig.legend(h, ["Route 1: clonotype first  (average over the clone -> break on 118 -> broadcast to cells)",
                   "Route 2: cell first  (break on the 3,990 raw cell scores)"],
               loc="lower center", ncol=2, frameon=False, fontsize=9.2,
               bbox_to_anchor=(0.5, 0.012))
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    print(f"wrote {out_png}")


def figure_clonotype(res, out_png, dpi):
    """Route 1's own unit. Route 2 produces no clonotype number at all, so
    these bars are unpaired by design."""
    _style()
    panels = [("clono_auc_pooled", "Clonotype AUC (pooled, 118 clones)"),
              ("clono_auc_macro", "Clonotype AUC (macro, 7 patients)"),
              ("clono_acc", "Clonotype accuracy (at the FJ break)")]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 6.2))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.73, bottom=0.17, wspace=0.15)
    for ax, (mkey, mlab) in zip(axes, panels):
        d = _bars(ax, res, mkey, ["clonotype_first"])
        _fs_headers(ax, d)
        ax.set_title(mlab, fontsize=10.4, loc="left", pad=8)
        ax.set_ylabel("metric value", fontsize=9)
    fig.suptitle("Route 1 at its own unit: one score and one call per clone",
                 x=0.055, y=0.965, ha="left", fontsize=15.5, weight="bold")
    fig.text(0.055, 0.900,
             "Each clone counts once, however many cells it holds -- a 243-cell clone and a 1-cell clone weigh the same. "
             "These are the numbers comparable to predicTCR's 0.88.",
             fontsize=8.9, color=MUTED)
    fig.text(0.055, 0.865,
             "Route 2 yields no clonotype-level metric at all, so nothing is paired here.",
             fontsize=8.9, color=MUTED)
    fig.text(0.055, 0.830,
             "Whiskers are 95% percentile CIs from 2,000 cluster-bootstrap draws resampling the 118 CLONOTYPES (the 9 patients for the macro panel), "
             "with Fisher-Jenks refit in every draw so the accuracy interval carries the threshold's own instability. Dashed line = chance.",
             fontsize=8.4, color=MUTED, style="italic")
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    print(f"wrote {out_png}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"))
    ap.add_argument("--results-dir", default=str(HERE / "results" / "label_routes"))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--reuse", action="store_true",
                    help="redraw from cached scores, no training")
    ap.add_argument("--n-boot", type=int, default=bci.N_BOOT,
                    help="bootstrap draws for the error bars (0 = skip)")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    global H5AD
    H5AD = a.input_h5ad
    out = Path(a.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    adata, rows = None, []
    for fs, fslab in FEATURE_SETS:
        for arm in a.arms:
            print(f"\n=== {arm} / {fslab} ===", flush=True)
            if fs == "12feat":
                oof = oof_12feat(arm)
            else:
                cached = (out / f"oof_11gene_{arm}.csv").exists()
                if adata is None and not cached and not a.reuse:
                    adata = ad.read_h5ad(H5AD)
                oof = oof_11gene(arm, adata, out, a.reuse)
            oof["y_true"] = oof["y_true"].astype(int)

            clono, thr1, m1 = route1(oof)
            clono.to_csv(out / f"clonotype_scores_{fs}_{arm}.csv", index=False)
            thr2, m2 = route2(oof)

            # Cluster bootstrap at the clonotype (and, for macro, the patient)
            # level -- see bootstrap_ci.py for why resampling cells would be
            # wrong here. Keyed per route because Route 1 and Route 2 give a
            # cell a different score.
            ci = bci.bootstrap(oof, n_boot=a.n_boot) if a.n_boot else {}
            # Row columns are prefixed by UNIT (clono_/cell_) because the row
            # already names its route; the bootstrap keys are prefixed by
            # ROUTE as well (r1_cell_/r2_cell_) because one draw scores both.
            block = ["auc_pooled", "pr_auc", "acc", *bci.RATE_KEYS]
            R1 = {f"clono_{k}": f"clono_{k}" for k in [*block, "auc_macro"]}
            R1.update({f"cell_{k}": f"r1_cell_{k}" for k in block})
            R1["cell_auc_macro"] = "r1_cell_auc_macro"
            R2 = {f"cell_{k}": f"r2_cell_{k}" for k in block}
            R2["cell_auc_macro"] = "r2_cell_auc_macro"
            bars = lambda mp: {f"{k}_{b}": ci[v][i] for k, v in mp.items() if v in ci
                               for i, b in ((0, "lo"), (1, "hi"))}

            rows.append({"arm": arm, "feature_set": fs, "features": fslab,
                         "route": "clonotype_first", **m1, **bars(R1)})
            rows.append({"arm": arm, "feature_set": fs, "features": fslab,
                         "route": "cell_first", **m2, **bars(R2)})
            print(f"  R1  clono pooled={m1['clono_auc_pooled']:.3f} macro={m1['clono_auc_macro']:.3f} "
                  f"acc={m1['clono_acc']:.3f}  |  cell pooled={m1['cell_auc_pooled']:.3f} "
                  f"macro={m1['cell_auc_macro']:.3f} acc={m1['cell_acc']:.3f}  (FJ {thr1:.4f})")
            print(f"  R2  cell  pooled={m2['cell_auc_pooled']:.3f} macro={m2['cell_auc_macro']:.3f} "
                  f"acc={m2['cell_acc']:.3f}  (FJ {thr2:.4f})")

    res = pd.DataFrame(rows)
    csv = out / "label_routes_metrics.csv"
    res.to_csv(csv, index=False)
    print(f"\nwrote {csv}")
    figure_cell(res, out / "label_routes_cell.png", a.dpi)
    figure_clonotype(res, out / "label_routes_clonotype.png", a.dpi)


if __name__ == "__main__":
    main()
