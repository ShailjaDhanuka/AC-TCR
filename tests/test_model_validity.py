#!/usr/bin/env python
"""
tests/test_model_validity.py -- is the model measuring what it claims to?

Four checks that try to break the result rather than confirm it.

  PERMUTATION NULL     Shuffle the labels WITHIN each patient, keeping every
                       clonotype's cells together, and re-run the whole
                       aggregate-and-threshold rule. If the real score is not
                       clear of this null, the pipeline is reporting structure
                       that leaks through the protocol rather than biology.
                       Shuffling at clonotype level matters: shuffling cells
                       would break the clone structure the rule depends on and
                       give a null that is too easy to beat.

  CLONE-SIZE CONFOUND  Clone size is itself a reactivity marker, so a model
                       could score well by reading size alone. Reports the AUC
                       of clone size by itself, the correlation between the
                       clonotype score and log size, and the AUC after size is
                       partialled out.

  POSITIVE FRACTION    The biological justification for the top-quartile rule:
                       reactive clones should be part positive and bystander
                       clones almost entirely negative. Reports the quartiles
                       of each class and the f window they imply.

  PSEUDO-REPLICATION   How much the cell-level number is inflated by clones
                       being counted once per cell.

Outputs (under --output-dir)
  permutation_null.csv, clone_size_confound.csv,
  positive_fraction_by_class.csv, validity_summary.json,
  fig_permutation_null.png, fig_positive_fraction.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
from scipy import stats                                # noqa: E402

from actcr import counts_and_rates, fj_threshold, ranking_metrics  # noqa: E402
from actcr.panel import CLONOTYPE_COL                  # noqa: E402
from actcr.thresholds import TOP_FRACTION, top_fraction_score      # noqa: E402

TR_C, NTR_C = "#D55E00", "#0072B2"
SHIP_C = "#009E73"
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#ececec"
MIN_CELLS = 8


def clonotype_table(oof, fraction=TOP_FRACTION):
    g = oof.groupby(CLONOTYPE_COL, observed=True)
    t = g.agg(patient=("held_out_patient", "first"), y_true=("y_true", "first"),
              n_cells=("P_TR", "size"), mean_all=("P_TR", "mean")).reset_index()
    t["score"] = g["P_TR"].apply(lambda v: top_fraction_score(v.values, fraction)).values
    return t


# ---------------------------------------------------------------------------
def permutation_null(clono, n_perm, seed, out_dir):
    """Labels shuffled within patient, clonotypes kept intact."""
    rng = np.random.default_rng(seed)
    thr = fj_threshold(clono.score.values)
    real = counts_and_rates(clono.y_true, (clono.score.values >= thr).astype(int))
    real_auc = ranking_metrics(clono.y_true, clono.score)["auc"]

    accs, aucs = [], []
    for _ in range(n_perm):
        y = clono.y_true.values.copy()
        for p in clono.patient.unique():
            m = clono.patient.values == p
            y[m] = rng.permutation(y[m])
        if len(np.unique(y)) < 2:
            continue
        t = fj_threshold(clono.score.values)
        accs.append(counts_and_rates(y, (clono.score.values >= t).astype(int))["accuracy"])
        aucs.append(ranking_metrics(y, clono.score)["auc"])

    accs, aucs = np.array(accs), np.array(aucs)
    p_acc = float((accs >= real["accuracy"]).mean())
    p_auc = float((aucs >= real_auc).mean())
    pd.DataFrame({"permutation": np.arange(len(accs)), "accuracy": accs, "auc": aucs}) \
        .to_csv(out_dir / "permutation_null.csv", index=False)

    print(f"\nPERMUTATION NULL ({len(accs):,} within-patient clonotype shuffles)")
    print(f"  real accuracy {real['accuracy']:.4f}  vs null "
          f"{accs.mean():.4f} +/- {accs.std():.4f}  -> p = {p_acc:.4f}")
    print(f"  real AUC      {real_auc:.4f}  vs null "
          f"{aucs.mean():.4f} +/- {aucs.std():.4f}  -> p = {p_auc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"wspace": 0.24})
    for ax, (v, real_v, lab, p) in zip(axes, [
            (accs, real["accuracy"], "clonotype accuracy", p_acc),
            (aucs, real_auc, "clonotype AUC", p_auc)]):
        ax.hist(v, bins=40, color="#cfcfcf", edgecolor="white", linewidth=0.5)
        ax.axvline(real_v, color=SHIP_C, linewidth=2.6)
        ax.text(real_v, ax.get_ylim()[1] * 0.95, f" observed {real_v:.3f}\n p = {p:.4f}",
                fontsize=9, color=SHIP_C, fontweight="bold", va="top")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        ax.set_title(f"Null distribution of {lab}", fontsize=11.6,
                     fontweight="bold", pad=10)
        ax.set_xlabel(lab, fontsize=10)
        ax.set_ylabel("permutations", fontsize=10)
    fig.suptitle("Labels shuffled within patient, clonotypes kept whole",
                 fontsize=13.6, fontweight="bold", y=1.04)
    fig.savefig(out_dir / "fig_permutation_null.png", dpi=190,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"real_accuracy": real["accuracy"], "real_auc": real_auc,
            "null_accuracy_mean": float(accs.mean()), "p_accuracy": p_acc,
            "null_auc_mean": float(aucs.mean()), "p_auc": p_auc,
            "n_permutations": int(len(accs))}


def clone_size_confound(clono, out_dir):
    """Could the model be reading clone size rather than expression?"""
    size = clono.n_cells.values.astype(float)
    log_size = np.log1p(size)
    auc_size = ranking_metrics(clono.y_true, size)["auc"]
    auc_score = ranking_metrics(clono.y_true, clono.score)["auc"]
    corr = float(np.corrcoef(clono.score.values, log_size)[0, 1])

    # score with the linear effect of log size removed
    beta = np.polyfit(log_size, clono.score.values, 1)
    resid = clono.score.values - np.polyval(beta, log_size)
    auc_resid = ranking_metrics(clono.y_true, resid)["auc"]

    # within-patient z of log size, so between-patient differences cannot
    # masquerade as a size effect
    z = (pd.Series(log_size).groupby(clono.patient.values)
         .transform(lambda v: (v - v.mean()) / (v.std() if v.std() else 1)).values)
    auc_z = ranking_metrics(clono.y_true, z)["auc"]

    d = pd.DataFrame([{"metric": "clonotype score AUC", "value": auc_score},
                      {"metric": "clone size alone AUC", "value": auc_size},
                      {"metric": "within-patient z of log size AUC", "value": auc_z},
                      {"metric": "corr(score, log size)", "value": corr},
                      {"metric": "AUC with log size partialled out", "value": auc_resid}])
    d.to_csv(out_dir / "clone_size_confound.csv", index=False)
    print("\nCLONE-SIZE CONFOUND")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    verdict = ("size is not carrying the result" if auc_resid >= auc_score - 0.05
               else "WARNING: removing size costs real accuracy")
    print(f"  -> {verdict}")
    return {"auc_score": auc_score, "auc_size_alone": auc_size,
            "auc_size_z": auc_z, "corr_score_log_size": corr,
            "auc_size_removed": auc_resid}


def positive_fraction(oof, clono, out_dir):
    """The biological case for the top quartile, as quartiles per class."""
    cell_break = fj_threshold(oof.P_TR.values)
    pf = (oof.groupby(CLONOTYPE_COL, observed=True)["P_TR"]
          .apply(lambda v: (v >= cell_break).mean()))
    c = clono.assign(posfrac=pf.reindex(clono[CLONOTYPE_COL]).values)
    big = c[c.n_cells >= MIN_CELLS]

    rows = []
    for y, name in [(0, "bystander"), (1, "reactive")]:
        v = big[big.y_true == y].posfrac.values
        rows.append({"truth": name, "n_clonotypes": len(v),
                     "p10": np.percentile(v, 10), "p25": np.percentile(v, 25),
                     "median": float(np.median(v)), "p75": np.percentile(v, 75),
                     "p90": np.percentile(v, 90)})
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "positive_fraction_by_class.csv", index=False)

    lo = float(t[t.truth == "bystander"].p75.iloc[0])
    hi = float(t[t.truth == "reactive"].p25.iloc[0])
    print(f"\nPOSITIVE-CELL FRACTION (cell break {cell_break:.4f}, "
          f"{len(big)} clonotypes with >= {MIN_CELLS} cells)")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"  f should sit above the bystander upper quartile ({lo:.0%}) and "
          f"below the reactive lower quartile ({hi:.0%})")
    inside = lo <= TOP_FRACTION <= hi
    print(f"  shipped f={TOP_FRACTION:.0%} is {'INSIDE' if inside else 'OUTSIDE'} "
          f"that window")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"wspace": 0.26})
    rng = np.random.default_rng(0)
    ax = axes[0]
    for pos, (y, name, col) in enumerate([(0, "bystander", NTR_C), (1, "reactive", TR_C)]):
        v = big[big.y_true == y].posfrac.values
        ax.scatter(pos + rng.uniform(-0.17, 0.17, len(v)), v, s=28, color=col,
                   alpha=0.72, edgecolors="white", linewidths=0.7, zorder=3)
        med = np.median(v)
        ax.plot([pos - 0.33, pos + 0.33], [med, med], color=INK, linewidth=2.4, zorder=4)
        ax.text(pos, med + 0.04, f"{med:.0%}", ha="center", fontsize=10,
                fontweight="bold", color=INK, zorder=5)
        ax.set_xticks([0, 1], [f"bystander\nn={len(big[big.y_true == 0])}",
                               f"reactive\nn={len(big[big.y_true == 1])}"], fontsize=9.6)
    if lo < hi:
        ax.axhspan(lo, hi, color="#f0a800", alpha=0.16, zorder=0)
        ax.text(-0.42, hi + 0.015, f"usable f: {lo:.0%}-{hi:.0%}", fontsize=8.6,
                color="#8a5e00", ha="left", va="bottom")
    ax.axhline(TOP_FRACTION, color="#b07800", linestyle="--", linewidth=1.5)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("cells displaying the reactivity programme", fontsize=10.2)
    ax.set_title("Reactive clones are part positive, bystanders are not",
                 fontsize=11.8, fontweight="bold", pad=10)

    ax = axes[1]
    grid = np.linspace(0.01, 1, 100)
    for y, name, col in [(1, "reactive", TR_C), (0, "bystander", NTR_C)]:
        v = big[big.y_true == y].posfrac.values
        ax.plot(grid, [(v >= f).mean() for f in grid], color=col, linewidth=2.2,
                label=name)
    if lo < hi:
        ax.axvspan(lo, hi, color="#f0a800", alpha=0.16, zorder=0)
    ax.axvline(TOP_FRACTION, color="#b07800", linestyle="--", linewidth=1.5)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("f = fraction of the clone averaged", fontsize=10.2)
    ax.set_ylabel("clonotypes with positive fraction >= f", fontsize=10.2)
    ax.set_title("Which f keeps the two classes apart", fontsize=11.8,
                 fontweight="bold", pad=10)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.grid(color=GRID, linewidth=0.9)
        a.set_axisbelow(True)
    fig.suptitle("Why a clonotype is scored on its most reactive cells",
                 fontsize=13.8, fontweight="bold", y=1.03)
    fig.savefig(out_dir / "fig_positive_fraction.png", dpi=190,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"cell_break": cell_break, "window_lo": lo, "window_hi": hi,
            "shipped_f_inside_window": bool(inside),
            "reactive_median": float(t[t.truth == "reactive"]["median"].iloc[0]),
            "bystander_median": float(t[t.truth == "bystander"]["median"].iloc[0])}


def pseudo_replication(oof, clono):
    n_cells, n_clono = len(oof), len(clono)
    inflation = float(np.sqrt(n_cells / n_clono))
    print(f"\nPSEUDO-REPLICATION")
    print(f"  {n_cells:,} cells carry {n_clono:,} independent clonotype labels")
    print(f"  a cell-level interval is roughly {inflation:.1f}x too narrow; "
          f"clonotype-level numbers and the cluster bootstrap avoid this")
    print(f"  largest clone: {int(clono.n_cells.max()):,} cells "
          f"({clono.n_cells.max() / n_cells:.1%} of all cells, one label)")
    return {"n_cells": n_cells, "n_clonotypes": n_clono,
            "ci_inflation_factor": inflation,
            "largest_clone_cells": int(clono.n_cells.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results-dir", default=str(root / "results" / "training"))
    ap.add_argument("--output-dir", default=str(root / "results" / "validation"))
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    oof_path = Path(args.results_dir) / "oof_predictions.csv"
    if not oof_path.exists():
        raise SystemExit(f"{oof_path} not found -- run training.py first.")
    oof = pd.read_csv(oof_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clono = clonotype_table(oof)
    print(f"{len(oof):,} held-out cells / {len(clono):,} clonotypes")

    summary = {
        "permutation_null": permutation_null(clono, args.n_perm, args.seed, out_dir),
        "clone_size_confound": clone_size_confound(clono, out_dir),
        "positive_fraction": positive_fraction(oof, clono, out_dir),
        "pseudo_replication": pseudo_replication(oof, clono),
    }
    (out_dir / "validity_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
