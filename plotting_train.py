#!/usr/bin/env python
"""
plotting_train.py -- step 4: figures about the model itself.

Everything here is drawn from training.py's out-of-fold predictions, so every
point is a held-out one. Nothing is fitted in this script.

  fig1_roc.png                 ROC at cell and clonotype level, plus each
                               patient's own curve
  fig2_confusion.png           confusion matrices, clonotype and cell
  fig3_per_patient.png         AUC and accuracy per held-out patient, sized by
                               how much there was to get right
  fig4_feature_importance.png  Gini importance of the production refit
  fig5_score_distributions.png P_TR by truth, cell and clonotype, with the
                               Fisher-Jenks break drawn on
  fig6_calibration.png         predicted vs observed reactive rate
  fig7_top_quartile_effect.png what the aggregation rule buys: all-cell mean
                               against top-quartile score, with both breaks

Usage
-----
  python plotting_train.py --results-dir results/training --output-dir figures/training
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from sklearn.metrics import roc_curve                 # noqa: E402

from actcr import (TOP_FRACTION, counts_and_rates,    # noqa: E402
                   fj_threshold, ranking_metrics, top_fraction_score)
from actcr.panel import CLONOTYPE_COL                 # noqa: E402

HERE = Path(__file__).resolve().parent

# Okabe-Ito: safe under every common form of colour vision deficiency.
CELL_C, CLONO_C = "#0072B2", "#D55E00"
TR_C, NTR_C = "#D55E00", "#0072B2"
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#ececec"


def tidy(ax, title=None, sub=None, xlab=None, ylab=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=INK,
                     pad=22 if sub else 10)
    if sub:
        ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.8, color=MUTED)
    if xlab:
        ax.set_xlabel(xlab, fontsize=10.2)
    if ylab:
        ax.set_ylabel(ylab, fontsize=10.2)


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {name}")


# ---------------------------------------------------------------------------
def fig_roc(oof, clono, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4),
                             gridspec_kw={"wspace": 0.25})
    for ax, (y, s, lab, c) in zip(axes, [
            (oof.y_true, oof.P_TR, "cells", CELL_C),
            (clono.y_true, clono.clonotype_score, "clonotypes", CLONO_C)]):
        fpr, tpr, _ = roc_curve(y, s)
        auc = ranking_metrics(y, s)["auc"]
        ax.plot(fpr, tpr, color=c, linewidth=2.6, label=f"pooled AUC {auc:.3f}")
        ax.plot([0, 1], [0, 1], color="#cccccc", linewidth=1.1, linestyle="--")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False, fontsize=10, loc="lower right")
        tidy(ax, f"Held-out ROC, {lab}", f"n = {len(y):,}",
             "false positive rate", "true positive rate")

    for p, s in clono.groupby("patient", observed=True):
        if s.y_true.nunique() > 1:
            fpr, tpr, _ = roc_curve(s.y_true, s.clonotype_score)
            axes[1].plot(fpr, tpr, color=CLONO_C, alpha=0.22, linewidth=1.2)
    axes[1].text(0.52, 0.08, "faint lines: one held-out patient each",
                 fontsize=8.4, color=MUTED)
    fig.suptitle("Out-of-fold discrimination", fontsize=14.6, fontweight="bold", y=1.0)
    save(fig, out, "fig1_roc.png")


def fig_confusion(oof, clono, out):
    units = [("clonotypes", clono.y_true.values,
              (clono.call == "Reactive").astype(int).values, CLONO_C),
             ("cells", oof.y_true.values,
              (oof.reactivity_call == "Reactive").astype(int).values, CELL_C)]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), gridspec_kw={"wspace": 0.30})
    for ax, (lab, y, pred, c) in zip(axes, units):
        m = counts_and_rates(y, pred)
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cm / cm.sum(), cmap="Blues", vmin=0, vmax=0.6)
        for i in range(2):
            for j in range(2):
                v = cm[i, j]
                ax.text(j, i, f"{v:,}\n{v / cm.sum():.1%}", ha="center", va="center",
                        fontsize=13, fontweight="bold",
                        color="white" if v / cm.sum() > 0.3 else INK)
        ax.set_xticks([0, 1], ["called\nBystander", "called\nReactive"], fontsize=9.5)
        ax.set_yticks([0, 1], ["truly NTR", "truly TR"], fontsize=9.5)
        ax.set_title(f"{lab} (n={cm.sum():,})", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel(f"accuracy {m['accuracy']:.3f}   G-mean {m['gmean']:.3f}   "
                      f"MCC {m['mcc']:.3f}", fontsize=10)
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Out-of-fold confusion, top-quartile rule", fontsize=14.6,
                 fontweight="bold", y=1.02)
    fig.text(0.5, 0.955, "Cell counts are the clonotype call broadcast back to its "
             "cells, so large clones weigh more there than at clonotype level.",
             ha="center", fontsize=9.2, color=MUTED)
    save(fig, out, "fig2_confusion.png")


def fig_per_patient(clono, out):
    rows = []
    for p, s in clono.groupby("patient", observed=True):
        minority = int(min(s.y_true.sum(), (1 - s.y_true).sum()))
        rows.append({"patient": p, "n": len(s), "minority": minority,
                     "auc": ranking_metrics(s.y_true, s.clonotype_score)["auc"],
                     "accuracy": counts_and_rates(
                         s.y_true, (s.call == "Reactive").astype(int))["accuracy"]})
    d = pd.DataFrame(rows).sort_values("auc", na_position="first")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.30})
    for ax, col, c in [(axes[0], "auc", CLONO_C), (axes[1], "accuracy", CELL_C)]:
        ok = d[d[col].notna()]
        ax.scatter(ok[col], range(len(ok)), s=28 + 11 * ok.minority, color=c,
                   alpha=0.85, edgecolors="white", linewidths=1.3, zorder=3)
        ax.set_yticks(range(len(ok)), ok.patient, fontsize=9)
        ax.axvline(0.5, color="#bbbbbb", linestyle="--", linewidth=1.2)
        ax.set_xlim(0, 1.03)
        tidy(ax, f"Per-patient clonotype {col}",
             "marker area is the minority-class count", col, None)
        for _, r in ok.iterrows():
            ax.text(r[col] + 0.02, list(ok.patient).index(r.patient),
                    f"n={r.n}", fontsize=7.8, color=MUTED, va="center")
    nan = d[d.auc.isna()]
    if len(nan):
        axes[0].text(0.02, len(d[d.auc.notna()]) - 0.4,
                     "not shown (single class, no AUC): " + ", ".join(nan.patient),
                     fontsize=8.2, color=MUTED)
    fig.suptitle("Where the model does well, and on how much evidence",
                 fontsize=14.6, fontweight="bold", y=1.01)
    save(fig, out, "fig3_per_patient.png")
    return d


def fig_importance(results_dir, out):
    path = results_dir / "production_feature_importance.csv"
    if not path.exists():
        print("  skip fig4: no production_feature_importance.csv")
        return
    d = pd.read_csv(path).sort_values("gini_importance")
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.barh(d.feature, d.gini_importance, color=CLONO_C, height=0.68)
    for y, v in enumerate(d.gini_importance):
        ax.text(v + 0.003, y, f"{v:.3f}", va="center", fontsize=8.8, color=INK)
    ax.set_xlim(0, d.gini_importance.max() * 1.18)
    tidy(ax, "What the production forest uses",
         "Gini importance, refit on all 9 patients", "mean decrease in impurity")
    save(fig, out, "fig4_feature_importance.png")


def fig_scores(oof, clono, thr_clono, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"wspace": 0.24})
    thr_cell = fj_threshold(oof.P_TR.values)
    for ax, (d, col, thr, lab) in zip(axes, [
            (oof, "P_TR", thr_cell, "cells"),
            (clono, "clonotype_score", thr_clono, "clonotypes")]):
        for y, name, c in [(0, "bystander", NTR_C), (1, "reactive", TR_C)]:
            v = d[d.y_true == y][col].values
            ax.hist(v, bins=30, range=(0, 1), alpha=0.62, color=c,
                    label=f"{name} (n={len(v):,})")
        ax.axvline(thr, color=INK, linestyle="--", linewidth=1.8)
        ax.text(thr, ax.get_ylim()[1] * 0.97, f" break {thr:.3f}", fontsize=9,
                color=INK, va="top")
        ax.legend(frameon=False, fontsize=9.5)
        tidy(ax, f"Score distribution, {lab}", None,
             "P_TR" if lab == "cells" else f"mean of top {int(TOP_FRACTION*100)}% of cells",
             "count")
    fig.suptitle("Held-out scores, and where the natural break falls",
                 fontsize=14.6, fontweight="bold", y=1.0)
    save(fig, out, "fig5_score_distributions.png")


def fig_calibration(oof, out, bins=10):
    d = oof.copy()
    d["bin"] = pd.cut(d.P_TR, np.linspace(0, 1, bins + 1), include_lowest=True)
    g = d.groupby("bin", observed=True).agg(pred=("P_TR", "mean"),
                                            obs=("y_true", "mean"),
                                            n=("y_true", "size")).dropna()
    ece = float(np.average((g.obs - g.pred).abs(), weights=g.n))
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    ax.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", linewidth=1.2)
    ax.plot(g.pred, g.obs, "-o", color=CELL_C, linewidth=2.2, markersize=7,
            markeredgecolor="white", markeredgewidth=1.4)
    for _, r in g.iterrows():
        ax.text(r.pred, r.obs + 0.035, f"{int(r.n):,}", ha="center", fontsize=7.6,
                color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    tidy(ax, "Calibration of the cell score",
         f"expected calibration error {ece:.3f}; labels are cells per bin",
         "mean predicted P_TR", "observed reactive fraction")
    ax.text(0.03, 0.93, "class_weight='balanced' deliberately\ndistorts these "
            "probabilities -- the\nFisher-Jenks break does not assume\nthey are "
            "calibrated", fontsize=8.4, color=MUTED, va="top")
    save(fig, out, "fig6_calibration.png")
    return ece


def fig_top_quartile(oof, clono, thr_clono, out):
    """What the aggregation buys, on the training data's own held-out scores."""
    mean_by = oof.groupby(CLONOTYPE_COL, observed=True)["P_TR"].mean()
    d = clono.copy()
    d["mean_all"] = d[CLONOTYPE_COL].map(mean_by)
    thr_mean = fj_threshold(d.mean_all.values)

    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    for y, name, c in [(0, "bystander", NTR_C), (1, "reactive", TR_C)]:
        s = d[d.y_true == y]
        ax.scatter(s.mean_all, s.clonotype_score, s=16 + 2.4 * np.sqrt(s.n_cells),
                   color=c, alpha=0.68, edgecolors="white", linewidths=0.7,
                   zorder=3, label=f"{name} (truth)")
    resc = d[(d.mean_all < thr_mean) & (d.clonotype_score >= thr_clono) & (d.y_true == 1)]
    lost = d[(d.mean_all >= thr_mean) & (d.clonotype_score < thr_clono) & (d.y_true == 1)]
    ax.scatter(resc.mean_all, resc.clonotype_score, s=150, facecolors="none",
               edgecolors=INK, linewidths=1.5, zorder=4)
    ax.axvline(thr_mean, color=MUTED, linestyle=":", linewidth=1.3)
    ax.axhline(thr_clono, color=MUTED, linestyle=":", linewidth=1.3)
    ax.plot([0, 1], [0, 1], color="#cfcfcf", linewidth=1.0, zorder=1)
    ax.text(thr_mean - 0.012, 0.02, f"break on all-cell mean {thr_mean:.2f}",
            fontsize=8.3, color=MUTED, ha="right", va="bottom", rotation=90)
    ax.text(0.985, thr_clono + 0.02, f"break on top-quartile score {thr_clono:.2f}",
            fontsize=8.3, color=MUTED, ha="right", va="bottom")
    ax.annotate(f"{len(resc)} reactive clonotypes\nrecovered ({len(lost)} lost)",
                xy=(thr_mean - 0.09, thr_clono + 0.08), xytext=(0.04, 0.84),
                fontsize=9, color=INK, fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color=INK, linewidth=1.0,
                                shrinkA=4, shrinkB=6))
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    tidy(ax, "Why the top quartile, not the mean",
         "one point per clonotype, area proportional to cell count",
         "clonotype score, all cells (the plain mean)",
         f"clonotype score, top {int(TOP_FRACTION * 100)}% of cells")
    save(fig, out, "fig7_top_quartile_effect.png")
    return len(resc), len(lost)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Figures describing the trained model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--results-dir", default=str(HERE / "results" / "training"))
    ap.add_argument("--output-dir", default=str(HERE / "figures" / "training"))
    args = ap.parse_args()

    results_dir, out = Path(args.results_dir), Path(args.output_dir)
    oof_path = results_dir / "oof_predictions.csv"
    clono_path = results_dir / "oof_clonotype_calls.csv"
    for p in (oof_path, clono_path):
        if not p.exists():
            raise SystemExit(f"{p} not found -- run training.py first.")

    oof = pd.read_csv(oof_path)
    clono = pd.read_csv(clono_path)
    thr = float(pd.read_csv(results_dir / "oof_clonotype_metrics.csv")
                .query("unit == 'clonotype'").threshold.iloc[0])

    # broadcast the clonotype call back for the cell-level panels
    oof = oof.merge(clono[[CLONOTYPE_COL, "call", "clonotype_score"]],
                    on=CLONOTYPE_COL, how="left")
    oof["reactivity_call"] = oof["call"]

    print(f"{len(oof):,} held-out cells / {len(clono):,} clonotypes; "
          f"clonotype break {thr:.4f}")
    fig_roc(oof, clono, out)
    fig_confusion(oof, clono, out)
    pp = fig_per_patient(clono, out)
    fig_importance(results_dir, out)
    fig_scores(oof, clono, thr, out)
    ece = fig_calibration(oof, out)
    resc, lost = fig_top_quartile(oof, clono, thr, out)

    pp.to_csv(results_dir / "per_patient_plot_data.csv", index=False)
    print(f"\ncalibration error {ece:.4f}; top-quartile rule recovered {resc} "
          f"reactive clonotypes and lost {lost}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
