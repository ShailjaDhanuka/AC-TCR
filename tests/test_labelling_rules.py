#!/usr/bin/env python
"""
tests/test_labelling_rules.py -- is the shipped rule the right one?

Re-runs, for the 11-gene random forest, the comparison that chose the rule in
the first place. It takes training.py's out-of-fold cell scores and asks three
questions:

  1. AGGREGATION   How should a clonotype's cells become one number? Plain
                   mean, median, logit-mean, empirical-Bayes shrunk mean, the
                   top fraction, or the fraction of cells over the cell-level
                   break.
  2. THRESHOLD     Where should the cut go? Fisher-Jenks fitted on all
                   patients (pooled, transductive), Fisher-Jenks fitted on 8
                   patients and applied to the 9th (leave-one-patient-out,
                   the honest version), Otsu, or a fixed 0.5.
  3. TOP FRACTION  Does f=0.25 matter? Sweeps f from 0.05 to 1.00.

Nothing here selects the shipped rule. The shipped rule is fixed in
actcr/thresholds.py; this script reports where it sits among the
alternatives, including when it loses.

Reading the best rule off these tables would be choosing a parameter by
looking at the answer. The tables are here to show how MUCH the choice
matters, and the leave-one-patient-out column is the one to trust.

Outputs (under --output-dir)
  aggregation_comparison.csv
  threshold_rule_comparison.csv
  top_fraction_sweep.csv
  rule_bootstrap.csv
  fig_rules.png
  fig_top_fraction.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402

from actcr import counts_and_rates, fj_threshold, ranking_metrics  # noqa: E402
from actcr.panel import CLONOTYPE_COL                  # noqa: E402
from actcr.thresholds import TOP_FRACTION, top_fraction_score      # noqa: E402

SHRINK_K = 5.0
FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.33, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00]
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#ececec"
SHIP_C, OTHER_C = "#009E73", "#9a9a9a"


def otsu(v):
    """Otsu's method. Included to make the point that for two classes it is
    algebraically the same criterion as Fisher-Jenks -- minimising
    within-class variance IS maximising between-class variance -- so the two
    columns should agree exactly. If they ever diverge, one of them is wrong.
    """
    v = np.sort(np.asarray(v, float))
    n = len(v)
    if n < 3:
        return float(np.median(v)) if n else 0.5
    w = np.arange(1, n)
    c = np.cumsum(v)
    m_lo, m_hi = c[:-1] / w, (c[-1] - c[:-1]) / (n - w)
    between = w * (n - w) * (m_lo - m_hi) ** 2
    k = int(np.argmax(between)) + 1
    return float(v[k])


# ---------------------------------------------------------------------------
def aggregations(oof: pd.DataFrame, cell_break: float) -> pd.DataFrame:
    """One row per clonotype, one column per candidate summary."""
    g = oof.groupby(CLONOTYPE_COL, observed=True)
    out = g.agg(patient=("held_out_patient", "first"),
                y_true=("y_true", "first"),
                n_cells=("P_TR", "size"),
                mean=("P_TR", "mean"),
                median=("P_TR", "median")).reset_index()

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    out["logit_mean"] = 1 / (1 + np.exp(-g["P_TR"].apply(lambda v: logit(v).mean()).values))
    gm = oof.P_TR.mean()
    out["shrunk"] = (out.n_cells * out["mean"] + SHRINK_K * gm) / (out.n_cells + SHRINK_K)
    out["max"] = g["P_TR"].max().values
    out["positive_fraction"] = g["P_TR"].apply(lambda v: (v >= cell_break).mean()).values
    for f in (0.10, 0.25, 0.50):
        out[f"top{int(f * 100)}"] = g["P_TR"].apply(
            lambda v, f=f: top_fraction_score(v.values, f)).values
    return out


def score_rule(clono, score_col, protocol, cut):
    """Calls under one (aggregation, threshold, protocol) combination."""
    s = clono[score_col].values
    if protocol == "pooled":
        thr = cut(s)
        call = (s >= thr).astype(int)
    else:                                   # leave-one-patient-out
        call = np.zeros(len(s), int)
        thr = np.nan
        for p in clono.patient.unique():
            te = clono.patient.values == p
            call[te] = (s[te] >= cut(s[~te])).astype(int)
    return call, thr


def compare(clono, out_dir):
    agg_cols = ["mean", "median", "logit_mean", "shrunk", "max",
                "positive_fraction", "top10", "top25", "top50"]
    cuts = {"fisher_jenks": fj_threshold, "otsu": otsu, "fixed_0.5": lambda v: 0.5}

    rows = []
    for col in agg_cols:
        rk = ranking_metrics(clono.y_true, clono[col])
        for cut_name, cut in cuts.items():
            for protocol in ("pooled", "lopo"):
                call, thr = score_rule(clono, col, protocol, cut)
                m = counts_and_rates(clono.y_true, call)
                rows.append({"aggregation": col, "threshold_rule": cut_name,
                             "protocol": protocol, "threshold": thr,
                             "clonotype_auc": rk["auc"], **m,
                             "is_shipped": col == "top25"
                             and cut_name == "fisher_jenks"})
    d = pd.DataFrame(rows)
    d.to_csv(out_dir / "threshold_rule_comparison.csv", index=False)

    agg = (d[(d.threshold_rule == "fisher_jenks")]
           .pivot_table(index="aggregation", columns="protocol",
                        values=["clonotype_auc", "accuracy", "gmean", "mcc"]))
    agg.to_csv(out_dir / "aggregation_comparison.csv")

    print("\nAGGREGATION, under Fisher-Jenks")
    print(d[d.threshold_rule == "fisher_jenks"]
          .pivot(index="aggregation", columns="protocol", values="accuracy")
          .join(d[(d.threshold_rule == "fisher_jenks") & (d.protocol == "pooled")]
                .set_index("aggregation")[["clonotype_auc"]])
          .sort_values("lopo", ascending=False)
          .to_string(float_format=lambda v: f"{v:.4f}"))

    print("\nTHRESHOLD RULE, for the shipped top-quartile score")
    print(d[d.aggregation == "top25"]
          .pivot(index="threshold_rule", columns="protocol", values="accuracy")
          .to_string(float_format=lambda v: f"{v:.4f}"))

    same = np.allclose(
        d[(d.aggregation == "top25") & (d.threshold_rule == "fisher_jenks")
          & (d.protocol == "pooled")].accuracy.values,
        d[(d.aggregation == "top25") & (d.threshold_rule == "otsu")
          & (d.protocol == "pooled")].accuracy.values)
    print(f"\nOtsu and Fisher-Jenks agree exactly: {same}   "
          f"(they are the same criterion for two classes)")
    return d


def sweep(clono, oof, out_dir):
    g = oof.groupby(CLONOTYPE_COL, observed=True)["P_TR"]
    rows = []
    for f in FRACTIONS:
        s = g.apply(lambda v, f=f: top_fraction_score(v.values, f))
        c = clono.assign(score=s.reindex(clono[CLONOTYPE_COL]).values)
        call_p, thr = score_rule(c, "score", "pooled", fj_threshold)
        call_l, _ = score_rule(c, "score", "lopo", fj_threshold)
        used = int(np.maximum(1, np.ceil(c.n_cells * f)).sum())
        rows.append({"f": f, "threshold": thr, "cells_averaged": used,
                     "clonotype_auc": ranking_metrics(c.y_true, c.score)["auc"],
                     "pooled_accuracy": counts_and_rates(c.y_true, call_p)["accuracy"],
                     "lopo_accuracy": counts_and_rates(c.y_true, call_l)["accuracy"],
                     "pooled_gmean": counts_and_rates(c.y_true, call_p)["gmean"],
                     "lopo_mcc": counts_and_rates(c.y_true, call_l)["mcc"]})
    d = pd.DataFrame(rows)
    d.to_csv(out_dir / "top_fraction_sweep.csv", index=False)
    print("\nTOP-FRACTION SWEEP")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best_auc = d.loc[d.clonotype_auc.idxmax(), "f"]
    best_lopo = d.loc[d.lopo_accuracy.idxmax(), "f"]
    print(f"\n  best clonotype AUC at f={best_auc:.2f}, best LOPO accuracy at "
          f"f={best_lopo:.2f}, shipped f={TOP_FRACTION:.2f}")
    flat = d[d.f <= 0.33]
    print(f"  spread across f <= 0.33: AUC {flat.clonotype_auc.max() - flat.clonotype_auc.min():.4f}, "
          f"LOPO accuracy {flat.lopo_accuracy.max() - flat.lopo_accuracy.min():.4f}")
    return d


def bootstrap(clono, out_dir, n_boot=2000, seed=0):
    """Cluster bootstrap over clonotypes, comparing each rule to the shipped
    one as a PAIRED difference -- the same resample scores both, so the
    patient-to-patient variation cancels."""
    rng = np.random.default_rng(seed)
    cols = ["mean", "median", "shrunk", "top10", "top25", "top50", "positive_fraction"]
    y = clono.y_true.values
    calls = {c: (clono[c].values >= fj_threshold(clono[c].values)).astype(int) for c in cols}
    n = len(clono)

    draws = {c: {"accuracy": [], "gmean": [], "mcc": []} for c in cols}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        for c in cols:
            m = counts_and_rates(y[idx], calls[c][idx])
            for k in draws[c]:
                draws[c][k].append(m[k])

    rows = []
    for c in cols:
        for k, v in draws[c].items():
            v = np.asarray(v, float)
            base = np.asarray(draws["top25"][k], float)
            diff = v[:len(base)] - base[:len(v)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append({"aggregation": c, "metric": k,
                         "median": float(np.nanmedian(v)),
                         "diff_vs_shipped": float(np.nanmean(diff)),
                         "lo": float(lo), "hi": float(hi),
                         "resolved": bool(lo > 0 or hi < 0)})
    d = pd.DataFrame(rows)
    d.to_csv(out_dir / "rule_bootstrap.csv", index=False)
    print("\nPAIRED BOOTSTRAP vs the shipped top-quartile rule "
          f"({n_boot:,} clonotype resamples)")
    print(d[d.metric == "accuracy"].to_string(index=False,
          float_format=lambda v: f"{v:+.4f}"))
    return d


# ---------------------------------------------------------------------------
def fig_rules(cmp_df, out_dir):
    d = cmp_df[cmp_df.threshold_rule == "fisher_jenks"]
    piv = d.pivot(index="aggregation", columns="protocol", values="accuracy") \
            .sort_values("lopo")
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    yy = np.arange(len(piv))
    ax.barh(yy - 0.19, piv["pooled"], height=0.36, color="#cfcfcf", label="pooled break")
    ax.barh(yy + 0.19, piv["lopo"],
            height=0.36,
            color=[SHIP_C if i == "top25" else OTHER_C for i in piv.index],
            label="leave-one-patient-out break")
    ax.set_yticks(yy, piv.index, fontsize=9.6)
    ax.set_xlim(0, 1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, axis="x", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Clonotype accuracy by aggregation rule", fontsize=13,
                 fontweight="bold", pad=24)
    ax.text(0.5, 1.015, "green is the shipped rule; the leave-one-patient-out "
            "bar is the one to trust", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=9, color=MUTED)
    ax.set_xlabel("accuracy", fontsize=10.2)
    fig.savefig(out_dir / "fig_rules.png", dpi=190, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  wrote fig_rules.png")


def fig_sweep(sw, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6),
                             gridspec_kw={"wspace": 0.28})
    panels = [("clonotype_auc", "clonotype AUC", "Ranking quality (no cut)"),
              ("lopo_accuracy", "accuracy", "Accuracy, leave-one-patient-out"),
              ("cells_averaged", "cells averaged", "How much data the rule reads")]
    for ax, (col, ylab, title) in zip(axes, panels):
        ax.plot(sw.f, sw[col], "-o", color=SHIP_C, linewidth=2.2, markersize=6,
                markeredgecolor="white", markeredgewidth=1.3)
        ax.axvline(TOP_FRACTION, color="#b07800", linestyle="--", linewidth=1.5)
        ax.text(TOP_FRACTION, ax.get_ylim()[1], f" shipped f={TOP_FRACTION:g}",
                fontsize=8.6, color="#8a5e00", va="top")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11.6, fontweight="bold", pad=10)
        ax.set_xlabel("f = fraction of each clone averaged", fontsize=10)
        ax.set_ylabel(ylab, fontsize=10)
    fig.suptitle("Does it matter how much of each clone you average?",
                 fontsize=14, fontweight="bold", y=1.04)
    fig.savefig(out_dir / "fig_top_fraction.png", dpi=190, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  wrote fig_top_fraction.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results-dir", default=str(root / "results" / "training"))
    ap.add_argument("--output-dir", default=str(root / "results" / "validation"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    oof_path = Path(args.results_dir) / "oof_predictions.csv"
    if not oof_path.exists():
        raise SystemExit(f"{oof_path} not found -- run training.py first.")
    oof = pd.read_csv(oof_path)
    if CLONOTYPE_COL not in oof.columns:
        raise SystemExit(f"{oof_path.name} has no '{CLONOTYPE_COL}' column, so "
                         f"clonotype rules cannot be compared.")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cell_break = fj_threshold(oof.P_TR.values)
    clono = aggregations(oof, cell_break)
    print(f"{len(oof):,} held-out cells / {len(clono):,} clonotypes "
          f"({int(clono.y_true.sum())} TR, {int((1 - clono.y_true).sum())} NTR)")
    print(f"cell-level Fisher-Jenks break {cell_break:.4f}")

    cmp_df = compare(clono, out_dir)
    sw = sweep(clono, oof, out_dir)
    bootstrap(clono, out_dir, n_boot=args.n_boot)
    fig_rules(cmp_df, out_dir)
    fig_sweep(sw, out_dir)
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
