"""
plots_model_comparison.py

Two figures over the five learners scored at clonotype level on the n=118 label
set by model_comparison_clonotype.py. Plotting only -- it recomputes nothing it
could read, and reads nothing but that script's output, the same split as
training.py / plots_training.py.

  fig 1  model_comparison_metrics.png
         Grouped bars, one group per metric, one bar per learner, in three
         panels because the metrics are not commensurable:
           A  threshold-free ranking (AUC, PR-AUC) -- independent of where the
              Fisher-Jenks break lands, so this is the fairest view of whether
              a learner orders the clonotypes correctly.
           B  threshold-dependent (accuracy ... MCC) -- every one of these is
              read at that learner's OWN Fisher-Jenks break, which differs per
              learner (0.487-0.613). Differences here mix ranking quality with
              where the break fell.
           C  internal disagreement, where LOWER IS BETTER. Kept out of A and B
              precisely because a taller bar is worse; putting it beside
              accuracy would invite reading the tallest bar as the winner.

  fig 2  model_comparison_per_patient_auc.png
         Clonotype-level AUC per held-out patient, one bar per learner, with
         predicTCR's published Fig. 3d value beside them. TIPC249 (all TR) and
         TIPC418 (all NTR) are single-class under n=118 -- AUC is undefined,
         not zero -- so they are drawn as an explicit "n/a" band rather than
         dropped, because dropping them is what makes a macro average look
         better than the model is.

predicTCR appears as a reference bar, hatched and in neutral grey so it cannot
be mistaken for one of the five. Its threshold metrics are derived from the
published PDAC confusion grid (TP 55, FP 6, TN 49, FN 8); its pooled AUC 0.88
and per-patient AUCs are as published. It has no PR-AUC and no cell-level
output, so those bars are absent for it, marked "not reported".

Usage
  python plots_model_comparison.py
  python plots_model_comparison.py --results-dir results/model_comparison --dpi 300

Requires: pandas, numpy, matplotlib
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches          # noqa: E402
import matplotlib.pyplot as plt                # noqa: E402
import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clonotype_metrics as cm                 # noqa: E402

# Learners in a fixed display order -- linear arms, then bagging, then boosting
# -- so the figure groups the architectures rather than ranking them, and so
# the order does not change when the numbers do.
ARMS = [
    ("elasticnet_lr", "Elastic-net LR", "#2a78d6"),
    ("logistic",      "Logistic (plain)", "#eb6834"),
    ("random_forest", "Random forest", "#1baf7a"),
    ("gbt",           "GBT (sklearn)", "#eda100"),
    ("xgboost",       "XGBoost", "#e87ba4"),
]
REF_COLOR = "#8a8a84"          # predicTCR: neutral grey + hatch, never a series hue
REF_LABEL = "predicTCR (published)"

# Categorical palette slots 1-5 of the documented order, validated for this
# figure: worst adjacent CVD dE 9.1 (protan), worst adjacent normal-vision
# dE 19.6, both clear. Three slots carry a contrast WARN against the surface,
# which is relieved by the value label printed on every bar.
TEXT = "#1a1a19"
MUTED = "#6b6b66"
GRID = "#e3e3df"

PANEL_A = [("auc", "AUC\n(pooled, 118)"), ("macro_auc", "AUC\n(macro, 7 pts)"),
           ("pr_auc", "PR-AUC\n(pooled)")]
PANEL_B = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced\naccuracy"),
           ("precision", "Precision"), ("sensitivity", "Sensitivity\n(recall)"),
           ("specificity", "Specificity"), ("f1", "F1"), ("gmean", "G-mean"),
           ("mcc", "MCC")]
PANEL_C = [("split_share", "% clonotypes whose own cells\nsplit across P_TR = 0.5")]

# predicTCR's published PDAC grid, and every rate derivable from it.
PREDICTCR_GRID = dict(TP=55, FP=6, TN=49, FN=8)


def predictcr_metrics():
    g = PREDICTCR_GRID
    m = cm.counts_and_rates(
        np.r_[np.ones(g["TP"] + g["FN"]), np.zeros(g["TN"] + g["FP"])].astype(int),
        np.r_[np.ones(g["TP"]), np.zeros(g["FN"]), np.zeros(g["TN"]), np.ones(g["FP"])].astype(int),
    )
    m["auc"] = cm.PREDICTCR_POOLED          # 0.88, as published
    m["macro_auc"] = cm.PREDICTCR_MACRO     # 0.796, mean of their Fig. 3d
    m["pr_auc"] = np.nan                    # not reported
    m["split_share"] = np.nan               # no per-cell output released
    return m


def collect(results_dir):
    """One row per learner, every metric in PANEL_A/B/C, recomputed from that
    learner's clonotype table so a single code path produces all of them."""
    rows, per_patient = [], {}
    for arm, label, _ in ARMS:
        cp = results_dir / f"clonotype_predictions_{arm}.csv"
        op = results_dir / f"oof_predictions_{arm}.csv"
        pp = results_dir / f"clonotype_metrics_per_patient_{arm}.csv"
        for p in (cp, op, pp):
            if not p.exists():
                sys.exit(f"missing {p} -- run model_comparison_clonotype.py first")

        clono, oof = pd.read_csv(cp), pd.read_csv(op)
        y_pred = (clono["call"] == "Reactive").astype(int)
        m = cm.counts_and_rates(clono["y_true"], y_pred)
        m.update(cm.ranking_metrics(clono["y_true"], clono["score"]))

        per_pt = pd.read_csv(pp)
        m["macro_auc"] = per_pt.loc[~per_pt["single_class"], "auc"].mean()

        # The share of MULTI-CELL clonotypes whose cells straddle 0.5 -- i.e.
        # the model calls some of a clonotype's cells TR and others NTR. A
        # singleton cannot disagree with itself, so it is excluded rather than
        # counted as agreement, which would dilute the measure by 19/118.
        hits = (oof.assign(h=(oof["P_TR"] >= 0.5).astype(int))
                .groupby("clonotype_id", observed=True)["h"].agg(["sum", "size"]))
        multi = hits[hits["size"] > 1]
        m["split_share"] = float(((multi["sum"] > 0) &
                                  (multi["sum"] < multi["size"])).mean())
        m["n_multi"] = len(multi)
        m["model"], m["label"] = arm, label
        rows.append(m)
        per_patient[arm] = per_pt.set_index("patient")

    return pd.DataFrame(rows).set_index("model"), per_patient


def collect_cell(results_dir):
    """The same metric set, but with the CELL as the unit: 3,990 held-out cells
    instead of 118 clonotypes, scored at a Fisher-Jenks break refit on the
    cell-level P_TR distribution.

    This is the pseudo-replicated view and is reported for continuity with
    plots_training.py, not as the headline. The 3,990 cells carry only 118
    independent labels -- TIPC309's 1,049-cell reactive clone contributes 1,049
    correlated rows behind one measurement -- so every n here is inflated and
    every confidence interval derived from it would be too narrow. It is also
    why no predicTCR bar appears on the cell-level figures: they report
    clonotype-level only, and there is nothing of theirs to compare against.
    """
    rows, per_patient = [], {}
    for arm, label, _ in ARMS:
        op = results_dir / f"oof_predictions_{arm}.csv"
        if not op.exists():
            sys.exit(f"missing {op} -- run model_comparison_clonotype.py first")
        oof = pd.read_csv(op)

        thr = cm.fj_threshold(oof["P_TR"])
        y_pred = (oof["P_TR"] >= thr).astype(int)
        m = cm.counts_and_rates(oof["y_true"], y_pred)
        m.update(cm.ranking_metrics(oof["y_true"], oof["P_TR"]))

        per_pt = cm.per_group_table(oof, "held_out_patient", "y_true", "P_TR", thr)
        per_pt = per_pt.rename(columns={"held_out_patient": "patient"})
        m["macro_auc"] = per_pt.loc[~per_pt["single_class"], "auc"].mean()

        # Panel C at the CELL break, so panels B and C of this figure are read
        # at the same threshold. The clonotype figure's panel C uses 0.5, so
        # the two numbers are not interchangeable -- each axis says which.
        hits = (oof.assign(h=y_pred)
                .groupby("clonotype_id", observed=True)["h"].agg(["sum", "size"]))
        multi = hits[hits["size"] > 1]
        m["split_share"] = float(((multi["sum"] > 0) &
                                  (multi["sum"] < multi["size"])).mean())
        m["fj_threshold"], m["model"], m["label"] = thr, arm, label
        rows.append(m)
        per_patient[arm] = per_pt.set_index("patient")

    return pd.DataFrame(rows).set_index("model"), per_patient


def _bars(ax, metrics, table, ref, ylim, fmt="{:.3f}", show_ref=True):
    """One grouped-bar panel: a group per metric, a bar per learner."""
    n = len(ARMS) + (1 if show_ref else 0)
    width = 0.84 / n
    xs = np.arange(len(metrics))

    for i, (arm, label, color) in enumerate(ARMS):
        vals = [table.loc[arm, k] for k, _ in metrics]
        # 2px surface gap between adjacent fills, per the mark spec
        ax.bar(xs + (i - (n - 1) / 2) * width, vals, width * 0.9,
               label=label, color=color, edgecolor="white", linewidth=1.0, zorder=3)
        for x, v in zip(xs + (i - (n - 1) / 2) * width, vals):
            if np.isfinite(v):
                ax.text(x, v + ylim[1] * 0.018, fmt.format(v), ha="center", va="bottom",
                        fontsize=6.4, color=TEXT, rotation=90, zorder=4)

    if show_ref:
        i = len(ARMS)
        vals = [ref[k] for k, _ in metrics]
        pos = xs + (i - (n - 1) / 2) * width
        ax.bar(pos, [0 if not np.isfinite(v) else v for v in vals], width * 0.9,
               label=REF_LABEL, color=REF_COLOR, edgecolor="white", linewidth=1.0,
               hatch="///", zorder=3)
        for x, v in zip(pos, vals):
            if np.isfinite(v):
                ax.text(x, v + ylim[1] * 0.018, fmt.format(v), ha="center", va="bottom",
                        fontsize=6.4, color=TEXT, rotation=90, zorder=4)
            else:
                ax.text(x, ylim[1] * 0.02, "not\nreported", ha="center", va="bottom",
                        fontsize=5.6, color=MUTED, style="italic", zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in metrics], fontsize=8)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, length=0)


def figure_metrics(table, ref, out_png, dpi, unit="clonotype",
                   n_units="118 clonotypes (63 TR / 55 NTR)",
                   breaks="0.487-0.613", show_ref=True, split_label=None,
                   pooled_tick="pooled, 118"):
    # A and C share the top row (few metrics each); B takes the full width
    # below, because eight metric groups squeezed into a half-width column
    # makes every bar a tall thin spike and the value labels collide.
    fig = plt.figure(figsize=(15.0, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.06], width_ratios=[1.5, 1],
                          hspace=0.40, wspace=0.17,
                          left=0.052, right=0.988, top=0.885, bottom=0.095)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, :])

    panel_c = PANEL_C if split_label is None else [(PANEL_C[0][0], split_label)]
    panel_a = [(k, lab.replace("pooled, 118", pooled_tick)) for k, lab in PANEL_A]

    _bars(ax_a, panel_a, table, ref, (0, 1.0), show_ref=show_ref)
    ax_a.set_title(f"A  Threshold-free: does the model rank {unit}s correctly?",
                   fontsize=9.5, fontweight="bold", color=TEXT, loc="left", pad=8)
    ax_a.axhline(0.5, color="#b0b0aa", linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    ax_a.text(ax_a.get_xlim()[1], 0.5, " chance ", ha="right", va="bottom",
              fontsize=6.6, color=MUTED, style="italic")

    _bars(ax_b, PANEL_B, table, ref, (0, 1.0), show_ref=show_ref)
    ax_b.set_title(f"B  At each model's own Fisher-Jenks break "
                   f"(breaks differ: {breaks}, so these mix ranking with threshold placement)",
                   fontsize=9.5, fontweight="bold", color=TEXT, loc="left", pad=8)

    _bars(ax_c, panel_c, table, ref, (0, 1.0), fmt="{:.0%}", show_ref=show_ref)
    ax_c.set_title("C  Internal disagreement -- LOWER IS BETTER",
                   fontsize=9.5, fontweight="bold", color="#8c3b2f", loc="left", pad=8)
    ax_c.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_c.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

    fig.suptitle(f"Five learners, one protocol: {unit}-level metrics on the n=118 label set",
                 fontsize=13, fontweight="bold", color=TEXT, x=0.052, ha="left", y=0.968)
    if unit == "clonotype":
        lines = [f"Patient-level LOGO-CV, {n_units} from 9 patients. Clonotype score = mean of "
                 "its cells' out-of-fold P_TR. Higher is better in A and B; lower is better in C."]
    else:
        lines = [f"Patient-level LOGO-CV, {n_units} from 9 patients, one row per held-out cell. "
                 "Higher is better in A and B; lower is better in C.",
                 "Pseudo-replicated: these 3,990 cells carry only 118 independent labels, so every "
                 "n is inflated. No predicTCR bar -- they report clonotype level only."]
    for k, line in enumerate(lines):
        fig.text(0.052, 0.930 - k * 0.019, line, fontsize=8.4, color=MUTED, ha="left")

    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.52, 0.012))
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_png


def figure_per_patient(per_patient, out_png, dpi, unit="clonotype", show_ref=True):
    patients = sorted(next(iter(per_patient.values())).index)
    n = len(ARMS) + (1 if show_ref else 0)
    width = 0.84 / n
    xs = np.arange(len(patients))

    fig, ax = plt.subplots(figsize=(14.0, 5.8))
    fig.subplots_adjust(left=0.055, right=0.988, top=0.80, bottom=0.145)

    for i, (arm, label, color) in enumerate(ARMS):
        t = per_patient[arm]
        vals = [t.loc[p, "auc"] if p in t.index else np.nan for p in patients]
        pos = xs + (i - (n - 1) / 2) * width
        ax.bar(pos, [0 if not np.isfinite(v) else v for v in vals], width * 0.9,
               label=label, color=color, edgecolor="white", linewidth=1.0, zorder=3)
        for x, v in zip(pos, vals):
            if np.isfinite(v):
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=6.6, color=TEXT, rotation=90, zorder=4)

    if show_ref:
        pos = xs + (len(ARMS) - (n - 1) / 2) * width
        ref = [cm.PREDICTCR_FIG3D.get(p, np.nan) for p in patients]
        ax.bar(pos, [0 if not np.isfinite(v) else v for v in ref], width * 0.9,
               label=REF_LABEL, color=REF_COLOR, edgecolor="white", linewidth=1.0,
               hatch="///", zorder=3)
        for x, v in zip(pos, ref):
            if np.isfinite(v):
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=6.6, color=TEXT, rotation=90, zorder=4)

    # Single-class patients: shade the group and say so, rather than drawing a
    # zero bar that reads as "the model scored 0 here".
    for j, p in enumerate(patients):
        t = next(iter(per_patient.values()))
        if bool(t.loc[p, "single_class"]):
            ax.axvspan(j - 0.5, j + 0.5, color="#f4f4f1", zorder=1)
            ax.text(j, 0.46, "AUC undefined\n(single-class patient)", ha="center",
                    va="center", fontsize=7.4, color=MUTED, style="italic", zorder=4)

    ax.axhline(0.5, color="#8c3b2f", linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
    ax.text(-0.44, 0.515, "chance", ha="left", va="bottom",
            fontsize=7.4, color="#8c3b2f", style="italic")

    nice = {p: f"{p}\n({int(next(iter(per_patient.values())).loc[p, 'n']):,} {unit}s)"
            for p in patients}
    ax.set_xticks(xs)
    ax.set_xticklabels([nice[p] for p in patients], fontsize=8.4)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel(f"{unit}-level AUC", fontsize=9.5, color=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, length=0)

    fig.suptitle(f"{unit.capitalize()}-level AUC per held-out patient, by learner",
                 fontsize=13, fontweight="bold", color=TEXT, x=0.055, ha="left", y=0.965)
    note = ("Each patient was held out of training entirely. A bar below the dashed line ranks "
            f"that patient's {unit}s worse than chance. "
            + ("Patient AUCs rest on 5-34 clonotypes, so single bars are noisy -- TIPC413 has 5."
               if unit == "clonotype" else
               "Cell counts are large (78-1,939) but carry only 5-34 independent labels, so these "
               "bars look far more precise than they are."))
    fig.text(0.055, 0.905, note, fontsize=8.4, color=MUTED, ha="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.095),
              ncol=6 if show_ref else 5, frameon=False, fontsize=9)
    fig.savefig(out_png, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(HERE / "results" / "model_comparison_11gene"))
    ap.add_argument("--out-dir", default=str(HERE / "figures_11gene" / "model_comparison"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table, per_patient = collect(results_dir)
    ref = predictcr_metrics()

    show = [k for k, _ in PANEL_A + PANEL_B + PANEL_C]
    tidy = table[["label"] + show].copy()
    tidy.to_csv(out_dir / "data_model_comparison_metrics.csv")
    print(tidy.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\npredicTCR reference: " +
          "  ".join(f"{k}={ref[k]:.3f}" for k in show if np.isfinite(ref[k])))

    written = [
        figure_metrics(table, ref, out_dir / "model_comparison_metrics.png", args.dpi),
        figure_per_patient(per_patient, out_dir / "model_comparison_per_patient_auc.png",
                           args.dpi),
    ]

    # Cell level, as its OWN pair of figures -- never merged into the clonotype
    # ones. The two units answer different questions, and a shared axis would
    # invite reading 3,990 cells as 3,990 measurements when they carry 118.
    ctable, cper_patient = collect_cell(results_dir)
    ctidy = ctable[["label"] + show + ["fj_threshold"]].copy()
    ctidy.to_csv(out_dir / "data_model_comparison_metrics_cell.csv")
    print("\nCELL LEVEL\n" + ctidy.to_string(float_format=lambda v: f"{v:.3f}"))
    breaks = f"{ctable['fj_threshold'].min():.3f}-{ctable['fj_threshold'].max():.3f}"
    written += [
        figure_metrics(ctable, ref, out_dir / "model_comparison_metrics_cell.png",
                       args.dpi, unit="cell",
                       n_units="3,990 cells (1,608 TR / 2,382 NTR)",
                       breaks=breaks, show_ref=False, pooled_tick="pooled, 3,990",
                       split_label="% clonotypes whose own cells\nsplit across the cell-level break"),
        figure_per_patient(cper_patient,
                           out_dir / "model_comparison_per_patient_auc_cell.png",
                           args.dpi, unit="cell", show_ref=False),
    ]
    print("\n" + "\n".join(f"wrote {f}" for f in written))


if __name__ == "__main__":
    main()
