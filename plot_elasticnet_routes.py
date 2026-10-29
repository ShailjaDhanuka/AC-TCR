"""
plot_elasticnet_routes.py

One figure, one learner: the elastic net under both labelling routes and both
feature sets, with the intervals that say how much of it is real.

Why a dot-and-interval rather than bars: every number here carries a 95% CI
roughly 0.16 wide, and the whole point of the figure is to compare positions
against that width. Bars put ink where the uncertainty isn't and anchor the eye
at zero, which is not the reference anyone reads an AUC against.

Route 2 produces no clonotype-level metric at all -- it never aggregates -- so
the top three rows have a single point by construction, not a missing value.

Reads results/label_routes/label_routes_metrics.csv (written by label_routes.py).
Usage:  python plot_elasticnet_routes.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                   # noqa: E402
import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

HERE = Path(__file__).resolve().parent

# Colour follows the ROUTE here, not the learner: there is only one learner in
# this figure, so the route is the entity being distinguished.
# validate_palette.js "#2a78d6,#eb6834" --mode light -> ALL CHECKS PASS,
# worst CVD dE 24.7 (protan), normal-vision dE 33.6.
ROUTE_COLOR = {"clonotype_first": "#2a78d6", "cell_first": "#eb6834"}
ROUTE_LABEL = {"clonotype_first": "Route 1 — clonotype first  (average over the clone, then break)",
               "cell_first": "Route 2 — cell first  (break on the raw cell scores)"}
TEXT, MUTED, GRID = "#1f2328", "#5c6670", "#dde3ea"

# (column, label, unit-block). Clonotype rows first -- that is the reported
# unit -- then the cell rows where the two routes actually compete.
ROWS = [
    # threshold-free first: these do not move when the FJ break moves
    ("clono_auc_pooled", "AUC (pooled, 118 clones)", "clonotype"),
    ("clono_auc_macro", "AUC (macro, 7 patients)", "clonotype"),
    ("clono_pr_auc", "PR-AUC", "clonotype"),
    # everything below is read AT the Fisher-Jenks break
    ("clono_accuracy", "Accuracy", "clonotype"),
    ("clono_balanced_accuracy", "Balanced accuracy", "clonotype"),
    ("clono_precision", "Precision", "clonotype"),
    ("clono_sensitivity", "Sensitivity  (= recall)", "clonotype"),
    ("clono_specificity", "Specificity", "clonotype"),
    ("clono_f1", "F1", "clonotype"),
    ("clono_gmean", "G-mean  sqrt(sens x spec)", "clonotype"),
    ("clono_mcc", "MCC   (scale −1 to 1)", "clonotype"),
    ("cell_auc_pooled", "AUC (pooled, 3,990 cells)", "cell"),
    ("cell_auc_macro", "AUC (macro, per patient)", "cell"),
    ("cell_pr_auc", "PR-AUC", "cell"),
    ("cell_accuracy", "Accuracy", "cell"),
    ("cell_balanced_accuracy", "Balanced accuracy", "cell"),
    ("cell_precision", "Precision", "cell"),
    ("cell_sensitivity", "Sensitivity  (= recall)", "cell"),
    ("cell_specificity", "Specificity", "cell"),
    ("cell_f1", "F1", "cell"),
    ("cell_gmean", "G-mean  sqrt(sens x spec)", "cell"),
    ("cell_mcc", "MCC   (scale −1 to 1)", "cell"),
]
# The first three of each block need no threshold; the rest are read at the
# break, so a rule separates them.
N_RANKING = 3
PANELS = [("12feat", "11 genes + clone_size_norm"), ("11gene", "11 genes only")]


def draw(res, out_png, dpi):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb"})

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 15.4), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.9215, bottom=0.070, wspace=0.085)

    ys = {k: len(ROWS) - 1 - i for i, (k, _, _) in enumerate(ROWS)}

    # Autoscale the left edge: MCC lives on a -1..1 scale and its interval runs
    # well below every rate, so a fixed 0.30 floor would clip it silently.
    vals = [res.iloc[i][c] for i in range(len(res))
            for k, _, _ in ROWS for c in (k, f"{k}_lo") if c in res.columns]
    vals = [v for v in vals if pd.notna(v)]
    xlo = min(0.30, np.floor(min(vals) * 20) / 20 - 0.02) if vals else 0.30
    VCOL = 1.06          # x of the right-hand value column, just past the data

    for ax, (fs, fslab) in zip(axes, PANELS):
        ax.axvline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        # Band the two unit blocks so clonotype and cell rows never read as one
        # continuous list of six comparable things -- they are two units.
        cell_ys = [ys[k] for k, _, u in ROWS if u == "cell"]
        ax.axhspan(min(cell_ys) - 0.5, max(cell_ys) + 0.5,
                   color="#f1f0ec", zorder=0)

        for k, _lab, _unit in ROWS:
            for route in ("clonotype_first", "cell_first"):
                r = res[(res.feature_set == fs) & (res.route == route)]
                if r.empty or k not in r or pd.isna(r.iloc[0][k]):
                    continue
                x = r.iloc[0]
                v = float(x[k])
                # Route 2 and Route 1 share a row; nudge them apart so the
                # intervals never overprint.
                dy = 0.17 if route == "clonotype_first" else -0.17
                paired = (not pd.isna(res[(res.feature_set == fs) &
                                          (res.route == "cell_first")].iloc[0].get(k, np.nan)))
                y = ys[k] + (dy if paired else 0.0)
                lo, hi = x.get(f"{k}_lo"), x.get(f"{k}_hi")
                c = ROUTE_COLOR[route]
                if pd.notna(lo):
                    ax.plot([lo, hi], [y, y], color=c, lw=2.0, solid_capstyle="round",
                            zorder=3, alpha=0.55)
                    for b in (lo, hi):
                        ax.plot([b, b], [y - 0.09, y + 0.09], color=c, lw=1.6, zorder=3)
                ax.plot(v, y, "o", ms=8.0, color=c, mec="white", mew=1.4, zorder=5)
                # Values go in a fixed column at the right, on the point's own
                # row. Labelling above/below the point instead puts one row's
                # lower label next to the next row's upper one, and they
                # collide whenever two rows carry similar values.
                ax.text(VCOL, y, f"{v:.3f}", ha="left", va="center",
                        fontsize=7.8, color=c, zorder=6)

        # Separate the threshold-free rows from the ones read at the FJ break:
        # the first move only if the model changes, the rest move if the cut
        # moves, and conflating the two is how the threshold artefact gets read
        # as a model difference.
        for unit in ("clonotype", "cell"):
            yy = sorted((ys[k] for k, _, u in ROWS if u == unit), reverse=True)
            ax.axhline(yy[N_RANKING - 1] - 0.5, color=GRID, lw=1.0, zorder=2)

        ax.set_xlim(xlo, VCOL + 0.135)
        ax.set_ylim(-0.75, len(ROWS) - 0.15)
        ax.set_xticks(np.arange(np.ceil(xlo * 10) / 10, 1.01, 0.1))
        ax.set_xlabel("metric value", fontsize=9)
        ax.set_title(fslab, fontsize=11.0, loc="left", pad=9, weight="bold")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

    ax = axes[0]
    ax.set_yticks([ys[k] for k, _, _ in ROWS])
    ax.set_yticklabels([lab for _, lab, _ in ROWS], fontsize=9.2)
    # Name the unit each block belongs to. Horizontal and inside the axes:
    # rotated text in the left margin collides with the row labels, which are
    # themselves long.
    for unit, txt in (("clonotype", "CLONOTYPE UNIT — 118"), ("cell", "CELL UNIT — 3,990")):
        yy = [ys[k] for k, _, u in ROWS if u == unit]
        ax.text(0.012, max(yy) + 0.40, txt, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.2, color=MUTED, weight="bold")

    # fig.text with an explicit va="top" rather than suptitle: suptitle hangs
    # down from its y by its own font height, which on a figure this tall put
    # it straight through the first body line.
    fig.text(0.055, 0.9960, "Elastic net: both labelling routes, both feature sets",
             ha="left", va="top", fontsize=16, weight="bold")
    fig.text(0.055, 0.9775,
             "Point = estimate. Bar = 95% CI from 2,000 cluster-bootstrap draws resampling the 118 CLONOTYPES "
             "(the 9 patients for the macro rows), Fisher-Jenks refit in every draw.",
             va="top", fontsize=8.8, color=MUTED)
    fig.text(0.055, 0.9668,
             "Within each block the top three rows are THRESHOLD-FREE; everything under the rule is read at the FJ break "
             "and moves when the cut moves. The clonotype block has one point per row because Route 2 never aggregates.",
             va="top", fontsize=8.8, color=MUTED)
    fig.text(0.055, 0.9561,
             "Read the overlap, not the ranking -- a typical interval here is ~0.16 wide. On a PAIRED test the route "
             "difference is real (+0.104 cell AUC, CI +0.057 to +0.153); the feature-set difference is not.",
             va="top", fontsize=8.8, color=MUTED, style="italic")

    h = [plt.Line2D([], [], marker="o", ls="-", lw=2.0, ms=8, color=ROUTE_COLOR[r],
                    mec="white", mew=1.4) for r in ("clonotype_first", "cell_first")]
    fig.legend(h, [ROUTE_LABEL[r] for r in ("clonotype_first", "cell_first")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.6,
               bbox_to_anchor=(0.5, 0.004))

    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=str(HERE / "results" / "label_routes" /
                                             "label_routes_metrics.csv"))
    ap.add_argument("--arm", default="elasticnet_lr")
    ap.add_argument("--out", default=str(HERE / "results" / "label_routes" /
                                         "elasticnet_routes.png"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    res = pd.read_csv(a.metrics)
    res = res[res.arm == a.arm]
    if res.empty:
        raise SystemExit(f"no rows for arm {a.arm!r} in {a.metrics}")
    draw(res, Path(a.out), a.dpi)


if __name__ == "__main__":
    main()
