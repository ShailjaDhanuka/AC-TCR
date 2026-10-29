"""
plot_routes_panels.py

The route comparison across an arbitrary set of (learner, feature set) panels,
so the model you are choosing between sits beside the one you are choosing
against on identical axes.

plot_elasticnet_routes.py does one learner in two feature sets. This takes a
panel list instead -- the default is the elastic net's two feature sets plus
the 11-gene random forest, which is the decision actually on the table.

Colour still follows the ROUTE: the panel header carries learner and feature
set, so route is the only entity being distinguished inside an axes. Holding
the two route hues fixed across panels is what lets the eye compare the route
gap between panels instead of re-learning a legend per panel.

Reads results/label_routes/label_routes_metrics.csv (written by label_routes.py).
Usage:
  python plot_routes_panels.py
  python plot_routes_panels.py --panels elasticnet_lr:11gene random_forest:11gene
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                   # noqa: E402
import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

HERE = Path(__file__).resolve().parent

# validate_palette.js "#2a78d6,#eb6834" --mode light -> ALL CHECKS PASS,
# worst CVD dE 24.7 (protan), normal-vision dE 33.6.
ROUTE_COLOR = {"clonotype_first": "#2a78d6", "cell_first": "#eb6834"}
ROUTE_LABEL = {"clonotype_first": "Route 1 - clonotype first  (average over the clone, then break)",
               "cell_first": "Route 2 - cell first  (break on the raw cell scores)"}
TEXT, MUTED, GRID = "#1f2328", "#5c6670", "#dde3ea"

ARM_NAME = {"elasticnet_lr": "Elastic net", "random_forest": "Random forest",
            "xgboost": "XGBoost", "logistic": "Logistic",
            "gradient_boosting": "Gradient boosting"}
FS_NAME = {"12feat": "11 genes + clone_size_norm", "11gene": "11 genes only"}

ROWS = [
    ("clono_auc_pooled", "AUC (pooled, 118 clones)", "clonotype"),
    ("clono_auc_macro", "AUC (macro, 7 patients)", "clonotype"),
    ("clono_pr_auc", "PR-AUC", "clonotype"),
    ("clono_accuracy", "Accuracy", "clonotype"),
    ("clono_balanced_accuracy", "Balanced accuracy", "clonotype"),
    ("clono_precision", "Precision", "clonotype"),
    ("clono_sensitivity", "Sensitivity  (= recall)", "clonotype"),
    ("clono_specificity", "Specificity", "clonotype"),
    ("clono_f1", "F1", "clonotype"),
    ("clono_gmean", "G-mean  sqrt(sens x spec)", "clonotype"),
    ("clono_mcc", "MCC   (scale -1 to 1)", "clonotype"),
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
    ("cell_mcc", "MCC   (scale -1 to 1)", "cell"),
]
N_RANKING = 3          # first three rows of each block need no threshold
ROUTES = ("clonotype_first", "cell_first")


def draw(res, panels, out_png, dpi):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb"})

    n = len(panels)
    # Width per panel is held near the 2-panel figure's 5.6" so the intervals
    # keep the same visual length; only the canvas grows.
    W = 6.0 + 4.75 * n
    fig, axes = plt.subplots(1, n, figsize=(W, 15.4), sharey=True)
    axes = np.atleast_1d(axes)
    left = 3.15 / W                      # fixed 3.15" gutter for the row labels
    fig.subplots_adjust(left=left, right=0.988, top=0.9215, bottom=0.070,
                        wspace=0.085)

    ys = {k: len(ROWS) - 1 - i for i, (k, _, _) in enumerate(ROWS)}

    # MCC lives on -1..1 and its interval runs below every rate, so autoscale
    # the left edge rather than clipping it silently at a fixed floor. Scan
    # only the panels actually drawn.
    keep = pd.concat([res[(res.arm == a) & (res.feature_set == f)]
                      for a, f in panels])
    vals = [keep.iloc[i][c] for i in range(len(keep))
            for k, _, _ in ROWS for c in (k, f"{k}_lo") if c in keep.columns]
    vals = [v for v in vals if pd.notna(v)]
    xlo = min(0.30, np.floor(min(vals) * 20) / 20 - 0.02) if vals else 0.30
    VCOL = 1.06          # x of the right-hand value column, just past the data

    for ax, (arm, fs) in zip(axes, panels):
        sub = res[(res.arm == arm) & (res.feature_set == fs)]
        ax.axvline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        # Band the two unit blocks so clonotype and cell rows never read as one
        # continuous list of comparable things -- they are two units.
        cell_ys = [ys[k] for k, _, u in ROWS if u == "cell"]
        ax.axhspan(min(cell_ys) - 0.5, max(cell_ys) + 0.5, color="#f1f0ec",
                   zorder=0)

        cf = sub[sub.route == "cell_first"]
        for k, _lab, _unit in ROWS:
            # Does this row carry both routes in THIS panel? Route 2 has no
            # clonotype metrics at all, so those rows are single by construction.
            paired = (not cf.empty) and k in cf and pd.notna(cf.iloc[0][k])
            for route in ROUTES:
                r = sub[sub.route == route]
                if r.empty or k not in r or pd.isna(r.iloc[0][k]):
                    continue
                x = r.iloc[0]
                v = float(x[k])
                dy = 0.17 if route == "clonotype_first" else -0.17
                y = ys[k] + (dy if paired else 0.0)
                lo, hi = x.get(f"{k}_lo"), x.get(f"{k}_hi")
                c = ROUTE_COLOR[route]
                if pd.notna(lo):
                    ax.plot([lo, hi], [y, y], color=c, lw=2.0,
                            solid_capstyle="round", zorder=3, alpha=0.55)
                    for b in (lo, hi):
                        ax.plot([b, b], [y - 0.09, y + 0.09], color=c, lw=1.6,
                                zorder=3)
                ax.plot(v, y, "o", ms=8.0, color=c, mec="white", mew=1.4,
                        zorder=5)
                # Fixed right-hand value column, on the point's own row: labels
                # placed above/below a point collide between adjacent rows
                # whenever two rows carry similar values.
                ax.text(VCOL, y, f"{v:.3f}", ha="left", va="center",
                        fontsize=7.8, color=c, zorder=6)

        # Separate the threshold-free rows from the ones read at the FJ break:
        # the first move only if the model changes, the rest move if the cut
        # moves, and conflating the two is how a threshold artefact gets read
        # as a model difference.
        for unit in ("clonotype", "cell"):
            yy = sorted((ys[k] for k, _, u in ROWS if u == unit), reverse=True)
            ax.axhline(yy[N_RANKING - 1] - 0.5, color=GRID, lw=1.0, zorder=2)

        ax.set_xlim(xlo, VCOL + 0.135)
        ax.set_ylim(-0.75, len(ROWS) - 0.15)
        ax.set_xticks(np.arange(np.ceil(xlo * 10) / 10, 1.01, 0.1))
        ax.set_xlabel("metric value", fontsize=9)
        ax.set_title(f"{ARM_NAME.get(arm, arm)}\n{FS_NAME.get(fs, fs)}",
                     fontsize=11.0, loc="left", pad=9, weight="bold")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

    ax = axes[0]
    ax.set_yticks([ys[k] for k, _, _ in ROWS])
    ax.set_yticklabels([lab for _, lab, _ in ROWS], fontsize=9.2)
    # Name the unit each block belongs to. Horizontal and inside the axes:
    # rotated text in the left margin collides with the row labels, which are
    # themselves long.
    for unit, txt in (("clonotype", "CLONOTYPE UNIT - 118"),
                      ("cell", "CELL UNIT - 3,990")):
        yy = [ys[k] for k, _, u in ROWS if u == unit]
        ax.text(0.012, max(yy) + 0.40, txt, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.2, color=MUTED, weight="bold")

    # fig.text with an explicit va="top", not suptitle: suptitle hangs down from
    # its y by its own font height, which on a figure this tall put it straight
    # through the first body line.
    tx = max(0.018, left - 0.145)
    fig.text(tx, 0.9960, "Both labelling routes, by model and feature set",
             ha="left", va="top", fontsize=16, weight="bold")
    fig.text(tx, 0.9775,
             "Point = estimate. Bar = 95% CI from 2,000 cluster-bootstrap draws "
             "resampling the 118 CLONOTYPES (the 9 patients for the macro rows), "
             "Fisher-Jenks refit in every draw.",
             va="top", fontsize=8.8, color=MUTED)
    fig.text(tx, 0.9668,
             "Within each block the top three rows are THRESHOLD-FREE; everything "
             "under the rule is read at the FJ break and moves when the cut moves. "
             "The clonotype block has one point per row because Route 2 never aggregates.",
             va="top", fontsize=8.8, color=MUTED)
    fig.text(tx, 0.9561,
             "Read the overlap, not the ranking -- a typical interval here is ~0.16 "
             "wide. On a PAIRED test the ROUTE difference is real for every learner "
             "(Route 1 higher at cell level); the model and feature-set differences are not.",
             va="top", fontsize=8.8, color=MUTED, style="italic")

    h = [plt.Line2D([], [], marker="o", ls="-", lw=2.0, ms=8,
                    color=ROUTE_COLOR[r], mec="white", mew=1.4) for r in ROUTES]
    fig.legend(h, [ROUTE_LABEL[r] for r in ROUTES], loc="lower center", ncol=2,
               frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.004))

    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    print(f"wrote {out_png}  ({n} panels)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=str(HERE / "results" / "label_routes" /
                                             "label_routes_metrics.csv"))
    ap.add_argument("--panels", nargs="+",
                    default=["elasticnet_lr:12feat", "elasticnet_lr:11gene",
                             "random_forest:11gene"],
                    help="arm:feature_set, one per panel, left to right")
    ap.add_argument("--out", default=str(HERE / "results" / "label_routes" /
                                         "routes_en_vs_rf.png"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    res = pd.read_csv(a.metrics)
    panels = [tuple(p.split(":", 1)) for p in a.panels]
    for arm, fs in panels:
        if res[(res.arm == arm) & (res.feature_set == fs)].empty:
            raise SystemExit(f"no rows for {arm}:{fs} in {a.metrics}")
    draw(res, panels, Path(a.out), a.dpi)


if __name__ == "__main__":
    main()
