"""
ablation_clonal_feature.py

What does clone_size_norm actually buy, and at which unit?

Motivation
----------
The production panel is 11 genes PLUS clone_size_norm (a within-patient
z-score of log1p(clone size)). In the 12-feature Random Forest that single
feature carries 41.9% of the Gini importance -- more than the next three
genes combined. But five of the six external datasets have no TCR/VDJ data,
so the feature cannot be computed for them at all, and inference.py's
original behaviour was to impute a constant 0.0.

That raises a question the project had only ever answered by assertion: is
the clonal feature load-bearing, and if so, for what? This script answers it
by running the SAME protocol as model_comparison_clonotype.py twice per arm --
once with all 12 features, once with the 11 genes alone -- and reporting both
clonotype-level and cell-level metrics.

The answer, and why it decided the external-inference design
-----------------------------------------------------------
Dropping the feature costs essentially nothing at CLONOTYPE level, and helps
the pooled number for every arm. It costs a great deal at CELL level, most of
all for the Random Forest (-0.116 AUC).

That asymmetry has a mechanical cause, not a mysterious one. clone_size_norm
is constant WITHIN a clonotype -- every cell of a clone shares its clone size.
At cell level it therefore hands every cell of a large clone the same
confident push, and large reactive clones contribute hundreds of cells each,
so it inflates a metric whose unit is already pseudo-replicated (3,990 cells
carry only 118 independent labels). Once scores are averaged to the clonotype,
that leverage disappears: the aggregation was already doing the same work.

So the Random Forest's headline 0.879 cell-level AUC was substantially clone
size amplified by pseudo-replication. The clonotype-level numbers -- the ones
that are actually reported, and the only ones comparable to predicTCR -- are
untouched by the feature's removal.

Two further findings the table carries:
  - The RF's worst held-out patient improves from AUC 0.306 to 0.467 and its
    per-patient SD falls from 0.256 to 0.218 without the feature. Its single
    catastrophic below-chance patient was partly a clonal-feature artefact.
  - Pooled clonotype AUC rises for all three arms (XGBoost most, +0.052),
    because the feature was pulling the pooled ranking toward whichever
    patients happened to have the most expanded clones.

Hence production_models_11gene.py, and hence inference.py now refusing to
impute a constant into a bundle that was trained with the feature.

Output (under --output-dir, default results/ablation_clonal/)
  ablation_clonal.csv            one row per (arm, feature set)
  ablation_clonal_perpatient.csv per held-out patient, both feature sets
  ablation_clonal.png            the figure

Usage (from MANUSCRIPT/):
  python ablation_clonal_feature.py
  python ablation_clonal_feature.py --arms random_forest --skip-figure

Requires: anndata, scikit-learn, xgboost, pandas, numpy, matplotlib, jenkspy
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "NEW_MODEL_ANALYSIS"))

import clonotype_metrics as cm                    # noqa: E402
import model_comparison_clonotype as mcc          # noqa: E402
import predictcr_style_training as px             # noqa: E402
import training as t                              # noqa: E402

ARMS = ["elasticnet_lr", "random_forest", "xgboost"]
ARM_LABEL = {"elasticnet_lr": "Elastic-net LR", "random_forest": "Random forest",
             "xgboost": "XGBoost", "gbt": "GBT (sklearn)",
             "logistic": "Logistic (plain)"}
ARM_COLOR = {"elasticnet_lr": "#2a78d6", "random_forest": "#1baf7a",
             "xgboost": "#e87ba4", "gbt": "#eda100", "logistic": "#eb6834"}

SETS = [("with_clonal", "11 genes + clone_size_norm"),
        ("genes_only", "11 genes only")]
TEXT, MUTED, GRID = "#1a1a19", "#6b6b66", "#e3e3df"

# Metrics shown, in the order that tells the story: clonotype first (the
# reported unit), cell last (where the loss actually lands).
PANELS = [("clono_macro", "Clonotype AUC\n(macro, 7 patients)"),
          ("clono_pooled", "Clonotype AUC\n(pooled, 118)"),
          ("clono_acc", "Clonotype accuracy\n(at each arm's FJ break)"),
          ("cell_pooled", "CELL AUC\n(pooled, 3,990)")]


def run_one(arm, tag, X, y, groups, h5ad, clonotype_col):
    print(f"\n=== {arm} / {tag} ({X.shape[1]} features) ===", flush=True)
    folds, oof = mcc.run_logo_cv(arm, X, y, groups)
    oof = px.attach_clonotypes(oof, h5ad, clonotype_col)
    clono, per_pt, head = mcc.score_arm(arm, oof, clonotype_col,
                                        set(cm.PREDICTCR_FIG3D))
    # Cell-level pooled AUC on the same out-of-fold probabilities, so the two
    # units are read off one model rather than two runs.
    cell_pooled = cm.ranking_metrics(oof["y_true"], oof["P_TR"])["auc"]
    pp = per_pt["auc"].dropna()
    row = {"arm": arm, "features": tag, "n_features": X.shape[1],
           "clono_macro": head["macro_auc"], "clono_pooled": head["pooled_auc"],
           "clono_acc": head["pooled_accuracy"], "cell_pooled": cell_pooled,
           "clono_pt_sd": pp.std(), "clono_pt_min": pp.min(),
           "fj_threshold": head["fj_threshold"],
           "pooled_TP": head["pooled_TP"], "pooled_FP": head["pooled_FP"],
           "pooled_TN": head["pooled_TN"], "pooled_FN": head["pooled_FN"]}
    print(f"  -> clonotype macro={row['clono_macro']:.3f} pooled={row['clono_pooled']:.3f} "
          f"acc={row['clono_acc']:.3f} | cell pooled={cell_pooled:.3f}")
    pt = per_pt.reset_index()
    pt.insert(0, "features", tag)
    pt.insert(0, "arm", arm)
    return row, pt


def figure(res, out_png, dpi):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
    })
    arms = [a for a in ARMS if a in set(res["arm"])]
    fig, ax = plt.subplots(figsize=(13.4, 6.4))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.145)

    # One x slot per (metric, arm); the two feature sets sit side by side
    # within it -- the comparison the figure exists to make is within-arm,
    # so they must be adjacent, not in separate panels.
    xs, labels, centres = [], [], []
    x = 0.0
    for mkey, mlab in PANELS:
        for arm in arms:
            sub = res[(res["arm"] == arm)].set_index("features")
            for j, (tag, _tlab) in enumerate(SETS):
                v = sub.loc[tag, mkey]
                pos = x + j * 0.40
                # Solid = with the feature, hatched = without. The hatch is the
                # secondary encoding, so the pair stays distinguishable in
                # greyscale and under any CVD.
                ax.bar(pos, v, 0.36, color=ARM_COLOR[arm],
                       alpha=1.0 if j == 0 else 0.42,
                       hatch=None if j == 0 else "///",
                       edgecolor="white", linewidth=1.0, zorder=3)
                ax.text(pos, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.8, color=TEXT, rotation=90, zorder=5)
            # The delta goes in the clear band above the tallest bar (0.879 +
            # its label), not at the baseline -- down there it is drawn over
            # the bars themselves and becomes unreadable.
            d = sub.loc["genes_only", mkey] - sub.loc["with_clonal", mkey]
            ax.text(x + 0.20, 0.955, f"{d:+.3f}", ha="center", va="center",
                    fontsize=7.8, color="#b3261e" if d < -0.02 else MUTED,
                    fontweight="bold" if d < -0.02 else "normal", zorder=5)
            xs.append(x + 0.20)
            labels.append(ARM_LABEL[arm].replace(" ", "\n", 1))
            x += 1.05
        centres.append(x - 1.05 * len(arms) / 2 - 0.325)
        x += 0.55

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("metric value")
    for c, (_mkey, mlab) in zip(centres, PANELS):
        ax.text(c, 1.035, mlab, ha="center", va="bottom", fontsize=9.6,
                color=TEXT, transform=ax.get_xaxis_transform(), clip_on=False)
    for x0 in [centres[i] + (centres[i + 1] - centres[i]) / 2 for i in range(len(centres) - 1)]:
        ax.axvline(x0, color=GRID, linewidth=1.2, zorder=1)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#8a8a84", edgecolor="white"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#8a8a84", alpha=0.42,
                             hatch="///", edgecolor="white")]
    ax.legend(handles, [s[1] for s in SETS], frameon=False, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=2)

    fig.suptitle("What the clonal feature buys, and at which unit",
                 fontsize=14.5, x=0.065, ha="left", y=0.975)
    fig.text(0.065, 0.908,
             "Same LOGO-CV protocol both ways; only the feature set changes. The number under each "
             "pair is the change from dropping clone_size_norm (red when it costs more than 0.02).",
             fontsize=8.4, color=MUTED, ha="left")
    fig.text(0.065, 0.874,
             "Clonotype-level transfer is unaffected -- pooled AUC even improves for all three arms. "
             "The loss is concentrated at CELL level, because clone size is constant within a "
             "clonotype and so inflates a pseudo-replicated metric.",
             fontsize=8.4, color=MUTED, ha="left")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"))
    ap.add_argument("--output-dir", default=str(HERE / "results" / "ablation_clonal"))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--clonotype-col", default="clonotype_id")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--skip-figure", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="redraw the figure from an existing ablation_clonal.csv")
    a = ap.parse_args()

    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ablation_clonal.csv"

    if a.reuse:
        res = pd.read_csv(csv_path)
    else:
        adata = ad.read_h5ad(a.input_h5ad)
        X, y, groups, feature_cols = t.build_dataset(adata)
        genes_only = [c for c in feature_cols if c != t.CLONAL_FEATURE_COL]
        assert len(genes_only) == len(feature_cols) - 1, "clonal feature not found to drop"

        rows, pts = [], []
        for arm in a.arms:
            for tag, _lab in SETS:
                cols = feature_cols if tag == "with_clonal" else genes_only
                row, pt = run_one(arm, tag, X[cols], y, groups, a.input_h5ad,
                                  a.clonotype_col)
                rows.append(row)
                pts.append(pt)
        res = pd.DataFrame(rows)
        res.to_csv(csv_path, index=False)
        pd.concat(pts, ignore_index=True).to_csv(
            out_dir / "ablation_clonal_perpatient.csv", index=False)

    print("\n" + "=" * 86)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {csv_path}")

    if not a.skip_figure:
        p = figure(res, out_dir / "ablation_clonal.png", a.dpi)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
