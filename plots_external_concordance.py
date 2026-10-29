"""
plots_external_concordance.py

Cross-model agreement on the six external datasets, where there are no labels.

Why this figure exists
----------------------
On the PDAC training data the three arms can be ranked against ground truth.
On the external datasets nothing can: there is no reactivity assay, so "which
arm is right" is unanswerable. What IS answerable, and what actually matters
before any downstream biology is built on these calls, is whether the three
arms are describing the same cells. Three models that agree on 92% of cells
support a conclusion; three that agree on 55% mean the conclusion depends on
an arbitrary choice of learner, and that has to be visible rather than buried.

Figure 1 -- external_model_concordance.png
  A  Reactive fraction per dataset, one bar per arm. The headline comparison:
     do the arms even agree on how much of each tumour is reactive?
  B  Pairwise agreement on the Reactive/Bystander call (3 pairs x 6 datasets).
     Cohen's kappa alongside raw agreement, because raw agreement is inflated
     whenever one class dominates -- a dataset called 90% Bystander by both
     arms scores 0.82 agreement from the marginals alone.
  C  Spearman rank correlation of P_TR between arms. This separates the two
     ways arms can disagree: a low kappa with a HIGH rank correlation means
     the arms rank cells the same way and only their Fisher-Jenks breaks
     differ (a thresholding artefact, fixable); a low rank correlation means
     they genuinely disagree about which cells look reactive.
  D  Consensus tiers: what share of each dataset's cells are called Reactive
     by 3, 2, 1 or 0 arms.

Figure 2 -- external_consensus_activation.png
  The validation that does not need labels. UCell activation score by
  consensus tier. The 12-gene activation signature (HAVCR2, CTLA4, CXCR6,
  VCAM1, ACP5, IGFLR1, GEM, KRT86, IFNG, GZMB, LAG3, ENTPD1) is computed from
  expression alone and never sees any model, so it is an independent readout.
  If the classifiers are tracking real biology, activation should rise
  monotonically with the number of arms calling a cell reactive -- and the
  unanimous cells should be the most activated. If it does not rise, the
  agreement in figure 1 is three models sharing a bias, not three models
  finding a signal.

  Kruskal-Wallis across tiers plus Mann-Whitney for 3-arm vs 0-arm, per
  dataset. These are CELL-level tests on tens of thousands of cells from a
  handful of patients, so the p-values are anti-conservative by orders of
  magnitude -- the effect size (median shift, rank-biserial r) is the number
  to read, and the figure says so on its face.

Usage (from MANUSCRIPT/):
  python plots_external_concordance.py
  python plots_external_concordance.py --results-dir inference_results_11gene

Requires: matplotlib, numpy, pandas, scipy
"""

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402
from scipy import stats                         # noqa: E402

HERE = Path(__file__).resolve().parent

# Same arm -> colour mapping as plots_model_comparison.py. Colour follows the
# learner, never its rank in this figure, so the two figure sets can be read
# against each other. The RF/XGBoost pair sits in the validator's 6-8 CVD
# floor band (dE 6.1 deutan), which is legal only with secondary encoding --
# hence the value label printed on every single bar, plus the legend.
ARMS = [
    ("elasticnet_lr", "Elastic-net LR", "#2a78d6"),
    ("random_forest", "Random forest", "#1baf7a"),
    ("xgboost",       "XGBoost",       "#e87ba4"),
]
DATASETS = [
    ("pancancer_zheng",  "Pan-cancer\n(Zheng)"),
    ("colorectal_pelka", "Colorectal\n(Pelka)"),
    ("breast_wu",        "Breast\n(Wu)"),
    ("breast_bassez",    "Breast\n(Bassez)"),
    ("kidney_krishna",   "Kidney\n(Krishna)"),
    ("hcc_sharma",       "HCC\n(Sharma)"),
]

TEXT = "#1a1a19"
MUTED = "#6b6b66"
GRID = "#e3e3df"
# Sequential ramp for the consensus tiers: one hue, light -> dark, so "more
# arms agree" reads as "darker" without a second colour dimension.
TIER_COLORS = {0: "#e8eef7", 1: "#a9c4e4", 2: "#5b8fcc", 3: "#1d4e89"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.axisbelow": True, "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    })


def load(results_dir, datasets):
    """One tidy frame per dataset: cell_id x arm P_TR/call, plus activation.

    Every arm must have scored exactly the same cells -- they ran on the same
    .h5ad through the same CD8 filter -- so an inner join that loses rows means
    something is wrong upstream, and this raises rather than quietly analysing
    whichever cells happen to be shared."""
    out = {}
    for key, _ in datasets:
        frames, act = {}, None
        for arm, _lab, _c in ARMS:
            p = Path(results_dir) / arm / key / f"{key}_cd8_scored_activation.csv"
            if not p.exists():
                print(f"  SKIP {key}: no scores for {arm} ({p})")
                frames = None
                break
            d = pd.read_csv(p, usecols=["cell_id", "patient", "P_TR", "reactivity_call",
                                        "ActivationScore_UCell"])
            frames[arm] = d.set_index("cell_id")
            if act is None:
                act = d.set_index("cell_id")[["patient", "ActivationScore_UCell"]]
        if not frames:
            continue

        n = {a: len(f) for a, f in frames.items()}
        if len(set(n.values())) != 1:
            raise SystemExit(f"{key}: arms scored different cell counts {n} -- "
                             f"rerun inference for this dataset")
        t = act.copy()
        for arm, f in frames.items():
            t[f"P_TR_{arm}"] = f["P_TR"].reindex(t.index)
            t[f"call_{arm}"] = f["reactivity_call"].reindex(t.index)
        if t.filter(like="P_TR_").isna().any().any():
            raise SystemExit(f"{key}: arms disagree on which cell_ids were scored")
        t["n_reactive_arms"] = sum((t[f"call_{a}"] == "Reactive").astype(int)
                                   for a, _l, _c in ARMS)
        out[key] = t
        print(f"  {key}: {len(t):,} cells x {len(ARMS)} arms")
    return out


def kappa(a, b):
    """Cohen's kappa for two binary call vectors. Raw agreement minus what the
    marginals would give by chance, over the room left above chance."""
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe >= 1.0 else (po - pe) / (1 - pe)


def concordance_table(data):
    rows = []
    for key, t in data.items():
        for (a1, l1, _), (a2, l2, _) in itertools.combinations(ARMS, 2):
            r1 = (t[f"call_{a1}"] == "Reactive").values
            r2 = (t[f"call_{a2}"] == "Reactive").values
            rho = stats.spearmanr(t[f"P_TR_{a1}"], t[f"P_TR_{a2}"]).statistic
            rows.append({"dataset": key, "pair": f"{l1.split()[0]} v {l2.split()[0]}",
                         "a1": a1, "a2": a2, "agreement": (r1 == r2).mean(),
                         "kappa": kappa(r1, r2), "spearman": rho})
    return pd.DataFrame(rows)


def _label_bars(ax, xs, vals, fmt="{:.2f}", rot=90, dy=0.012):
    """A value label on every bar. This is the secondary encoding that makes
    the RF/XGBoost hue pair legal under the palette validator, so it is not
    optional decoration -- removing it breaks the accessibility contract."""
    for x, v in zip(xs, vals):
        if np.isfinite(v):
            ax.text(x, v + dy, fmt.format(v), ha="center", va="bottom",
                    fontsize=6.4, color=TEXT, rotation=rot, zorder=5)


def figure_concordance(data, conc, out_png, dpi):
    keys = [k for k, _ in DATASETS if k in data]
    nice = {k: lab for k, lab in DATASETS}
    fig = plt.figure(figsize=(15.2, 10.4))
    gs = fig.add_gridspec(2, 2, hspace=0.60, wspace=0.17,
                          left=0.055, right=0.985, top=0.885, bottom=0.085)

    # ---- A: reactive fraction per arm
    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(keys), dtype=float)
    w = 0.80 / len(ARMS)
    for i, (arm, lab, col) in enumerate(ARMS):
        pos = xs + (i - (len(ARMS) - 1) / 2) * w
        vals = [(data[k][f"call_{arm}"] == "Reactive").mean() for k in keys]
        ax.bar(pos, vals, w * 0.9, label=lab, color=col, edgecolor="white",
               linewidth=1.0, zorder=3)
        _label_bars(ax, pos, vals)
    ax.set_xticks(xs)
    ax.set_xticklabels([nice[k] for k in keys], fontsize=8)
    ax.set_ylabel("share of CD8 cells called Reactive")
    ax.set_ylim(0, max(0.6, min(1.0, ax.get_ylim()[1])))
    ax.set_title("A  Reactive fraction, by learner", fontsize=10.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=8.4, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.115))

    # ---- B: pairwise agreement + kappa
    ax = fig.add_subplot(gs[0, 1])
    pairs = list(dict.fromkeys(conc["pair"]))
    w = 0.80 / len(pairs)
    for i, pr in enumerate(pairs):
        pos = xs + (i - (len(pairs) - 1) / 2) * w
        sub = conc[conc["pair"] == pr].set_index("dataset")
        agree = [sub.loc[k, "agreement"] for k in keys]
        kap = [sub.loc[k, "kappa"] for k in keys]
        ax.bar(pos, agree, w * 0.9, label=f"{pr}  (raw)",
               color="#c9d6e8", edgecolor="white", linewidth=0.8, zorder=2)
        ax.bar(pos, kap, w * 0.55, label=f"{pr}  (kappa)",
               color=["#2a78d6", "#1baf7a", "#e87ba4"][i], edgecolor="white",
               linewidth=0.8, zorder=3)
        _label_bars(ax, pos, kap)
    ax.set_xticks(xs)
    ax.set_xticklabels([nice[k] for k in keys], fontsize=8)
    ax.set_ylabel("agreement on the Reactive/Bystander call")
    ax.set_ylim(0, 1.0)
    ax.set_title("B  Pairwise call agreement -- pale bar raw, solid bar Cohen's kappa",
                 fontsize=10.5, loc="left", pad=8)
    # Only the kappa handles are named: the pale raw bars sit directly behind
    # them in the same x slot, so the title explains them and a second set of
    # six legend entries would be noise.
    h = [c for c, lab in zip(ax.containers, [l.get_label() for l in ax.containers])
         if "kappa" in lab]
    ax.legend(h, [pr for pr in pairs], frameon=False, fontsize=8.0, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.115))

    # ---- C: P_TR rank correlation
    ax = fig.add_subplot(gs[1, 0])
    for i, pr in enumerate(pairs):
        pos = xs + (i - (len(pairs) - 1) / 2) * w
        sub = conc[conc["pair"] == pr].set_index("dataset")
        vals = [sub.loc[k, "spearman"] for k in keys]
        ax.bar(pos, vals, w * 0.9, label=pr,
               color=["#2a78d6", "#1baf7a", "#e87ba4"][i], edgecolor="white",
               linewidth=1.0, zorder=3)
        _label_bars(ax, pos, vals)
    ax.set_xticks(xs)
    ax.set_xticklabels([nice[k] for k in keys], fontsize=8)
    ax.set_ylabel("Spearman rho of per-cell P_TR")
    ax.set_ylim(0, 1.0)
    ax.set_title("C  Do the arms RANK cells the same way?", fontsize=10.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=8.0, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.115))

    # ---- D: consensus tiers
    ax = fig.add_subplot(gs[1, 1])
    bottom = np.zeros(len(keys))
    for tier in (0, 1, 2, 3):
        vals = np.array([(data[k]["n_reactive_arms"] == tier).mean() for k in keys])
        ax.bar(xs, vals, 0.62, bottom=bottom, label=f"{tier} of 3",
               color=TIER_COLORS[tier], edgecolor="#fcfcfb", linewidth=2.0, zorder=3)
        for x, v, b in zip(xs, vals, bottom):
            if v > 0.045:
                ax.text(x, b + v / 2, f"{v:.0%}", ha="center", va="center",
                        fontsize=7.4, color=TEXT if tier < 2 else "#ffffff", zorder=5)
        bottom += vals
    ax.set_xticks(xs)
    ax.set_xticklabels([nice[k] for k in keys], fontsize=8)
    ax.set_ylabel("share of CD8 cells")
    ax.set_ylim(0, 1.0)
    ax.set_title("D  How many arms call each cell Reactive?", fontsize=10.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=8.0, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.09), title=None)

    fig.suptitle("Three learners, six external datasets, no labels: do they describe the same cells?",
                 fontsize=14.5, x=0.055, ha="left", y=0.965)
    fig.text(0.055, 0.918,
             "All three arms are the 11-gene panel (no clonal feature), so differences here are the "
             "learner alone, not the feature set. Each arm sets its own Fisher-Jenks break per "
             "dataset, which is why B can be low while C is high.",
             fontsize=8.4, color=MUTED, ha="left")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_png


def activation_table(data):
    """Per dataset: activation by consensus tier, plus the tests."""
    rows, tests = [], []
    for key, t in data.items():
        groups = []
        for tier in (0, 1, 2, 3):
            v = t.loc[t["n_reactive_arms"] == tier, "ActivationScore_UCell"].dropna()
            groups.append(v)
            rows.append({"dataset": key, "tier": tier, "n": len(v),
                         "median": v.median() if len(v) else np.nan,
                         "q1": v.quantile(0.25) if len(v) else np.nan,
                         "q3": v.quantile(0.75) if len(v) else np.nan})
        nz = [g for g in groups if len(g) > 1]
        kw = stats.kruskal(*nz) if len(nz) > 1 else None
        lo, hi = groups[0], groups[3]
        if len(lo) > 1 and len(hi) > 1:
            u = stats.mannwhitneyu(hi, lo, alternative="two-sided")
            # rank-biserial r: the effect size to read instead of the p-value
            r_rb = 2 * u.statistic / (len(hi) * len(lo)) - 1
            shift = hi.median() - lo.median()
        else:
            u, r_rb, shift = None, np.nan, np.nan
        # Trend across ALL cells, not just the tier medians -- this is the
        # claim the panel actually makes ("activation rises with consensus"),
        # and unlike a median comparison it does not hinge on two sparse
        # middle tiers.
        ok = t["ActivationScore_UCell"].notna()
        rho = stats.spearmanr(t.loc[ok, "n_reactive_arms"],
                              t.loc[ok, "ActivationScore_UCell"]).statistic
        # A strict np.diff >= 0 flags a 0.0001 median difference between two
        # small tiers as a reversal. Ties are not reversals: breast_bassez has
        # tier-1 and tier-2 medians of 0.0776 and 0.0775 on n=577 and n=460.
        meds = [g.median() for g in groups if len(g)]
        tol = 0.002
        drops = [d for d in np.diff(meds) if d < -tol]
        tests.append({"dataset": key,
                      "kruskal_H": kw.statistic if kw else np.nan,
                      "kruskal_p": kw.pvalue if kw else np.nan,
                      "mw_p_3v0": u.pvalue if u else np.nan,
                      "rank_biserial_3v0": r_rb, "median_shift_3v0": shift,
                      "spearman_trend": rho,
                      "n_tier3": len(hi), "n_tier0": len(lo),
                      "max_median_drop": min(np.diff(meds)) if len(meds) > 1 else np.nan,
                      "monotonic": not drops})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def figure_activation(data, tiers, tests, out_png, dpi):
    keys = [k for k, _ in DATASETS if k in data]
    nice = {k: lab.replace("\n", " ") for k, lab in DATASETS}
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14.6, 4.5 * nrow),
                             squeeze=False)
    fig.subplots_adjust(hspace=0.52, wspace=0.22, left=0.055, right=0.985,
                        top=0.855, bottom=0.075)
    ti = tests.set_index("dataset")

    for i, key in enumerate(keys):
        ax = axes[i // ncol][i % ncol]
        sub = tiers[tiers["dataset"] == key].set_index("tier")
        t = data[key]
        box = [t.loc[t["n_reactive_arms"] == k, "ActivationScore_UCell"].dropna().values
               for k in (0, 1, 2, 3)]
        bp = ax.boxplot(box, positions=[0, 1, 2, 3], widths=0.56, showfliers=False,
                        patch_artist=True, medianprops=dict(color=TEXT, linewidth=1.6),
                        whiskerprops=dict(color=MUTED, linewidth=1.0),
                        capprops=dict(color=MUTED, linewidth=1.0),
                        boxprops=dict(edgecolor="#fcfcfb", linewidth=1.6))
        for patch, tier in zip(bp["boxes"], (0, 1, 2, 3)):
            patch.set_facecolor(TIER_COLORS[tier])
        ticks = []
        for tier in (0, 1, 2, 3):
            n = int(sub.loc[tier, "n"]) if tier in sub.index else 0
            med = sub.loc[tier, "median"] if tier in sub.index else np.nan
            # Clear of the box (half-width 0.28), so the label never sits on
            # the median line it is labelling.
            if n:
                ax.text(tier + 0.32, med, f"{med:.3f}", ha="left", va="center",
                        fontsize=7.0, color=TEXT, zorder=6)
            ticks.append(f"{tier} of 3\nn={n:,}")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(ticks, fontsize=8.0)
        ax.set_xlim(-0.55, 3.75)      # room for the right-hand median labels
        ax.set_xlabel("arms calling the cell Reactive", fontsize=8.6, labelpad=8)
        ax.set_ylabel("UCell activation score", fontsize=8.8)
        r = ti.loc[key]
        flag = "monotonic" if r["monotonic"] else "NOT monotonic"
        ax.set_title(f"{nice[key]}\n{flag} · Spearman trend {r['spearman_trend']:.2f} · "
                     f"3v0 shift {r['median_shift_3v0']:+.3f}, "
                     f"rank-biserial r={r['rank_biserial_3v0']:.2f}",
                     fontsize=9.0, loc="left", pad=7)

    for j in range(len(keys), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    fig.suptitle("Independent check without labels: activation rises with model consensus",
                 fontsize=14.5, x=0.055, ha="left", y=0.975)
    fig.text(0.055, 0.925,
             "UCell scores the 12-gene activation signature from expression alone -- it never sees "
             "a model, a P_TR or a call, so it is not circular. Read the median shift and the "
             "rank-biserial r, NOT the p-values: these are cell-level tests on tens of thousands of",
             fontsize=8.4, color=MUTED, ha="left")
    fig.text(0.055, 0.906,
             "cells drawn from a handful of patients, so every p-value is anti-conservative by "
             "orders of magnitude. Boxes show the IQR; whiskers 1.5x IQR; outliers omitted.",
             fontsize=8.4, color=MUTED, ha="left")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(HERE / "inference_results_11gene"))
    ap.add_argument("--output-dir", default=str(HERE / "figures_11gene" / "concordance"))
    ap.add_argument("--datasets", nargs="+", default=[k for k, _ in DATASETS])
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    style()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    datasets = [(k, lab) for k, lab in DATASETS if k in a.datasets]

    print("Loading scores")
    data = load(a.results_dir, datasets)
    if not data:
        sys.exit(f"no scored datasets found under {a.results_dir}")

    conc = concordance_table(data)
    conc.to_csv(out / "data_concordance.csv", index=False)
    print("\nPairwise agreement")
    print(conc[["dataset", "pair", "agreement", "kappa", "spearman"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    tiers, tests = activation_table(data)
    tiers.to_csv(out / "data_activation_by_consensus.csv", index=False)
    tests.to_csv(out / "data_activation_tests.csv", index=False)
    print("\nActivation by consensus tier")
    print(tests.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    f1 = figure_concordance(data, conc, out / "external_model_concordance.png", a.dpi)
    f2 = figure_activation(data, tiers, tests,
                           out / "external_consensus_activation.png", a.dpi)
    print(f"\nwrote {f1}\nwrote {f2}")


if __name__ == "__main__":
    main()
