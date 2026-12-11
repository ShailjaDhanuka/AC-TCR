"""
plots_activation.py

Activation-score figures for the CD8 T cells of each test dataset: the UCell
activation score (activation_ucell.py) against the classifier's
Reactive/Bystander call (inference.py). Replaces the old
plots_activation.py + plots_per_patient.py pair (now in
to_delete_later/old_pipeline_2026-10-12/); the 75-gene secondary score and
every figure built on it are gone.

Input, per dataset (CD8 T cells only):
  inference_results/<dataset>/<dataset>_cd8_scored_activation.csv
      cell_id, Patient, Sample, Sample_original, Tissue, Treatment,
      P_TR, reactivity_call, ActivationScore_UCell
  final_dataset/<dataset>/<dataset>_allcells_final.h5ad
      the 12 activation genes (log-normalised .X), read for the scored
      cells only -- used by the gene dotplot

UNIT = SAMPLE (the Sample column). Every line / violin / ridge is one
sample, so tumour and normal, or pre- and on-treatment, are never pooled.
Samples are labelled with their original name (Sample_original) and
coloured by category, with the same colours as the CD8 composition plots
(to_delete_later/cd8_fraction_panels.py, CAT_COLOR):
  normal             Tissue == Normal
  untreated tumour   Tumor, Treatment NA
  treated tumour     Tumor, Treatment == Treated
  tumour (treatment unknown)   Tumor, Treatment == Unknown_status (2 Wu samples)

A sample is included when it has >= MIN_CELLS cells and >= MIN_CLASS_CELLS
reactive AND bystander cells; the same set is used by every figure.
"ratio" = reactive fraction = n_reactive / n_cells of the sample.
units_included.csv lists every sample and why it was left out.

Figures (each <name>.png + .pdf in figures/activation/<dataset>/, with the
plotted numbers in data/<name>.csv):
   1 gene_dotplot                        activation genes x Low/Int/High activation tertile
   2 violin_reactive_bystander           all cells, Reactive vs Bystander, Mann-Whitney
   3 activation_distribution             histogram + per-sample KDE (coloured by category)
   4 binned_quartile_violin              samples binned into 4 ratio quartiles, reactive cells
   5 ridgeline_by_ratio_quartile         same bins as a ridgeline
   6 dose_response_grid_median_mean      per sample: fraction reactive per activation quartile,
                                         x = bin median (solid) and bin mean (dashed)
   7 dose_response_overlay_ordinal       all samples overlaid, x = quartile rank
   8 dose_response_overlay_numeric       all samples overlaid, x = real score (bin midpoint)
   8b dose_response_overlay_numeric_reactive_x   same bins and y, x = median activation of the
                                         reactive cells in each bin (bins with < 5 reactive
                                         cells not drawn)
   9 per_donor_kde_reactive_bystander    per sample: KDE of reactive (solid) vs bystander (dashed)
  10 per_patient_ridgeline_all_cells     one ridge per sample, ordered by ratio
  11 per_patient_ridgeline_reactive      same, reactive cells only
  12 ratio_vs_shiftdistance_heatmap      ratio and Wasserstein distance from the
                                         lowest-ratio 25% of samples
  13 signed_median_diff_vs_ratio_trend           all cells
  14 signed_median_diff_vs_ratio_trend_reactive  reactive cells only
  15 signed_wasserstein_vs_ratio_trend           all cells
  15b signed_wasserstein_vs_ratio_trend_reactive reactive cells only
  16 violin_by_ratio_order               per sample reactive vs bystander, Mann-Whitney
plus significance_summary.csv (every test) and units_included.csv.

Usage (from MANUSCRIPT/):
  python plots_activation.py                          # all 6 test datasets
  python plots_activation.py --datasets breast_wu hcc_sharma
"""

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# anndata moved these from .experimental to .io in 0.11; this project runs
# against both, so import from whichever this environment provides.
try:
    from anndata.io import read_elem
except ImportError:                      # anndata < 0.11
    from anndata.experimental import read_elem
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import (gaussian_kde, mannwhitneyu, spearmanr, wasserstein_distance,
                         wilcoxon)

# this module lives in actcr/, so the project root is one level up
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from .data import _read_rows            # noqa: E402  (row-subset reader for on-disk h5ad)
from .activation import ACTIVATION_GENES  # noqa: E402  (one definition, shared with the R scorer)
from . import config as _config        # noqa: E402

SCORE = "ActivationScore_UCell"
DPI = 300

# Settings. Initialised from actcr.config.DEFAULTS and rebound by apply() when a
# --config file is given, so the plotting code below reads plain names.
# ACTIVATION_GENES is NOT configurable: it is imported from actcr.activation so
# the 12-gene signature has one definition (the R scorer reads the same list).
COLS = VALS = THRESH = STYLE = DATASETS = None
MIN_CELLS = MIN_CLASS_CELLS = N_BINS = LOW_RATIO_QUANTILE = None
CAT_COLOR = None


def apply(cfg):
    """Bind this module's settings from a config dict (see actcr/config.py)."""
    global COLS, VALS, THRESH, STYLE, DATASETS
    global MIN_CELLS, MIN_CLASS_CELLS, N_BINS, LOW_RATIO_QUANTILE, CAT_COLOR
    COLS, VALS = cfg["columns"], cfg["values"]
    THRESH, STYLE = cfg["thresholds"], cfg["style"]
    MIN_CELLS, MIN_CLASS_CELLS = THRESH["min_cells"], THRESH["min_class_cells"]
    N_BINS = THRESH["n_bins_activation"]
    LOW_RATIO_QUANTILE = THRESH["low_ratio_quantile"]
    CAT_COLOR = STYLE["category_colors"]
    DATASETS = {d["key"]: d["label"] for d in cfg["datasets"]}


apply(_config.load())

REACTIVE_COLOR = "#e76f51"
BYSTANDER_COLOR = "#0072B2"
MAIN_COLOR = "#2a9d8f"
MEAN_COLOR = "#e08214"

from .style import apply_style

apply_style()


# =============================================================================
# Run context: output folders, footnote, significance table
# =============================================================================
class Ctx:
    def __init__(self, key, label, out_root):
        self.key, self.label = key, label
        self.out = Path(out_root) / key
        self.data = self.out / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.note = ""
        self.sig = []

    def save(self, fig, name):
        fig.savefig(self.out / f"{name}.png", dpi=DPI, bbox_inches="tight")
        fig.savefig(self.out / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {name}")

    def csv(self, df, name):
        df.to_csv(self.data / f"{name}.csv", index=False)

    def test(self, plot, test, stat_name, stat, p, n, note=""):
        self.sig.append(dict(plot=plot, test=test, statistic_name=stat_name, statistic=stat,
                             pvalue=p, n=n, note=note))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# =============================================================================
# Data
# =============================================================================
def category(tissue, treatment):
    if tissue == VALS["tissue_normal"]:
        return "normal"
    if treatment == VALS["treatment_treated"]:
        return "treated tumour"
    if treatment == VALS["treatment_unknown"]:
        return "tumour (treatment unknown)"
    return "untreated tumour"


def load(key, a):
    df = pd.read_csv(Path(a.results_dir) / key / f"{key}_cd8_scored_activation.csv",
                     low_memory=False, keep_default_na=False, na_values=[""])
    df["Treatment"] = df["Treatment"].fillna("NA").astype(str)
    df["Tissue"] = df["Tissue"].astype(str)
    df = df.rename(columns={"patient": "Patient"})
    df["unit"] = df["Sample"].astype(str)
    # .eq() maps NaN to False, which would file every uncalled cell under
    # "bystander". Since cells with no TCR are now classified as one-cell
    # clonotypes there should be none left, so say so loudly rather than
    # absorbing them into a class they were never assigned to.
    missing = df["reactivity_call"].isna()
    if missing.any():
        raise ValueError(
            f"{int(missing.sum()):,} of {len(df):,} cells in '{key}' have no "
            f"reactivity_call. Counting them as bystanders would bias the "
            f"bystander activation upward. Re-run inference_classification.py "
            f"for this dataset: TCR-less cells are now called as one-cell "
            f"clonotypes.")
    df["is_reactive"] = df["reactivity_call"].eq("Reactive")
    df["category"] = [category(t, r) for t, r in zip(df["Tissue"], df["Treatment"])]
    return df


def _final_h5ad(final_dir, key):
    """The dataset's .h5ad: most are delivered whole, PDAC is CD8-only."""
    for stem in (f"{key}_allcells_final.h5ad", f"{key}_cd8_final.h5ad"):
        p = Path(final_dir) / key / stem
        if p.exists():
            return p
    return Path(final_dir) / key / f"{key}_allcells_final.h5ad"


def read_genes(key, a, cell_ids):
    """The activation genes for the scored cells, from the final .h5ad."""
    with h5py.File(_final_h5ad(a.final_dir, key), "r") as f:
        obs_names = pd.Index(read_elem(f["obs"]).index.astype(str))
        var = read_elem(f["var"]).index.astype(str)
        genes = [g for g in ACTIVATION_GENES if g in set(var)]
        pos = obs_names.get_indexer(cell_ids)
        if (pos < 0).any():
            raise SystemExit(f"{key}: {(pos < 0).sum()} scored cells not found in the .h5ad")
        order = np.argsort(pos)
        X = _read_rows(f["X"], pos[order], pd.Index(var).get_indexer(genes)).toarray()
    out = np.empty_like(X)
    out[order] = X
    return pd.DataFrame(out, columns=genes, index=cell_ids)


def unit_table(df):
    """One row per sample: counts, ratio, category, included / reason."""
    g = df.groupby("unit")
    t = pd.DataFrame({
        "label": g["Sample_original"].first().astype(str),
        "Patient": g["Patient"].first(), "Tissue": g["Tissue"].first(),
        "Treatment": g["Treatment"].first(), "category": g["category"].first(),
        "n_cells": g.size(), "n_reactive": g["is_reactive"].sum().astype(int)})
    t["n_bystander"] = t["n_cells"] - t["n_reactive"]
    t["ratio"] = t["n_reactive"] / t["n_cells"]
    t["median_score"] = g[SCORE].median()
    reason = np.where(t["n_cells"] < MIN_CELLS, f"<{MIN_CELLS} cells",
                      np.where(t["n_reactive"] < MIN_CLASS_CELLS, f"<{MIN_CLASS_CELLS} reactive",
                               np.where(t["n_bystander"] < MIN_CLASS_CELLS, f"<{MIN_CLASS_CELLS} bystander", "")))
    t["included"] = reason == ""
    t["excluded_reason"] = reason
    return t.reset_index().rename(columns={"index": "unit"}).sort_values("ratio").reset_index(drop=True)


def color_ticklabels(ticklabels, units, ut):
    cat = ut.set_index("unit")["category"]
    for tl, u in zip(ticklabels, units):
        tl.set_color(CAT_COLOR[cat[u]])


def category_handles(cats):
    return [Patch(color=CAT_COLOR[c], label=c) for c in CAT_COLOR if c in set(cats)]


def unit_meta(ut, units):
    m = ut.set_index("unit").loc[list(units), ["label", "Patient", "Tissue", "Treatment", "category", "ratio"]]
    return m.reset_index()


# =============================================================================
# 1. gene_dotplot
# =============================================================================
def plot_gene_dotplot(df, genes, c):
    binned = pd.qcut(df[SCORE], 3, duplicates="drop")
    names = ["Low", "Intermediate", "High"][-len(binned.cat.categories):]
    bins = binned.cat.rename_categories(names)
    rows = []
    for gene in genes.columns:
        for b in bins.cat.categories:
            v = genes.loc[(bins == b).values, gene]
            rows.append(dict(gene=gene, tertile=b, n_cells=len(v), pct_expressing=100 * (v > 0).mean(),
                             mean_expr=v.mean()))
    pdf = pd.DataFrame(rows)
    edges = binned.cat.categories
    pdf["tertile_score_range"] = pdf["tertile"].map(
        {n: f"{iv.left:.3f}-{iv.right:.3f}" for n, iv in zip(names, edges)})
    c.csv(pdf, "gene_dotplot")

    order_b = list(names)
    order_g = pdf.groupby("gene")["pct_expressing"].mean().sort_values(ascending=False).index.tolist()
    vmax = pdf["mean_expr"].max()
    fig, ax = plt.subplots(figsize=(5.5, 0.4 * len(order_g) + 2))
    im = None
    for gi, g in enumerate(order_g):
        for bi, b in enumerate(order_b):
            r = pdf[(pdf.gene == g) & (pdf.tertile == b)].iloc[0]
            im = ax.scatter(bi, gi, s=20 + 4 * r.pct_expressing, c=[r.mean_expr], cmap="viridis",
                            vmin=0, vmax=vmax, edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(order_b)), order_b)
    ax.set_yticks(range(len(order_g)), order_g)
    ax.set_xlim(-0.5, len(order_b) - 0.5)
    ax.set_ylim(-0.5, len(order_g) - 0.5)
    ax.set_xlabel("Activation tertile")
    fig.colorbar(im, ax=ax, label="mean log-normalised expression", fraction=0.06)
    for frac, txt in [(25, "25%"), (50, "50%"), (100, "100%")]:
        ax.scatter([], [], s=20 + 4 * frac, color="grey", edgecolor="black", linewidth=0.4, label=txt)
    ax.legend(title="% cells expressing", loc="upper left", bbox_to_anchor=(1.35, 1.0), fontsize=8)
    ax.set_title(f"{c.label}: activation genes by activation tertile\n"
                 f"(dot size = % expressing, colour = mean expression; n={len(df):,} cells)",
                 fontsize=12)
    plt.tight_layout()
    c.save(fig, "gene_dotplot")


# =============================================================================
# 2. violin_reactive_bystander
# =============================================================================
def plot_violin_reactive_bystander(df, c):
    r = df.loc[df.is_reactive, SCORE]
    b = df.loc[~df.is_reactive, SCORE]
    u, p = mannwhitneyu(r, b)
    c.test("violin_reactive_bystander", "Mann-Whitney U", "U", u, p, len(df))
    med_r, med_b = r.median(), b.median()
    c.csv(pd.DataFrame([
        dict(group="Bystander", n_cells=len(b), median=med_b, mean=b.mean(), q25=b.quantile(.25), q75=b.quantile(.75)),
        dict(group="Reactive", n_cells=len(r), median=med_r, mean=r.mean(), q25=r.quantile(.25), q75=r.quantile(.75)),
        dict(group="test", n_cells=len(df), median=np.nan, mean=np.nan, q25=np.nan, q75=np.nan,
             mannwhitney_U=u, pvalue=p, fold_median=med_r / med_b if med_b > 0 else np.nan)]),
        "violin_reactive_bystander")

    fig, ax = plt.subplots(figsize=(5.5, 6))
    parts = ax.violinplot([b.values, r.values], positions=[0, 1], showmedians=True, widths=0.8)
    for pc, col in zip(parts["bodies"], [BYSTANDER_COLOR, REACTIVE_COLOR]):
        pc.set_facecolor(col)
        pc.set_alpha(0.65)
    ax.set_xticks([0, 1], [f"Bystander\n(n={len(b):,})", f"Reactive\n(n={len(r):,})"])
    ax.set_ylabel("Activation score")
    for x, med, dx, ha in [(0, med_b, -0.45, "right"), (1, med_r, 0.45, "left")]:
        ax.annotate(f"median {med:.4f}", xy=(x, med), xytext=(x + dx, med), ha=ha, va="center",
                    fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="grey", linewidth=0.6))
    ax.set_xlim(-1.15, 2.15)
    top, bot = df[SCORE].max(), df[SCORE].min()
    yb = top + 0.03 * (top - bot)
    ax.plot([0, 0, 1, 1], [yb, yb * 1.01, yb * 1.01, yb], color="black", linewidth=1)
    ax.text(0.5, yb * 1.015, stars(p) or "ns", ha="center", va="bottom", fontsize=13)
    fold = f"  |  medians {med_r / med_b:.2f}x" if med_b > 0 else ""
    ax.set_title(f"{c.label}: activation score by classifier call\nMann-Whitney p={p:.2e}{fold}",
                 fontsize=11)
    plt.tight_layout()
    c.save(fig, "violin_reactive_bystander")


# =============================================================================
# 2b. violin_reactive_bystander_by_tissue
# =============================================================================
# One panel per tissue category, Bystander vs Reactive violins inside each.
# Samples whose treatment status is unknown are excluded (CAT_ORDER omits
# "tumour (treatment unknown)").
#
# Two tests are annotated per panel:
#   * paired Wilcoxon signed-rank on PER-PATIENT medians -- the unit of
#     inference is the patient, so n = patients, not cells. This is the test
#     the figure's claim actually needs: is activation higher in reactive cells
#     within the same patient, consistently across patients?
#   * the pooled cell-level Mann-Whitney, kept for continuity with
#     violin_reactive_bystander. At 10^4-10^5 cells it returns p ~ 0 for any
#     effect size, because cells within a patient (and within a clonotype) are
#     not independent observations -- treat it as descriptive only.
CAT_ORDER = ["normal", "untreated tumour", "treated tumour"]


def _fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "<1e-300" if p <= 0 else f"{p:.1e}"


def paired_wilcoxon_by_patient(sub, min_cells=MIN_CLASS_CELLS):
    """Per-patient median activation, reactive vs bystander, paired signed-rank.

    A patient needs >= min_cells in BOTH classes to contribute a pair. Returns
    NaNs (and n_pairs) when fewer than 6 pairs survive, which is too few for the
    signed-rank test to mean anything.
    """
    g = (sub.groupby(["Patient", "is_reactive"])[SCORE]
         .agg(["median", "size"]).unstack("is_reactive"))
    if g.shape[1] < 4:                       # a class is absent entirely
        return dict(n_pairs=0, n_higher=np.nan, median_diff=np.nan, W=np.nan,
                    z=np.nan, p=np.nan)
    g.columns = [f"{a}_{'R' if b else 'B'}" for a, b in g.columns]
    g = g.dropna()
    g = g[(g["size_R"] >= min_cells) & (g["size_B"] >= min_cells)]
    diff = (g["median_R"] - g["median_B"]).to_numpy()
    n = len(diff)
    if n < 6:
        return dict(n_pairs=n, n_higher=int((diff > 0).sum()) if n else np.nan,
                    median_diff=float(np.median(diff)) if n else np.nan,
                    W=np.nan, z=np.nan, p=np.nan)
    w = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    # scipy switches to the normal approximation above ~25 pairs and the tail
    # probability can underflow to exactly 0; recompute z so the magnitude is
    # still reportable.
    nz = diff[diff != 0]
    m = len(nz)
    mu, sd = m * (m + 1) / 4, np.sqrt(m * (m + 1) * (2 * m + 1) / 24)
    return dict(n_pairs=n, n_higher=int((diff > 0).sum()),
                median_diff=float(np.median(diff)), W=float(w.statistic),
                z=float((w.statistic - mu) / sd), p=float(w.pvalue))


def plot_violin_reactive_bystander_by_tissue(df, c):
    cats = [k for k in CAT_ORDER if (df["category"] == k).any()]
    dropped = int((~df["category"].isin(CAT_ORDER)).sum())
    if not cats:
        print("  skipped violin_reactive_bystander_by_tissue (no known tissue category)")
        return

    fig, axes = plt.subplots(1, len(cats), figsize=(4.4 * len(cats) + 0.8, 6.4),
                             sharey=True, squeeze=False)
    rows = []
    for ax, cat in zip(axes[0], cats):
        sub = df[df["category"] == cat]
        b = sub.loc[~sub.is_reactive, SCORE].to_numpy()
        r = sub.loc[sub.is_reactive, SCORE].to_numpy()

        present = [(0, b, BYSTANDER_COLOR), (1, r, REACTIVE_COLOR)]
        vals = [v for _, v, _ in present if len(v) > 1 and np.std(v) > 0]
        posn = [p for p, v, _ in present if len(v) > 1 and np.std(v) > 0]
        cols = [cl for _, v, cl in present if len(v) > 1 and np.std(v) > 0]
        if vals:
            parts = ax.violinplot(vals, positions=posn, showmedians=True, widths=0.8)
            for pc, col in zip(parts["bodies"], cols):
                pc.set_facecolor(col)
                pc.set_alpha(0.65)

        mw_p = np.nan
        if len(b) and len(r):
            _, mw_p = mannwhitneyu(r, b, alternative="two-sided")
        pw = paired_wilcoxon_by_patient(sub)

        med_b = float(np.median(b)) if len(b) else np.nan
        med_r = float(np.median(r)) if len(r) else np.nan
        ax.set_xticks([0, 1])
        ax.set_xticklabels([
            f"Bystander\n(n={len(b):,})\nmedian {med_b:.4f}" if len(b) else "Bystander\n(n=0)",
            f"Reactive\n(n={len(r):,})\nmedian {med_r:.4f}" if len(r) else "Reactive\n(n=0)"])
        ax.set_xlim(-0.75, 1.75)
        ax.set_title(f"{cat}\n{sub['Patient'].nunique()} patients, "
                     f"{sub['unit'].nunique()} samples",
                     color=CAT_COLOR[cat])
        # Only the paired Wilcoxon p is drawn. The per-patient fraction and the
        # pooled Mann-Whitney are still computed and written to the CSV and the
        # significance table, but not annotated on the figure.
        dlt = (f"Δ median {med_r - med_b:+.4f}"
               if np.isfinite(med_b) and np.isfinite(med_r) else "")
        sub_t = (f"{dlt}   paired Wilcoxon p={_fmt_p(pw['p'])}" if pw["n_pairs"] >= 6
                 else f"{dlt}   paired Wilcoxon: {pw['n_pairs']} pairs, too few")
        ax.set_xlabel(sub_t, fontsize=9)
        if np.isfinite(med_b) and np.isfinite(med_r):
            top = max(np.max(b) if len(b) else 0, np.max(r) if len(r) else 0)
            yb = top * 1.02
            ax.plot([0, 0, 1, 1], [yb, yb * 1.015, yb * 1.015, yb], color="black", lw=1)
            lab = stars(pw["p"]) if np.isfinite(pw["p"]) else ""
            ax.text(0.5, yb * 1.02, lab or "ns", ha="center", va="bottom", fontsize=12)

        rows.append(dict(category=cat, n_patients=sub["Patient"].nunique(),
                         n_samples=sub["unit"].nunique(),
                         n_bystander=len(b), n_reactive=len(r),
                         median_bystander=med_b, median_reactive=med_r,
                         median_difference=med_r - med_b,
                         mannwhitney_pooled_p=mw_p, **{f"paired_{k}": v for k, v in pw.items()}))
        c.test("violin_reactive_bystander_by_tissue",
               "paired Wilcoxon signed-rank (per-patient medians)", "W",
               pw["W"], pw["p"], pw["n_pairs"], note=cat)
        c.test("violin_reactive_bystander_by_tissue",
               "Mann-Whitney U (pooled cells, not independent)", "p-only",
               np.nan, mw_p, len(sub), note=cat)

    axes[0][0].set_ylabel("Activation score")
    note = "test: paired Wilcoxon signed-rank on per-patient medians (unit = patient)"
    if dropped:
        note += f"; {dropped:,} cells of unknown treatment status excluded"
    plt.tight_layout(rect=(0, 0.03, 1, 0.97))
    c.save(fig, "violin_reactive_bystander_by_tissue")
    c.csv(pd.DataFrame(rows), "violin_reactive_bystander_by_tissue")


# =============================================================================
# 3. activation_distribution
# =============================================================================
def plot_activation_distribution(df, ut, c):
    inc = ut[ut.included]
    counts, edges = np.histogram(df[SCORE], bins=50)
    x = np.linspace(df[SCORE].min(), df[SCORE].max(), 300)
    kde_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=MAIN_COLOR, alpha=0.85)
    axes[0].set_xlabel("Activation score")
    axes[0].set_ylabel("n cells")
    axes[0].set_title(f"overall distribution (n={len(df):,} cells)")
    for _, row in inc.iterrows():
        v = df.loc[df.unit == row.unit, SCORE].values
        if np.std(v) == 0:
            continue
        d = gaussian_kde(v)(x)
        axes[1].plot(x, d, color=CAT_COLOR[row.category], linewidth=0.9, alpha=0.7)
        kde_rows.append(pd.DataFrame(dict(unit=row.unit, label=row.label, category=row.category,
                                          score=x, density=d)))
    axes[1].set_xlabel("Activation score")
    axes[1].set_ylabel("density")
    axes[1].set_title(f"per-sample KDE (n={len(inc)} samples)")
    axes[1].legend(handles=category_handles(inc.category), fontsize=8, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    c.save(fig, "activation_distribution")
    c.csv(pd.DataFrame(dict(bin_left=edges[:-1], bin_right=edges[1:], n_cells=counts)),
          "activation_distribution_histogram")
    if kde_rows:
        c.csv(pd.concat(kde_rows), "activation_distribution_kde")


# =============================================================================
# 4-5. ratio quartiles (reactive cells pooled per quartile of samples)
# =============================================================================
def ratio_quartiles(df, ut):
    inc = ut[ut.included].copy()
    if len(inc) < 4:
        return None
    inc["quartile"] = pd.qcut(inc["ratio"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    q_of = inc.set_index("unit")["quartile"]
    cells = df[df.is_reactive & df.unit.isin(q_of.index)].copy()
    cells["quartile"] = cells["unit"].map(q_of)
    return inc, cells


def quartile_summary(inc, cells):
    rows = []
    for q, sub in cells.groupby("quartile", observed=True):
        units = inc[inc.quartile == q]
        r = dict(quartile=q, n_samples=len(units), n_reactive_cells=len(sub),
                 ratio_min=units.ratio.min(), ratio_max=units.ratio.max(),
                 median_score=sub[SCORE].median(), mean_score=sub[SCORE].mean())
        for cat in CAT_COLOR:
            r[f"n_samples_{cat}"] = int((units.category == cat).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def plot_binned_quartile_violin(df, ut, c):
    res = ratio_quartiles(df, ut)
    if res is None:
        print("  [skip] binned_quartile_violin: <4 samples")
        return
    inc, cells = res
    qs = [q for q in ["Q1", "Q2", "Q3", "Q4"] if q in set(cells.quartile)]
    summ = quartile_summary(inc, cells)
    c.csv(summ, "binned_quartile_violin")
    c.csv(inc[["unit", "label", "category", "ratio", "quartile"]], "binned_quartile_violin_samples")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    parts = ax.violinplot([cells.loc[cells.quartile == q, SCORE].values for q in qs],
                          positions=range(len(qs)), showmedians=True)
    for body in parts["bodies"]:
        body.set_facecolor(REACTIVE_COLOR)
        body.set_alpha(0.7)
    s = summ.set_index("quartile")
    ax.set_xticks(range(len(qs)), [f"{q}\n(n={s.loc[q, 'n_reactive_cells']:,} cells,\n"
                                    f"{s.loc[q, 'n_samples']} samples)" for q in qs])
    ax.set_xlabel("reactive-fraction quartile (samples binned by ratio)")
    ax.set_ylabel("Activation score, reactive cells only")
    ax.set_title(f"{c.label}: activation score by reactive-fraction quartile")
    plt.tight_layout()
    c.save(fig, "binned_quartile_violin")


def ridgeline(groups, labels, title, c, name, colors=None, label_colors=None):
    keys = list(groups)
    if len(keys) < 2:
        print(f"  [skip] {name}: <2 rows")
        return
    allv = np.concatenate([groups[k] for k in keys])
    x = np.linspace(allv.min(), allv.max(), 300)
    dens = [gaussian_kde(groups[k])(x) if np.std(groups[k]) > 0 else np.zeros_like(x) for k in keys]
    step = np.median([d.max() for d in dens if d.max() > 0]) * 0.55
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(keys) + 2))
    rows = []
    for i, (k, d) in enumerate(zip(keys, dens)):
        col = colors[i] if colors else cmap(i / max(len(keys) - 1, 1))
        ax.fill_between(x, i * step, i * step + d, color=col, alpha=0.75, zorder=len(keys) - i)
        ax.plot(x, i * step + d, color="black", linewidth=0.5, zorder=len(keys) - i)
        rows.append(pd.DataFrame(dict(row=k, label=labels[i], score=x, density=d)))
    ax.set_yticks([i * step for i in range(len(keys))], labels, fontsize=7)
    if label_colors:
        for tl, col in zip(ax.get_yticklabels(), label_colors):
            tl.set_color(col)
    ax.set_xlabel("Activation score")
    ax.set_title(title)
    plt.tight_layout()
    return fig, pd.concat(rows)


def plot_ridgeline_by_quartile(df, ut, c):
    res = ratio_quartiles(df, ut)
    if res is None:
        print("  [skip] ridgeline_by_ratio_quartile: <4 samples")
        return
    inc, cells = res
    qs = [q for q in ["Q1", "Q2", "Q3", "Q4"] if q in set(cells.quartile)]
    groups = {q: cells.loc[cells.quartile == q, SCORE].values for q in qs}
    out = ridgeline(groups, [f"{q} (n={len(groups[q]):,})" for q in qs],
                    f"{c.label}: activation score by reactive-fraction quartile\n(reactive cells only)",
                    c, "ridgeline_by_ratio_quartile")
    if out:
        fig, kde = out
        c.save(fig, "ridgeline_by_ratio_quartile")
        c.csv(kde.rename(columns={"row": "quartile"}), "ridgeline_by_ratio_quartile")


# =============================================================================
# 6-8. dose-response: fraction reactive per activation-score quartile, per sample
# =============================================================================
def dose_response_bins(df, ut):
    out = []
    for _, row in ut[ut.included].iterrows():
        sub = df[df.unit == row.unit]
        try:
            b = pd.qcut(sub[SCORE], N_BINS, duplicates="drop")
        except ValueError:
            continue
        g = sub.groupby(b, observed=True).agg(frac_reactive=("is_reactive", "mean"), n=("is_reactive", "size"),
                                              score_median=(SCORE, "median"), score_mean=(SCORE, "mean"))
        rs = sub[sub.is_reactive].groupby(b[sub.is_reactive], observed=False)[SCORE]
        g["n_reactive"] = rs.size().reindex(g.index).fillna(0).astype(int).values
        g["reactive_score_median"] = rs.median().reindex(g.index).values
        g["reactive_score_mean"] = rs.mean().reindex(g.index).values
        g["bin_mid"] = [iv.mid for iv in g.index]
        g["bin_low"] = [iv.left for iv in g.index]
        g["bin_high"] = [iv.right for iv in g.index]
        g = g.sort_values("bin_mid").reset_index(drop=True)
        g["bin_rank"] = range(1, len(g) + 1)
        for col in ["unit", "label", "category", "ratio"]:
            g[col] = row[col]
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else None


def plot_dose_response_grid(bins, ut, c):
    units = [u for u in ut.unit if u in set(bins.unit)]          # ordered by ratio
    n = len(units)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.5 * nrows), squeeze=False)
    for i, u in enumerate(units):
        ax = axes[i // ncols][i % ncols]
        g = bins[bins.unit == u]
        ax.plot(g.score_median, g.frac_reactive, "o-", color=MAIN_COLOR, linewidth=1.5, markersize=4,
                label="bin median")
        ax.plot(g.score_mean, g.frac_reactive, "s--", color=MEAN_COLOR, linewidth=1.3, markersize=3.5,
                label="bin mean")
        ax.set_title(f"{g.label.iloc[0]} (n={g.n.sum()}, ratio={g.ratio.iloc[0]:.2f})", fontsize=7,
                     color=CAT_COLOR[g.category.iloc[0]])
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(fontsize=6, loc="upper left")
    for i in range(n, nrows * ncols):
        axes[i // ncols][i % ncols].axis("off")
    fig.legend(handles=category_handles(ut[ut.unit.isin(units)].category), loc="upper right",
               fontsize=8, frameon=False, title="sample (title colour)", title_fontsize=8)
    fig.supxlabel("activation score: bin median (solid) and bin mean (dashed)", fontsize=9)
    fig.supylabel("fraction reactive in bin", fontsize=9)
    fig.suptitle(f"n={n} samples")
    plt.tight_layout(rect=[0.02, 0.02, 0.92, 0.96])
    c.save(fig, "dose_response_grid_median_mean")
    c.csv(bins[["unit", "label", "category", "ratio", "bin_rank", "bin_low", "bin_high", "bin_mid",
                "score_median", "score_mean", "n", "frac_reactive"]], "dose_response_grid_median_mean")


def plot_dose_response_overlay(bins, ut, c, numeric):
    name = "dose_response_overlay_numeric" if numeric else "dose_response_overlay_ordinal"
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for u, g in bins.groupby("unit"):
        ax.plot(g.bin_mid if numeric else g.bin_rank, g.frac_reactive, "-",
                color=CAT_COLOR[g.category.iloc[0]], alpha=0.3, linewidth=1, zorder=2)
    agg = bins.groupby("bin_rank").agg(median_frac=("frac_reactive", "median"),
                                       mean_frac=("frac_reactive", "mean"),
                                       median_x=("bin_mid", "median"), mean_x=("bin_mid", "mean"),
                                       n_samples=("unit", "nunique")).reset_index()
    xm = agg.median_x if numeric else agg.bin_rank
    xa = agg.mean_x if numeric else agg.bin_rank
    ax.plot(xm, agg.median_frac, "o-", color=REACTIVE_COLOR, linewidth=2.5, markersize=8, zorder=3,
            label="median across samples")
    ax.plot(xa, agg.mean_frac, "s--", color=MEAN_COLOR, linewidth=2.2, markersize=7, zorder=3,
            label="mean across samples")
    for xi, yi, k in zip(xm, agg.median_frac, agg.n_samples):
        ax.annotate(f"n={k}", (xi, yi), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=7, color="grey")
    hs, _ = ax.get_legend_handles_labels()
    hs += [Line2D([], [], color=CAT_COLOR[k], alpha=0.6, label=f"sample: {k}")
           for k in CAT_COLOR if k in set(bins.category)]
    ax.legend(handles=hs, fontsize=8, loc="upper left", frameon=False)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("fraction reactive in bin")
    if numeric:
        ax.set_xlabel("activation score (per-sample quartile midpoint; summary x = median / mean across samples)")
        ax.set_title(f"{c.label}: dose-response across samples (real activation score)",
                     fontsize=11)
    else:
        ax.set_xticks(agg.bin_rank, [f"Q{i}" for i in agg.bin_rank])
        ax.set_xlabel("activation-score quartile within sample (Q1 = lowest)")
        ax.set_title(f"{c.label}: dose-response across samples (quartile rank)")
    plt.tight_layout()
    c.save(fig, name)
    c.csv(agg, name + "_summary")
    c.csv(bins[["unit", "label", "category", "ratio", "bin_rank", "bin_mid", "frac_reactive", "n"]], name)


def plot_dose_response_reactive_x(bins, c):
    """Same bins and y as dose_response_overlay_numeric (all CD8 cells of the
    sample ordered by activation, 4 quartiles, y = fraction reactive), but x =
    median activation of the REACTIVE cells in each quartile. A quartile with
    < MIN_CLASS_CELLS reactive cells has no stable median and is not drawn."""
    name = "dose_response_overlay_numeric_reactive_x"
    ok = bins[bins.n_reactive >= MIN_CLASS_CELLS]
    n_drop = len(bins) - len(ok)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for u, g in ok.groupby("unit"):
        ax.plot(g.reactive_score_median, g.frac_reactive, "-", color=CAT_COLOR[g.category.iloc[0]],
                alpha=0.3, linewidth=1, zorder=2)
    agg = ok.groupby("bin_rank").agg(median_frac=("frac_reactive", "median"), mean_frac=("frac_reactive", "mean"),
                                     median_x=("reactive_score_median", "median"),
                                     mean_x=("reactive_score_median", "mean"),
                                     n_samples=("unit", "nunique")).reset_index()
    ax.plot(agg.median_x, agg.median_frac, "o-", color=REACTIVE_COLOR, linewidth=2.5, markersize=8, zorder=3,
            label="median across samples")
    ax.plot(agg.mean_x, agg.mean_frac, "s--", color=MEAN_COLOR, linewidth=2.2, markersize=7, zorder=3,
            label="mean across samples")
    for xi, yi, k in zip(agg.median_x, agg.median_frac, agg.n_samples):
        ax.annotate(f"n={k}", (xi, yi), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=7, color="grey")
    hs, _ = ax.get_legend_handles_labels()
    hs += [Line2D([], [], color=CAT_COLOR[k], alpha=0.6, label=f"sample: {k}")
           for k in CAT_COLOR if k in set(ok.category)]
    ax.legend(handles=hs, fontsize=8, loc="upper left", frameon=False)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("fraction reactive in bin (all CD8 cells)")
    ax.set_xlabel("activation score of the REACTIVE cells in each bin (median per bin;\n"
                  "bins = activation quartiles of all CD8 cells of the sample)")
    ax.set_title(f"{c.label}: dose-response across samples, x = reactive-cell activation\n"
                 f"(bins with < {MIN_CLASS_CELLS} reactive cells not drawn: {n_drop} of {len(bins)})",
                 fontsize=11)
    plt.tight_layout()
    c.save(fig, name)
    c.csv(agg, name + "_summary")
    c.csv(bins[["unit", "label", "category", "ratio", "bin_rank", "bin_low", "bin_high", "n", "n_reactive",
                "frac_reactive", "reactive_score_median", "reactive_score_mean"]]
          .assign(drawn=bins.n_reactive >= MIN_CLASS_CELLS), name)


# =============================================================================
# 9. per_donor_kde_reactive_bystander
# =============================================================================
def plot_per_unit_kde(df, ut, c):
    inc = ut[ut.included]
    n = len(inc)
    ncols = min(6, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.1 * nrows), squeeze=False)
    rows = []
    for i, (_, row) in enumerate(inc.iterrows()):
        ax = axes[i // ncols][i % ncols]
        sub = df[df.unit == row.unit]
        for grp, ls, col in [(True, "-", REACTIVE_COLOR), (False, "--", BYSTANDER_COLOR)]:
            v = sub.loc[sub.is_reactive == grp, SCORE].values
            if len(v) < MIN_CLASS_CELLS or np.std(v) == 0:
                continue
            x = np.linspace(v.min(), v.max(), 200)
            d = gaussian_kde(v)(x)
            ax.plot(x, d, ls, color=col, linewidth=1.2)
            rows.append(pd.DataFrame(dict(unit=row.unit, label=row.label, category=row.category,
                                          group="Reactive" if grp else "Bystander", score=x, density=d)))
        ax.set_title(f"{row.label} ({row.ratio:.2f})", fontsize=7, color=CAT_COLOR[row.category])
        ax.tick_params(labelsize=6)
    for i in range(n, nrows * ncols):
        axes[i // ncols][i % ncols].axis("off")
    hs = [Line2D([], [], color=REACTIVE_COLOR, label="reactive"),
          Line2D([], [], color=BYSTANDER_COLOR, ls="--", label="bystander")] + category_handles(inc.category)
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), fontsize=8, bbox_to_anchor=(0.5, 1.02),
               frameon=False)
    plt.tight_layout()
    c.save(fig, "per_donor_kde_reactive_bystander")
    if rows:
        c.csv(pd.concat(rows), "per_donor_kde_reactive_bystander")


# =============================================================================
# 10-11. per-sample ridgelines
# =============================================================================
def plot_per_unit_ridgeline(df, ut, c, reactive_only):
    name = "per_patient_ridgeline_reactive" if reactive_only else "per_patient_ridgeline_all_cells"
    inc = ut[ut.included]
    groups, labels, cols = {}, [], []
    for _, row in inc.iterrows():
        sub = df[df.unit == row.unit]
        if reactive_only:
            sub = sub[sub.is_reactive]
        v = sub[SCORE].values
        if len(v) >= 2 and np.std(v) > 0:
            groups[row.unit] = v
            labels.append(f"{row.label} (ratio={row.ratio:.2f})")
            cols.append(CAT_COLOR[row.category])
    scope = "reactive cells only" if reactive_only else "all cells"
    out = ridgeline(groups, labels, f"{c.label}: per-sample activation score, {scope}\n"
                    f"(stacked by increasing reactive fraction)", c, name, colors=cols, label_colors=cols)
    if out:
        fig, kde = out
        fig.axes[0].legend(handles=category_handles(inc.category), fontsize=7, frameon=False,
                           loc="upper left", bbox_to_anchor=(1.01, 1.0))
        c.save(fig, name)
        kde = kde.rename(columns={"row": "unit"}).merge(unit_meta(ut, groups)[["unit", "category", "ratio"]],
                                                         on="unit")
        c.csv(kde, name)


# =============================================================================
# 12-15. shift from the low-ratio baseline
# =============================================================================
def shift_metrics(df, ut, reactive_only):
    inc = ut[ut.included]
    scores = {}
    for u in inc.unit:
        sub = df[df.unit == u]
        if reactive_only:
            sub = sub[sub.is_reactive]
        v = sub[SCORE].values
        if len(v) >= 2 and np.std(v) > 0:
            scores[u] = v
    inc = inc[inc.unit.isin(scores)]
    if len(inc) < 5:
        return None
    n_ref = max(1, int(np.ceil(len(inc) * LOW_RATIO_QUANTILE)))
    ref = inc.unit.iloc[:n_ref].tolist()                         # inc is sorted by ratio
    pool = np.concatenate([scores[u] for u in ref])
    ref_med = np.median(pool)
    rows = []
    for _, row in inc.iterrows():
        s = scores[row.unit]
        w = wasserstein_distance(s, pool)
        md = np.median(s) - ref_med
        rows.append(dict(unit=row.unit, label=row.label, Patient=row.Patient, Tissue=row.Tissue,
                         Treatment=row.Treatment, category=row.category, ratio=row.ratio,
                         n_cells_used=len(s), shift_distance=w, signed_median_diff=md,
                         signed_wasserstein=w * np.sign(md) if md != 0 else 0.0,
                         is_reference_sample=row.unit in ref))
    return pd.DataFrame(rows)


def plot_shift_heatmap(res, ut, c):
    rho, p = spearmanr(res.ratio, res.shift_distance)
    c.test("ratio_vs_shiftdistance_heatmap", "Spearman", "rho", rho, p, len(res))
    fig, axes = plt.subplots(1, 2, figsize=(5, 0.25 * len(res) + 2))
    for ax, col, cmap, title in zip(axes, ["ratio", "shift_distance"], ["viridis", "magma"],
                                    ["reactive fraction", "Wasserstein distance"]):
        im = ax.imshow(res[[col]].values, cmap=cmap, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks(range(len(res)))
        if ax is axes[0]:
            ax.set_yticklabels(res.label, fontsize=6)
            color_ticklabels(ax.get_yticklabels(), res.unit, ut)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.1)
    fig.legend(handles=category_handles(res.category), loc="lower center", ncol=2, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Spearman rho={rho:.3f}, p={p:.2g}, n={len(res)}")
    plt.tight_layout()
    c.save(fig, "ratio_vs_shiftdistance_heatmap")
    c.csv(res[["unit", "label", "Patient", "Tissue", "Treatment", "category", "ratio", "n_cells_used",
               "shift_distance", "is_reference_sample"]], "ratio_vs_shiftdistance_heatmap")


def plot_signed_trend(res, ut, c, col, scope, suffix):
    name = f"{col}_vs_ratio_trend{suffix}"
    rho, p = spearmanr(res.ratio, res[col])
    c.test(name, "Spearman", "rho", rho, p, len(res), scope)
    n = len(res)
    fig, ax1 = plt.subplots(figsize=(max(9, 0.32 * n), 5.5))
    ax1.bar(range(n), res[col], color=[REACTIVE_COLOR if v >= 0 else BYSTANDER_COLOR for v in res[col]],
            alpha=0.85, width=0.6)
    ax1.axhline(0, color="grey", linewidth=0.8)
    ax1.set_ylabel(col)
    ax1.set_xticks(range(n), res.label, rotation=90, fontsize=6)
    color_ticklabels(ax1.get_xticklabels(), res.unit, ut)
    ax1.set_xlabel("sample (sorted by reactive fraction; label colour = sample category)")
    ax2 = ax1.twinx()
    ax2.plot(range(n), res.ratio, color="black", marker="o", markersize=3, linewidth=1.5, zorder=5)
    ax2.set_ylabel("reactive fraction (reactive / all CD8 cells)")
    ax1.legend(handles=category_handles(res.category), fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(f"Spearman rho={rho:+.3f}, p={p:.2g}, n={n}")
    plt.tight_layout()
    c.save(fig, name)
    out = res[["unit", "label", "Patient", "Tissue", "Treatment", "category", "ratio", "n_cells_used",
               col, "is_reference_sample"]].copy()
    out["spearman_rho"], out["spearman_p"] = rho, p
    c.csv(out, name)


# =============================================================================
# 16. violin_by_ratio_order
# =============================================================================
def plot_violin_by_ratio_order(df, ut, c):
    inc = ut[ut.included]
    if len(inc) < 2:
        print("  [skip] violin_by_ratio_order: <2 samples")
        return
    data_r, data_b, rows = [], [], []
    for _, row in inc.iterrows():
        sub = df[df.unit == row.unit]
        r, b = sub.loc[sub.is_reactive, SCORE].values, sub.loc[~sub.is_reactive, SCORE].values
        u, p = mannwhitneyu(r, b)
        c.test("violin_by_ratio_order", "Mann-Whitney U", "U", u, p, len(sub), f"sample={row.label}")
        data_r.append(r)
        data_b.append(b)
        rows.append(dict(unit=row.unit, label=row.label, Patient=row.Patient, Tissue=row.Tissue,
                         Treatment=row.Treatment, category=row.category, ratio=row.ratio,
                         n_reactive=len(r), n_bystander=len(b), median_reactive=np.median(r),
                         median_bystander=np.median(b), median_diff=np.median(r) - np.median(b),
                         mannwhitney_U=u, pvalue=p, stars=stars(p)))
    t = pd.DataFrame(rows)
    c.csv(t, "violin_by_ratio_order")
    n = len(t)
    pos = np.arange(n)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(max(10, 0.42 * n), 8), height_ratios=[3, 1], sharex=True)
    vr = ax.violinplot(data_r, positions=pos - 0.18, widths=0.32, showmedians=True)
    vb = ax.violinplot(data_b, positions=pos + 0.18, widths=0.32, showmedians=True)
    for parts, col in [(vr, REACTIVE_COLOR), (vb, BYSTANDER_COLOR)]:
        for body in parts["bodies"]:
            body.set_facecolor(col)
            body.set_alpha(0.7)
        for k in ["cmedians", "cbars", "cmins", "cmaxes"]:
            parts[k].set_color(col)
    ax.plot(pos - 0.18, t.median_reactive, color=REACTIVE_COLOR, marker="o", markersize=3.5, linewidth=1.4)
    ax.plot(pos + 0.18, t.median_bystander, color=BYSTANDER_COLOR, marker="o", markersize=3.5, linewidth=1.4)
    for i, r in t.iterrows():
        if r.stars:
            ax.text(i, max(r.median_reactive, r.median_bystander), r.stars, ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Activation score")
    ax.legend(handles=[Patch(color=REACTIVE_COLOR, label="reactive"), Patch(color=BYSTANDER_COLOR, label="bystander")]
              + category_handles(t.category), loc="upper left", fontsize=7, ncol=2, frameon=False)
    ax.set_title(f"{c.label}: activation score per sample, ordered by reactive fraction\n"
                 f"(*** p<0.001, ** p<0.01, * p<0.05, Mann-Whitney per sample; label colour = sample category)",
                 fontsize=11.5)
    ax2.bar(pos, t.median_diff, color=[REACTIVE_COLOR if d >= 0 else BYSTANDER_COLOR for d in t.median_diff],
            alpha=0.8, width=0.6)
    ax2.axhline(0, color="grey", linewidth=0.8)
    ax2.set_ylabel("median\ndiff (r-b)", fontsize=8)
    ax2.set_xticks(pos, [f"{l}\n({r:.2f})" for l, r in zip(t.label, t.ratio)], fontsize=6,
                   rotation=90 if n > 15 else 45, ha="right" if n <= 15 else "center")
    color_ticklabels(ax2.get_xticklabels(), t.unit, ut)
    ax2.set_xlabel("sample (ordered by increasing reactive fraction, in parentheses)")
    plt.tight_layout()
    c.save(fig, "violin_by_ratio_order")


# =============================================================================
# Orchestration
# =============================================================================
def run_dataset(key, a):
    # .get, so a dataset outside the published registry -- examples/, or a new
    # cohort -- can be plotted under its own key instead of raising KeyError.
    c = Ctx(key, DATASETS.get(key, key.replace("_", " ")), a.output_dir)
    print(f"\n==================== {c.label}")
    df = load(key, a)
    ut = unit_table(df)
    c.csv(ut, "units_included")
    inc_units = set(ut.unit[ut.included])
    print(f"  {len(df):,} CD8 cells, {len(ut)} samples, {len(inc_units)} included "
          f"(>= {MIN_CELLS} cells and >= {MIN_CLASS_CELLS} reactive and bystander)")
    zero = (df[SCORE] == 0).mean()
    if zero > 0.3:
        c.note = (f"Note: {100 * zero:.0f}% of CD8 cells score 0 (no activation gene among the top-ranked "
                  f"genes; low detection in this dataset).")

    genes = read_genes(key, a, df["cell_id"].astype(str).tolist())
    plot_gene_dotplot(df, genes, c)
    plot_violin_reactive_bystander(df, c)
    plot_violin_reactive_bystander_by_tissue(df, c)
    dfi = df[df.unit.isin(inc_units)]
    plot_activation_distribution(df, ut, c)
    plot_binned_quartile_violin(dfi, ut, c)
    plot_ridgeline_by_quartile(dfi, ut, c)
    bins = dose_response_bins(dfi, ut)
    if bins is not None:
        plot_dose_response_grid(bins, ut, c)
        plot_dose_response_overlay(bins, ut, c, numeric=False)
        plot_dose_response_overlay(bins, ut, c, numeric=True)
        plot_dose_response_reactive_x(bins, c)
    plot_per_unit_kde(dfi, ut, c)
    plot_per_unit_ridgeline(dfi, ut, c, reactive_only=False)
    plot_per_unit_ridgeline(dfi, ut, c, reactive_only=True)
    res_all = shift_metrics(dfi, ut, reactive_only=False)
    if res_all is not None:
        plot_shift_heatmap(res_all, ut, c)
        plot_signed_trend(res_all, ut, c, "signed_median_diff", "all cells", "")
        plot_signed_trend(res_all, ut, c, "signed_wasserstein", "all cells", "")
    res_r = shift_metrics(dfi, ut, reactive_only=True)
    if res_r is not None:
        plot_signed_trend(res_r, ut, c, "signed_median_diff", "reactive cells only", "_reactive")
        plot_signed_trend(res_r, ut, c, "signed_wasserstein", "reactive cells only", "_reactive")
    plot_violin_by_ratio_order(dfi, ut, c)
    pd.DataFrame(c.sig).to_csv(c.out / "significance_summary.csv", index=False)
    print(f"  -> {c.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # No `choices`: it would reject any dataset not in the published registry,
    # including the synthetic one in examples/. Default is unchanged.
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="dataset keys. Default: every config dataset flagged "
                         "for activation. A key outside the config is allowed.")
    ap.add_argument("--results-dir", default=str(HERE / "inference_results_11gene"))
    ap.add_argument("--final-dir", default=str(HERE / "final_dataset"))
    ap.add_argument("--output-dir", default=str(HERE / "figures_11gene" / "activation"))
    _config.add_arg(ap)
    a = ap.parse_args()
    cfg = _config.load(a.config)
    apply(cfg)
    keys = a.datasets or [d["key"] for d in _config.datasets(cfg, need="activation")]
    for key in keys:
        run_dataset(key, a)


if __name__ == "__main__":
    main()
