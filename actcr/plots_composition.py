"""
plots_cd8_composition.py

CD8 T-cell composition along the reactivity axis, per sample, for the five
all-cell test datasets (pan-cancer is CD8-only, so it has no composition):

    Colorectal (Pelka)   tumour + matched normal
    Breast (Wu)          one tumour per patient (5 treated, 2 treatment unknown)
    Breast (Bassez)      each patient's pre- and on-anti-PD1 biopsy as separate samples
    Kidney (Krishna)     tumour regions + normal
    HCC (Sharma)         HBV-negative patients, tumour + normal

Brought over from to_delete_later/cd8_fraction_panels.py (same figures, same
rules), rebuilt on the final datasets and the new inference results, plus the
reviewer-requested baseline-normalised overlay.

Inputs:
  final_dataset/<d>/<d>_allcells_final.h5ad          .obs: Sample, Patient, Tissue,
                                                      Treatment, Celltype, Cell_subtype
  inference_results/<d>/<d>_cd8_scored_activation.csv  P_TR, reactivity_call per CD8 cell

Per sample (Sample column):
  CD8 / immune cells   CD8 T cells / cells with an immune Celltype
                       (T cell, NK cell, ILC, B cell, Plasma cell, Myeloid, Mast cell)
  CD8 / all cells      CD8 T cells / every cell of the sample
  reactive fraction    Reactive CD8 / all CD8 (each dataset's own Fisher-Jenks call)
A sample needs >= MIN_CD8 CD8 T cells.

Sample category (strip / line colour, same as plots_activation.py):
  normal (green), untreated tumour (red), treated tumour (purple),
  tumour with unknown treatment (grey).

Figures (MANUSCRIPT/figures/composition/, .png + .pdf, data in data/*.csv):
  <n>_<dataset>_cd8_fractions     per dataset: CD8/immune (solid) and CD8/all (dashed),
                                  rolling mean over 4 samples + 8 equal-count bin
                                  means, samples ordered by reactive fraction
                                  (reactive fraction on the right axis)
  overlay_x_rank / _own / _common / _index
                                  all five datasets on one plot, x =
                                    rank    rank within dataset, 0..1
                                    own     each dataset's own reactive fraction
                                    common  reactive fraction re-scored with ONE
                                            Fisher-Jenks threshold on pooled P_TR
                                            (equal cells per dataset)
                                    index   rank as a count 1..n
  overlay_normalised_x_own / _common   (reviewer) every dataset's CD8 fractions
                                  divided by that dataset's own baseline = mean
                                  CD8 fraction of its samples with reactive
                                  fraction 0-0.5 (on the x-axis used), so all
                                  datasets start at 1 and only the shape differs.
                                  CD8/immune and CD8/all are normalised separately.
  cells_per_patient.pdf           cells and CD8 cells per patient, by category
CSVs: per-sample tables, overlay curves, baselines, Spearman statistics.

Usage (from MANUSCRIPT/):  python plots_cd8_composition.py
"""

import argparse
from pathlib import Path

import h5py
from .thresholds import fj_threshold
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory
from scipy.stats import spearmanr

# this module lives in actcr/, so the project root is one level up
HERE = Path(__file__).resolve().parent.parent

MIN_CD8 = 20
WINDOW = 4
N_BINS = 8
MIN_FOR_BINS = 24
BASELINE_MAX_REACTIVE = 0.5          # reviewer: baseline = samples with reactive fraction 0..0.5
CD8_YMAX = 0.8                       # left (CD8 fraction) axis of the per-dataset figures
CD8_BLUE = "#2a78d6"
CAT_COLOR = {"normal": "#1e8449", "untreated tumour": "#c0392b", "treated tumour": "#7d3c98",
             "tumour (treatment unknown)": "#7f7f7f"}
IMMUNE = {"T cell", "NK cell", "ILC", "B cell", "Plasma cell", "Myeloid", "Mast cell"}
# validated all-pairs (dataviz validator); marker + end label are the secondary encoding
DATASETS = [
    dict(key="colorectal_pelka", label="Colorectal (Pelka)", color="#2a78d6", marker="o"),
    dict(key="breast_wu", label="Breast (Wu)", color="#eda100", marker="s"),
    dict(key="breast_bassez", label="Breast (Bassez)", color="#4a3aa7", marker="^"),
    dict(key="kidney_krishna", label="Kidney (Krishna)", color="#008300", marker="D"),
    dict(key="hcc_sharma", label="HCC (Sharma)", color="#e34948", marker="v"),
]
X_LABEL = {
    "rank": "rank within dataset (0 = least reactive, 1 = most reactive)",
    "index": "sample rank within dataset (1 = least reactive; each line ends at its dataset's sample count)",
    "own": "reactive fraction, each dataset's own Fisher-Jenks threshold",
    "common": "reactive fraction, ONE shared threshold for all five (P_TR >= {thr:.3f})",
}


def category(tissue, treatment):
    if tissue == "Normal":
        return "normal"
    if treatment == "Treated":
        return "treated tumour"
    if treatment == "Unknown_status":
        return "tumour (treatment unknown)"
    return "untreated tumour"


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


# ------------------------------------------------------------------ data
def load(c, a):
    with h5py.File(Path(a.final_dir) / c["key"] / f"{c['key']}_allcells_final.h5ad", "r") as f:
        o = pd.DataFrame({k: read_elem(f["obs"][k]) for k in
                          ["Sample", "Sample_original", "Patient", "Tissue", "Treatment",
                           "Celltype", "Cell_subtype"]})
    for k in o.columns:
        o[k] = o[k].astype(str)
    o["category"] = [category(t, r) for t, r in zip(o.Tissue, o.Treatment)]
    o["is_cd8"] = o.Cell_subtype.eq("CD8 T cell")
    o["is_immune"] = o.Celltype.isin(IMMUNE)

    m = pd.read_csv(Path(a.results_dir) / c["key"] / f"{c['key']}_cd8_scored_activation.csv",
                    usecols=["cell_id", "Sample", "P_TR", "reactivity_call"], low_memory=False)
    m["Sample"] = m["Sample"].astype(str)

    g = o.groupby("Sample")
    u = pd.DataFrame({"label": g.Sample_original.first(), "Patient": g.Patient.first(),
                      "Tissue": g.Tissue.first(), "Treatment": g.Treatment.first(),
                      "category": g.category.first(), "nCD8": g.is_cd8.sum().astype(int),
                      "n_immune": g.is_immune.sum().astype(int), "n_all": g.size()})
    u["cd8_imm"] = u.nCD8 / u.n_immune.replace(0, np.nan)
    u["cd8_all"] = u.nCD8 / u.n_all
    u["react_own"] = m.groupby("Sample").reactivity_call.apply(lambda s: (s == "Reactive").mean())
    dropped = u[(u.nCD8 < MIN_CD8) | u.react_own.isna()]
    u = u[(u.nCD8 >= MIN_CD8) & u.react_own.notna()].copy()
    m = m[m.Sample.isin(u.index)]
    pp = o.groupby(["Patient", "category"]).agg(cells=("is_cd8", "size"), CD8=("is_cd8", "sum"),
                                                samples=("Sample", "nunique")).reset_index()
    return u, m, pp, dropped


# ------------------------------------------------------------------ per dataset
def plot_dataset(c, u, out, idx, data_dir):
    d = u.sort_values("react_own")
    n = len(d)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(14, 6.2))
    bins_rows = []
    for col, ls, lab in (("cd8_imm", "-", "CD8 / immune cells"), ("cd8_all", "--", "CD8 / all cells")):
        ax.plot(x, d[col].values, "o", color=CD8_BLUE, alpha=0.28, markersize=3.5, zorder=2)
        ax.plot(x, d[col].rolling(WINDOW, center=True, min_periods=1).mean().values,
                ls, color=CD8_BLUE, lw=2.2, zorder=3, label=f"{lab}  (rolling {WINDOW})")
        if n >= MIN_FOR_BINS:
            b = pd.qcut(np.arange(n), N_BINS, labels=False)
            bx = pd.Series(x).groupby(b).mean().values
            by = d[col].groupby(b).mean().values
            ax.plot(bx, by, "s" if ls == "-" else "D", color=CD8_BLUE, markersize=9,
                    markeredgecolor="black", zorder=4)
            for xi, yi in zip(bx, by):
                ax.annotate(f"{100 * yi:.0f}%", (xi, yi), xytext=(0, 7 if ls == "-" else -12),
                            textcoords="offset points", ha="center", fontsize=7, color=CD8_BLUE,
                            weight="bold")
            rx = d.react_own.groupby(b).mean().values
            bins_rows += [dict(measure=col, bin=i + 1, mean_rank_position=bxi, mean_reactive_fraction=r,
                               mean_value=v) for i, (bxi, r, v) in enumerate(zip(bx, rx, by))]
    ax.set_ylim(0, CD8_YMAX)
    ax.axhline(0.4, color="black", lw=0.9, zorder=1)
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_ylabel("CD8 fraction", fontsize=11)
    ax.set_xticks([])
    strip = blended_transform_factory(ax.transData, ax.transAxes)
    for xi, cat in zip(x, d.category):
        ax.add_patch(Rectangle((xi - 0.45, -0.055), 0.9, 0.035, transform=strip,
                               color=CAT_COLOR[cat], clip_on=False, lw=0))
    ax2 = ax.twinx()
    ax2.plot(x, d.react_own.values, "o-", color="black", markersize=3, lw=1.3, zorder=5)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("reactive fraction", fontsize=10)
    ax2.spines["top"].set_visible(False)

    h1 = ax.get_legend_handles_labels()
    h1[0].append(Line2D([], [], color="black", marker="o", markersize=3, lw=1.3))
    h1[1].append("reactive fraction (right axis)")
    leg1 = ax.legend(*h1, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=8.5, frameon=False)
    ax.add_artist(leg1)
    present = [k for k in CAT_COLOR if k in set(d.category)]
    ax.legend(handles=[Patch(color=CAT_COLOR[k], label=f"{k} ({(d.category == k).sum()})") for k in present],
              loc="lower left", bbox_to_anchor=(0, 1.075), ncol=len(present) + 1, fontsize=8.5,
              frameon=False, title="strip colour:", title_fontsize=8.5, alignment="left")

    r1, p1 = spearmanr(d.react_own, d.cd8_imm)
    r2, p2 = spearmanr(d.react_own, d.cd8_all)
    fig.suptitle(f"{c['label']}: CD8 as a fraction of immune cells and of all cells\n"
                 f"CD8/immune: rho={r1:+.2f} (p={p1:.2g})   |   CD8/all: rho={r2:+.2f} (p={p2:.2g})"
                 f"   |   n={n} samples from {d.Patient.nunique()} patients", fontsize=12, weight="bold")
    ax.set_xlabel("samples, ordered by increasing reactive fraction (one coloured block per sample)"
                  + ("   --   squares/diamonds = 8 equal-count bin means" if n >= MIN_FOR_BINS
                     else "   --   every sample shown, no binning"), fontsize=9.5, labelpad=26)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    name = f"{idx}_{c['key']}_cd8_fractions"
    save(fig, out, name)
    tab = d.reset_index().rename(columns={"index": "Sample"})
    tab.insert(0, "order", range(1, n + 1))
    tab["cd8_imm_rolling"] = d.cd8_imm.rolling(WINDOW, center=True, min_periods=1).mean().values
    tab["cd8_all_rolling"] = d.cd8_all.rolling(WINDOW, center=True, min_periods=1).mean().values
    tab.to_csv(data_dir / f"{name}.csv", index=False)
    if bins_rows:
        pd.DataFrame(bins_rows).to_csv(data_dir / f"{name}_bins.csv", index=False)
    return dict(dataset=c["label"], n_samples=n, n_patients=d.Patient.nunique(),
                rho_cd8_imm=r1, p_cd8_imm=p1, rho_cd8_all=r2, p_cd8_all=p2)


# ------------------------------------------------------------------ overlays
def overlay_curve(u, xmode):
    """Sorted samples with x, rolling CD8 curves (raw and, if present, normalised)."""
    key = "react_common" if xmode == "common" else "react_own"
    d = u.sort_values(key).copy()
    if xmode == "rank":
        d["x"] = np.linspace(0, 1, len(d)) if len(d) > 1 else 0.0
    elif xmode == "index":
        d["x"] = np.arange(1, len(d) + 1)
    else:
        d["x"] = d[key]
    d["x_reactive"] = d[key]
    for col in [c for c in ("cd8_imm", "cd8_all", "cd8_imm_norm", "cd8_all_norm") if c in d]:
        d[col + "_rolling"] = d[col].rolling(WINDOW, center=True, min_periods=1).mean()
    return d


def end_labels(ax, ends, gap):
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < gap:
            ends[i][0] = ends[i - 1][0] + gap
    for ylab, xend, lab, col in ends:
        ax.annotate(lab, (xend, ylab), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=col, weight="bold")


def plot_overlay(data, xmode, out, data_dir, thr):
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax2 = ax.twinx()
    rows, ends, curves = [], [], []
    for c, u in data:
        d = overlay_curve(u, xmode)
        ax.plot(d.x, d.cd8_imm_rolling, "-", color=c["color"], lw=2.2, marker=c["marker"], markersize=4.5,
                markevery=max(1, len(d) // 8))
        ax.plot(d.x, d.cd8_all_rolling, "--", color=c["color"], lw=1.6, alpha=0.85)
        ax2.plot(d.x, d.x_reactive, ":", color=c["color"], lw=1.5, alpha=0.9)
        ends.append([d.cd8_imm_rolling.iloc[-1], d.x.iloc[-1], c["label"], c["color"]])
        r1, p1 = spearmanr(d.x_reactive, d.cd8_imm)
        r2, p2 = spearmanr(d.x_reactive, d.cd8_all)
        rows.append(dict(x_axis=xmode, dataset=c["label"], n=len(d), rho_cd8_imm=r1, p_cd8_imm=p1,
                         rho_cd8_all=r2, p_cd8_all=p2))
        curves.append(d.reset_index().rename(columns={"index": "Sample"})[
            ["Sample", "label", "category", "x", "x_reactive", "cd8_imm", "cd8_all",
             "cd8_imm_rolling", "cd8_all_rolling"]].assign(dataset=c["label"]))
    end_labels(ax, ends, 0.035)
    ax.set_ylim(0, 1)
    ax.axhline(0.4, color="black", lw=0.9, zorder=1)
    ax.set_xlabel(X_LABEL[xmode].format(thr=thr), fontsize=10)
    ax.set_ylabel(f"CD8 fraction (rolling mean over {WINDOW} samples)", fontsize=10)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("reactive fraction (Reactive CD8 / all CD8)", fontsize=10)
    ax2.spines["top"].set_visible(False)
    if xmode == "index":
        ax.set_xlim(0, max(len(u) for _, u in data) * 1.2)
    else:
        ax.set_xlim(-0.03, 1.22)
        ax.set_xticks(np.linspace(0, 1, 6))
    hs = [Line2D([], [], color=c["color"], marker=c["marker"], lw=2, label=c["label"]) for c, _ in data]
    hs += [Line2D([], [], color="grey", lw=2, label="CD8 / immune cells"),
           Line2D([], [], color="grey", lw=1.6, ls="--", label="CD8 / all cells"),
           Line2D([], [], color="grey", lw=1.5, ls=":", label="reactive fraction (right axis)")]
    ax.legend(handles=hs, loc="upper center" if xmode == "index" else "upper left", fontsize=8.5,
              frameon=False)
    title = {"rank": "x = rank within each dataset", "index": "x = sample rank as a count (1, 2, 3 ...)",
             "own": "x = each dataset's own reactive fraction",
             "common": "x = reactive fraction re-scored with one shared threshold"}[xmode]
    fig.suptitle(f"CD8 fraction along the reactivity axis, five datasets overlaid -- {title}",
                 fontsize=12, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, out, f"overlay_x_{xmode}")
    pd.concat(curves).to_csv(data_dir / f"overlay_x_{xmode}.csv", index=False)
    return rows


def add_normalised(data, xmode):
    """Divide each dataset's CD8 fractions by its mean over samples with reactive
    fraction 0..BASELINE_MAX_REACTIVE (on this x-axis). Returns the baselines."""
    key = "react_common" if xmode == "common" else "react_own"
    rows = []
    for c, u in data:
        low = u[u[key] <= BASELINE_MAX_REACTIVE]
        r = dict(x_axis=xmode, dataset=c["label"], n_samples=len(u), n_baseline_samples=len(low),
                 max_reactive_fraction=u[key].max())
        for col in ("cd8_imm", "cd8_all"):
            base = low[col].mean() if len(low) else np.nan
            u[col + "_norm"] = u[col] / base
            r[f"baseline_{col}"] = base
        rows.append(r)
    return pd.DataFrame(rows)


def plot_overlay_normalised(data, xmode, out, data_dir, thr, base):
    fig, ax = plt.subplots(figsize=(12, 6.6))
    rows, ends, curves = [], [], []
    ymax = 1.0
    for c, u in data:
        d = overlay_curve(u, xmode)
        ax.plot(d.x, d.cd8_imm_norm_rolling, "-", color=c["color"], lw=2.2, marker=c["marker"],
                markersize=4.5, markevery=max(1, len(d) // 8))
        ax.plot(d.x, d.cd8_all_norm_rolling, "--", color=c["color"], lw=1.6, alpha=0.85)
        ymax = max(ymax, d.cd8_imm_norm_rolling.max(), d.cd8_all_norm_rolling.max())
        b = base.set_index("dataset").loc[c["label"]]
        tag = f"{c['label']}  (baseline {100 * b.baseline_cd8_imm:.0f}% / {100 * b.baseline_cd8_all:.0f}%)"
        ends.append([d.cd8_imm_norm_rolling.iloc[-1], d.x.iloc[-1], c["label"], c["color"]])
        r1, p1 = spearmanr(d.x_reactive, d.cd8_imm_norm)
        r2, p2 = spearmanr(d.x_reactive, d.cd8_all_norm)
        rows.append(dict(x_axis=f"{xmode}_normalised", dataset=c["label"], n=len(d), rho_cd8_imm=r1,
                         p_cd8_imm=p1, rho_cd8_all=r2, p_cd8_all=p2))
        curves.append(d.reset_index().rename(columns={"index": "Sample"})[
            ["Sample", "label", "category", "x", "cd8_imm", "cd8_all", "cd8_imm_norm", "cd8_all_norm",
             "cd8_imm_norm_rolling", "cd8_all_norm_rolling"]].assign(dataset=c["label"], legend=tag))
    end_labels(ax, ends, 0.035 * ymax * 1.1)
    ax.axhline(1.0, color="black", lw=0.9, zorder=1)
    ax.axvspan(-0.03, BASELINE_MAX_REACTIVE, color="#f0f0f0", zorder=0)
    ax.set_ylim(0, ymax * 1.1)
    ax.set_xlim(-0.03, 1.22)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel(X_LABEL[xmode].format(thr=thr), fontsize=10)
    ax.set_ylabel(f"CD8 fraction / dataset baseline (rolling mean over {WINDOW} samples)", fontsize=10)
    hs = [Line2D([], [], color=c["color"], marker=c["marker"], lw=2, label=t)
          for (c, _), t in zip(data, [cv.legend.iloc[0] for cv in curves])]
    hs += [Line2D([], [], color="grey", lw=2, label="CD8 / immune cells"),
           Line2D([], [], color="grey", lw=1.6, ls="--", label="CD8 / all cells"),
           Patch(facecolor="#f0f0f0", edgecolor="#999999", label=f"baseline window (reactive fraction 0-{BASELINE_MAX_REACTIVE})")]
    ax.legend(handles=hs, loc="upper left", fontsize=8.5, frameon=False,
              title="baseline = mean CD8/immune / CD8/all at reactive fraction 0-0.5", title_fontsize=8)
    title = "own reactive fraction" if xmode == "own" else "reactive fraction, one shared threshold"
    short = [r["dataset"] for _, r in base.iterrows() if r.max_reactive_fraction <= BASELINE_MAX_REACTIVE]
    note = (f"\n{', '.join(short)}: no sample above reactive fraction {BASELINE_MAX_REACTIVE}, "
            f"so the whole dataset is its baseline" if short else "")
    fig.suptitle(f"CD8 fraction normalised to each dataset's baseline -- x = {title}{note}",
                 fontsize=12, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, out, f"overlay_normalised_x_{xmode}")
    pd.concat(curves).to_csv(data_dir / f"overlay_normalised_x_{xmode}.csv", index=False)
    return rows


# ------------------------------------------------------------------ cells per patient
def cells_pdf(pps, path):
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 4 + 0.3 * len(pps)))
        ax.axis("off")
        rows = [[c["label"], pp.Patient.nunique(), int(pp.samples.sum()), f"{int(pp.cells.sum()):,}",
                 f"{int(pp.CD8.sum()):,}"] for c, pp in pps]
        t = ax.table(cellText=rows, colLabels=["dataset", "patients", "samples", "cells", "CD8 cells"],
                     loc="center", cellLoc="left")
        t.auto_set_font_size(False)
        t.set_fontsize(10)
        t.scale(1, 1.6)
        ax.set_title("Cells per patient -- the five datasets as used in the CD8 composition figures\n"
                     "(final_dataset; HCC: HBV-negative patients; kidney: PBMC and lymph node excluded; "
                     "Bassez: treatment-naive cohort)", fontsize=12, weight="bold")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        for c, pp in pps:
            w = pp.pivot_table(index="Patient", columns="category", values="cells", aggfunc="sum", fill_value=0)
            w8 = pp.pivot_table(index="Patient", columns="category", values="CD8", aggfunc="sum", fill_value=0)
            ns = pp.groupby("Patient").samples.sum()
            order = w.sum(axis=1).sort_values().index
            w, w8, ns = w.loc[order], w8.reindex(order), ns.loc[order]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, max(4.5, 0.26 * len(order) + 2)), sharey=True)
            for ax, tab, title in ((a1, w, "all cells"), (a2, w8, "CD8 cells")):
                left = np.zeros(len(tab))
                for cat in [k for k in CAT_COLOR if k in tab.columns]:
                    ax.barh(range(len(tab)), tab[cat].values, left=left, color=CAT_COLOR[cat], label=cat,
                            height=0.75)
                    left += tab[cat].values
                for i, v in enumerate(left):
                    ax.text(v, i, f" {int(v):,}", va="center", fontsize=7)
                ax.set_title(title, loc="left", fontsize=10, weight="bold")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.set_xlim(0, left.max() * 1.18)
            a1.set_yticks(range(len(order)), [f"{p}  ({int(ns[p])} sample{'s' if ns[p] != 1 else ''})"
                                              for p in order], fontsize=7.5)
            a1.legend(fontsize=8, frameon=False, loc="lower right")
            fig.suptitle(f"{c['label']} -- cells per patient ({len(order)} patients, {int(ns.sum())} samples)",
                         fontsize=12, weight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(f"  saved {path.name}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-dir", default=str(HERE / "final_dataset"))
    ap.add_argument("--results-dir", default=str(HERE / "inference_results_11gene"))
    ap.add_argument("--output-dir", default=str(HERE / "figures_11gene" / "composition"))
    a = ap.parse_args()
    out = Path(a.output_dir)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    data, merged, pps, drops = [], [], [], []
    for c in DATASETS:
        u, m, pp, dropped = load(c, a)
        print(f"{c['label']:20s} {len(u):3d} samples / {u.Patient.nunique():2d} patients "
              f"({len(dropped)} below {MIN_CD8} CD8)  {u.category.value_counts().to_dict()}")
        data.append((c, u))
        merged.append(m)
        pps.append((c, pp))
        drops.append(dropped.reset_index().rename(columns={"index": "Sample"}).assign(dataset=c["label"]))
    pd.concat(drops).to_csv(data_dir / "samples_below_cd8_floor.csv", index=False)

    rng = np.random.default_rng(0)
    k = min(len(m) for m in merged)
    pool = np.concatenate([rng.choice(m.P_TR.values, k, replace=False) for m in merged])
    # min of the UPPER class, so `P_TR >= thr` is exactly the Jenks split
    thr = fj_threshold(pool)
    print(f"\nshared Fisher-Jenks threshold on pooled P_TR ({k:,} cells per dataset): {thr:.4f}\n")
    for (c, u), m in zip(data, merged):
        u["react_common"] = m.assign(r=m.P_TR >= thr).groupby("Sample").r.mean()

    stats = [plot_dataset(c, u, out, i + 1, data_dir) for i, (c, u) in enumerate(data)]
    pd.DataFrame(stats).to_csv(data_dir / "per_dataset_stats.csv", index=False)

    ov = []
    for mode in ("rank", "own", "common", "index"):
        ov += plot_overlay(data, mode, out, data_dir, thr)
    bases = []
    for mode in ("own", "common"):
        base = add_normalised(data, mode)
        bases.append(base)
        ov += plot_overlay_normalised(data, mode, out, data_dir, thr, base)
    pd.concat(bases).to_csv(data_dir / "normalisation_baselines.csv", index=False)
    o = pd.DataFrame(ov)
    o.to_csv(data_dir / "overlay_stats.csv", index=False)
    print("\n" + pd.concat(bases).round(3).to_string(index=False))
    print("\n" + o.round(3).to_string(index=False))

    for c, u in data:
        u.drop(columns=[x for x in u.columns if x.endswith("_norm")]).to_csv(
            data_dir / f"{c['key']}_per_sample.csv", index_label="Sample")
    cells_pdf(pps, out / "cells_per_patient.pdf")


if __name__ == "__main__":
    main()
