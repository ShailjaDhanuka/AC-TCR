"""
qc_final.py

Post-filtration QC + harmonised labelling for every dataset in
MANUSCRIPT/final_dataset/ (built by build_final_dataset.py), one dataset at a
time. Files contain ALL deposited cell types except where the deposit itself
is CD8-only (pdac_training, pancancer_zheng). No model output is stored.

Per dataset:
  1. QC plots on the final (already filtered) cells: per-Sample violins
     (genes, UMI, % mito) coloured by Treatment, counts-vs-genes scatter,
     PCA variance ratio. PDAC (no raw counts) uses the authors' nFeature_RNA /
     nCount_RNA and has no mito panel.
  2. Harmonised .obs columns written into the .h5ad (.obs only):
       Dataset, Patient,
       Sample               <Patient>_<n>, numbered per patient in sorted order
                            of the original sample name (Bassez: Pre before On)
       Sample_original      the deposit's sample name
       Tissue               Tumor / Normal
       Treatment            Treated / NA / Unknown_status   (see below)
       Treatment_detail     source text for the Treatment call
       Celltype             broad cell type, same words in every dataset
                            (deposit cell_type translated via CELLTYPE below)
       Cell_subtype         one level finer, also shared: CD8 T cell / CD4 T cell /
                            Other T cell / NK cell / Macrophage / Monocyte / ...
                            (SUBTYPE table + celltypes() below)
       Cell_subtype_original the authors' own finest label, unchanged
  3. Label checks (one row per check in postfiltration_qc_label_checks.csv).
  4. UMAPs (stored embedding) coloured by Patient, Sample, Treatment, Tissue,
     Celltype, Cell_subtype.

Treatment = was a treatment given before this sample was taken?
  Treated         yes (normal tissue of a treated patient included)
  NA              no treatment given, or none reported
  Unknown_status  nothing is known about the patient (Wu CID4290A, CID4530N)
Stored as the STRING "NA"; read CSVs with keep_default_na=False to keep it.

Outputs (final_dataset/):
  <name>/qc_plots/*.png
  postfiltration_qc_labelling_checking.pdf    the document
  postfiltration_qc_labelling_checking.csv    one row per sample
  postfiltration_qc_label_checks.csv          one row per check
  postfiltration_celltype_mapping.csv         original label -> Celltype / Cell_subtype
  final_dataset_summary.csv, README.md
"""

import glob
import os
import re

import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import scanpy as sc
# anndata moved these from .experimental to .io in 0.11; this project runs
# against both, so import from whichever this environment provides.
try:
    from anndata.io import write_elem
except ImportError:                      # anndata < 0.11
    from anndata.experimental import write_elem

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "final_dataset")
DOC = os.path.join(FINAL, "postfiltration_qc_labelling_checking")

NO_TREATMENT = "NA"
TREAT_COLORS = {"Treated": "#7d3c98", "NA": "#2a78d6", "Unknown_status": "#8a8880"}
ORDER = ["pdac_training", "pancancer_zheng", "colorectal_pelka", "breast_wu", "breast_bassez",
         "kidney_krishna", "hcc_sharma"]
LABEL_COLS = ["Dataset", "Patient", "Sample", "Sample_original", "Tissue", "Treatment",
              "Treatment_detail", "Celltype", "Cell_subtype", "Cell_subtype_original"]

# deposit cell_type -> shared Celltype
CELLTYPE = {
    "T_cell": "T cell", "Tgd": "T cell", "TZBTB16": "T cell",
    "NK_cell": "NK cell", "ILC": "ILC",
    "B_cell": "B cell", "Plasma": "Plasma cell", "Plasmablast": "Plasma cell",
    "Macrophage": "Myeloid", "Monocyte": "Myeloid", "Myeloid": "Myeloid",
    "Dendritic": "Myeloid", "Granulocyte": "Myeloid",
    "Mast": "Mast cell",
    "Malignant": "Malignant", "Epithelial": "Epithelial", "Hepatocyte": "Epithelial",
    "Endothelial": "Endothelial",
    "Fibroblast": "Stromal", "Myofibroblast": "Stromal", "Pericyte": "Stromal",
    "SmoothMuscle": "Stromal", "Schwann": "Stromal",
}
# deposit cell_type -> Cell_subtype for the non-T lineages
SUBTYPE = {
    "Macrophage": "Macrophage", "Monocyte": "Monocyte", "Dendritic": "Dendritic cell",
    "Granulocyte": "Granulocyte", "Myeloid": "Myeloid (unspecified)",
    "Fibroblast": "Fibroblast", "Myofibroblast": "Myofibroblast", "Pericyte": "Pericyte",
    "SmoothMuscle": "Smooth muscle", "Schwann": "Schwann cell",
    "Hepatocyte": "Hepatocyte", "Epithelial": "Epithelial",
    "Plasma": "Plasma cell", "Plasmablast": "Plasmablast",
}
NK_IN_T = re.compile(r"(?:^|[^A-Za-z])NK(?:$|[^T])", re.I)     # NK but not NKT


# =========================================================== labelling
def base_labels(name, o):
    s = lambda c: o[c].astype(str)
    na = NO_TREATMENT
    if name == "pdac_training":
        pat = s("orig.ident")
        return dict(Patient=pat, Sample_original=pat, Tissue="Tumor", Treatment=na,
                    Treatment_detail="no treatment reported (paper: primary resected PDAC)",
                    Cell_subtype_original="cluster " + s("seurat_clusters"))
    if name == "pancancer_zheng":
        normal = s("loc").eq("N")
        return dict(Patient=s("patient"), Sample_original=s("libraryID"),
                    Tissue=np.where(normal, "Normal", "Tumor"), Treatment=na,
                    Treatment_detail="no treatment reported; " + s("cancerType"),
                    Cell_subtype_original=s("meta.cluster"))
    if name == "colorectal_pelka":
        normal = s("sample_type").eq("Normal")
        return dict(Patient=s("patient"), Sample_original=s("sample"),
                    Tissue=np.where(normal, "Normal", "Tumor"), Treatment=na,
                    Treatment_detail=np.where(normal, "normal colon; treatment-naive patient",
                                              "treatment-naive primary CRC (paper, STAR Methods)"),
                    Cell_subtype_original=s("cell_subtype"))
    if name == "hcc_sharma":
        normal = s("source").eq("normal")
        return dict(Patient=s("patient"), Sample_original=s("sample"),
                    Tissue=np.where(normal, "Normal", "Tumor"), Treatment=na,
                    Treatment_detail=np.where(s("patient").eq("HN1"), "healthy donor liver",
                                              np.where(normal, "adjacent normal liver; no treatment reported",
                                                       "no treatment reported")) + "; HBV " + s("viral"),
                    Cell_subtype_original=s("cell_subtype"))
    if name == "kidney_krishna":
        normal = s("type").eq("Normal")
        tr = s("treatment")
        return dict(Patient=s("patient"), Sample_original=s("sample"),
                    Tissue=np.where(normal, "Normal", "Tumor"),
                    Treatment=np.where(tr.str.startswith("Untreated"), na, "Treated"),
                    Treatment_detail=tr, Cell_subtype_original=s("cell_subtype"))
    if name == "breast_wu":
        tr = o["treatment"].astype(str).replace("NA", np.nan) if "treatment" in o else pd.Series(np.nan, o.index)
        known = tr.notna()
        treat = np.where(~known, "Unknown_status",
                         np.where(tr.astype(str).str.startswith("Treated"), "Treated", na))
        detail = tr.astype(str).where(known, "no clinical record")
        if "details_treatment" in o:
            d2 = o["details_treatment"].astype(str)
            detail = np.where(~d2.isin(["NA", "nan"]), detail + ": " + d2, detail)
        return dict(Patient=s("patient"), Sample_original=s("sample"), Tissue="Tumor",
                    Treatment=treat, Treatment_detail=detail, Cell_subtype_original=s("cell_subtype"))
    if name == "breast_bassez":
        # cohort "treatment_naive": Pre = before anti-PD1 (NA), On = on anti-PD1 (Treated).
        # cohort "neoadjuvant_chemo" (NACT + ICB): both biopsies come after
        # neoadjuvant chemotherapy, so Pre is Treated as well.
        on = s("timepoint").eq("On")
        nact = s("cohort").eq("neoadjuvant_chemo")
        return dict(Patient=s("sample"), Sample_original=s("sample") + "_" + s("timepoint"),
                    Tissue="Tumor", Treatment=np.where(on | nact, "Treated", na),
                    Treatment_detail=np.where(nact, "neoadjuvant chemo; ", "") +
                    np.where(on, "on anti-PD1", "pre anti-PD1"),
                    Cell_subtype_original=s("cell_subtype"))
    raise SystemExit(f"no labelling rule for {name}")


def celltypes(name, o):
    """Celltype + Cell_subtype from the deposit's cell_type and the builder's
    lineage (CD8 T / CD4 T / other T/NK, from each deposit's own labels)."""
    if name == "pdac_training":
        n = len(o)
        return pd.Series(["T cell"] * n, o.index), pd.Series(["CD8 T cell"] * n, o.index)
    ct = o["cell_type"].astype(str)
    lin = o["lineage"].astype(str)
    sub_orig = o["cell_subtype"].astype(str)
    celltype = ct.map(CELLTYPE)
    celltype[ct.isin(["nan", "NA", "None", ""])] = "Unassigned"
    celltype = celltype.fillna("Other")
    subtype = ct.map(SUBTYPE)
    subtype = subtype.where(subtype.notna(), celltype)
    isT = celltype.eq("T cell")
    subtype[isT & lin.eq("CD8 T")] = "CD8 T cell"
    subtype[isT & lin.eq("CD4 T")] = "CD4 T cell"
    other_t = isT & ~lin.isin(["CD8 T", "CD4 T"])
    nk = other_t & sub_orig.str.contains(NK_IN_T)
    celltype[nk] = "NK cell"
    subtype[nk] = "NK cell"
    subtype[other_t & ~nk] = "Other T cell"
    return celltype, subtype


def sample_numbers(lab, name):
    pairs = lab[["Patient", "Sample_original"]].drop_duplicates()
    if name == "breast_bassez":
        pairs = pairs.assign(_k=pairs["Sample_original"].str.endswith("_On").astype(int)) \
            .sort_values(["Patient", "_k"])
    else:
        pairs = pairs.sort_values(["Patient", "Sample_original"])
    pairs["Sample"] = pairs["Patient"] + "_" + (pairs.groupby("Patient").cumcount() + 1).astype(str)
    return lab["Sample_original"].map(pairs.set_index("Sample_original")["Sample"])


def make_labels(name, o):
    lab = pd.DataFrame(index=o.index)
    for k, v in base_labels(name, o).items():
        lab[k] = pd.Series(v, index=o.index).astype(str) if not np.isscalar(v) else str(v)
    lab["Sample"] = sample_numbers(lab, name)
    lab["Dataset"] = name
    lab["Celltype"], lab["Cell_subtype"] = celltypes(name, o)
    return lab[LABEL_COLS]


ALLOWED_CT = set(CELLTYPE.values()) | {"Unassigned"}


def checks(name, lab):
    per = lab.groupby("Sample")
    missing = sum(int(lab[c].isin(["nan", "None", ""]).sum() + lab[c].isna().sum())
                  for c in LABEL_COLS if c != "Treatment")
    rows = [
        ("no missing labels", missing == 0),
        ("each Sample -> one Patient", bool((per["Patient"].nunique() == 1).all())),
        ("each Sample -> one Sample_original", bool((per["Sample_original"].nunique() == 1).all())),
        ("each Sample -> one Tissue", bool((per["Tissue"].nunique() == 1).all())),
        ("each Sample -> one Treatment", bool((per["Treatment"].nunique() == 1).all())),
        ("Treatment in {Treated, NA, Unknown_status}", bool(lab["Treatment"].isin(TREAT_COLORS).all())),
        ("Tissue in {Tumor, Normal}", bool(lab["Tissue"].isin(["Tumor", "Normal"]).all())),
        ("every deposit cell type mapped (no 'Other')", bool(lab["Celltype"].isin(ALLOWED_CT).all())),
        ("CD8 T cells present", bool(lab["Cell_subtype"].eq("CD8 T cell").any())),
    ]
    return pd.DataFrame([dict(dataset=name, check=c, passed=p) for c, p in rows])


# =========================================================== plots
def qc_metric_cols(o):
    if "n_genes_by_counts" in o:
        return [("n_genes_by_counts", "genes per cell"), ("total_counts", "UMI counts per cell"),
                ("pct_counts_mt", "% mitochondrial")]
    return [("nFeature_RNA", "genes per cell (authors')"), ("nCount_RNA", "UMI counts per cell (authors')")]


def sample_order(samples):
    return sorted(samples, key=lambda x: (x.rsplit("_", 1)[0], int(x.rsplit("_", 1)[1])))


def plot_violins(name, o, outdir):
    metrics = qc_metric_cols(o)
    order = sample_order(o["Sample"].unique())
    n = len(order)
    tcol = o.groupby("Sample", observed=True)["Treatment"].first()
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(9, 0.22 * n + 3), 3.0 * len(metrics)),
                             squeeze=False)
    grp = {smp: idx for smp, idx in o.groupby("Sample", observed=True).indices.items()}
    for ax, (col, lbl) in zip(axes[:, 0], metrics):
        v = o[col].to_numpy()
        data = [v[grp[smp]] for smp in order]
        parts = ax.violinplot(data, positions=range(n), widths=0.8, showmedians=True)
        for b, smp in zip(parts["bodies"], order):
            b.set_facecolor(TREAT_COLORS[tcol[smp]]); b.set_alpha(0.6)
        ax.set_ylabel(lbl, fontsize=8)
        ax.set_xticks(range(n))
        ax.set_xticklabels(order, rotation=90, fontsize=5 if n > 40 else 7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.6) for c in TREAT_COLORS.values()]
    axes[0, 0].legend(handles, [f"Treatment: {t}" for t in TREAT_COLORS], fontsize=7, ncol=3,
                      loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False)
    fig.suptitle(f"{name} -- QC metrics per Sample, after filtering ({len(o):,} cells)",
                 fontsize=11, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p = os.path.join(outdir, "qc_violins.png")
    plt.savefig(p, dpi=130); plt.close()
    return p


def plot_scatter(name, o, outdir):
    metrics = qc_metric_cols(o)
    g, c = metrics[0][0], metrics[1][0]
    cc = "pct_counts_mt" if "pct_counts_mt" in o else "log10GenesPerUMI"
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sca = ax.scatter(o[c], o[g], c=o[cc], cmap="viridis", s=2, alpha=0.4, rasterized=True)
    plt.colorbar(sca, ax=ax, label=cc)
    ax.set_xlabel(c); ax.set_ylabel(g)
    ax.set_title(f"{name} -- counts vs genes (after filtering)", fontsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p = os.path.join(outdir, "qc_scatter.png")
    plt.savefig(p, dpi=130); plt.close()
    return p


def plot_pca_var(name, vr, outdir):
    vr = 100 * np.asarray(vr)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(vr) + 1), vr, marker="o", markersize=3, color="#0072B2")
    ax.set_xlabel("PC"); ax.set_ylabel("% variance explained")
    ax.set_title(f"{name} -- PCA variance ratio", fontsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p = os.path.join(outdir, "pca_variance_ratio.png")
    plt.savefig(p, dpi=130); plt.close()
    return p


def plot_umaps(name, o, xumap, outdir):
    cols = ["Patient", "Sample", "Treatment", "Tissue", "Celltype", "Cell_subtype"]
    a = ad.AnnData(obs=o[cols].copy())
    a.obsm["X_umap"] = xumap
    for c in cols:
        a.obs[c] = a.obs[c].astype(str).astype("category")
    a.uns["Treatment_colors"] = [TREAT_COLORS[t] for t in a.obs["Treatment"].cat.categories]
    size = 120000 / max(len(o), 1)
    paths = []
    for col in cols:
        ncat = a.obs[col].nunique()
        fig, ax = plt.subplots(figsize=(8 if ncat <= 30 else 6.5, 5.8))
        sc.pl.umap(a, color=col, ax=ax, show=False, frameon=True, size=min(max(size, 0.5), 8),
                   title=f"{name} -- {col} ({ncat})",
                   legend_loc="right margin" if ncat <= 30 else None, legend_fontsize=6)
        # visible axes: frame, tick marks with values, and axis labels
        ax.xaxis.set_major_locator(matplotlib.ticker.AutoLocator())
        ax.yaxis.set_major_locator(matplotlib.ticker.AutoLocator())
        ax.tick_params(axis="both", which="both", bottom=True, left=True,
                       labelbottom=True, labelleft=True, labelsize=7)
        ax.set_xlabel("UMAP1", fontsize=9); ax.set_ylabel("UMAP2", fontsize=9)
        plt.tight_layout()
        p = os.path.join(outdir, f"umap_{col}.png")
        plt.savefig(p, dpi=130); plt.close()
        paths.append(p)
    return paths


# =========================================================== per dataset
def dataset_file(name):
    hits = glob.glob(os.path.join(FINAL, name, f"{name}_*_final.h5ad"))
    return hits[0] if hits else None


def run_dataset(name):
    path = dataset_file(name)
    outdir = os.path.join(FINAL, name, "qc_plots")
    os.makedirs(outdir, exist_ok=True)
    b = ad.read_h5ad(path, backed="r")
    o = b.obs.copy()
    xumap = np.asarray(b.obsm["X_umap"])
    if "pca" in b.uns and "variance_ratio" in b.uns["pca"]:
        vr = np.asarray(b.uns["pca"]["variance_ratio"])
    else:
        xp = np.asarray(b.obsm["X_pca"]); v = xp.var(axis=0); vr = v / v.sum()
    b.file.close()

    lab = make_labels(name, o)
    for c in LABEL_COLS:
        o[c] = lab[c].astype("category")
    chk = checks(name, lab)
    with h5py.File(path, "r+") as f:
        del f["obs"]
        write_elem(f, "obs", o)

    figs = [plot_violins(name, o, outdir), plot_scatter(name, o, outdir),
            plot_pca_var(name, vr, outdir)] + plot_umaps(name, o, xumap, outdir)

    m = qc_metric_cols(o)
    oo = o.assign(_cd8=lab["Cell_subtype"].eq("CD8 T cell"), _cd4=lab["Cell_subtype"].eq("CD4 T cell"),
                  _mal=lab["Celltype"].eq("Malignant"))
    if name == "pdac_training":
        t = o["Reactivity (n=118)"].astype(str)
        oo = oo.assign(_tr=t.eq("TR"), _ntr=t.eq("NTR"))
    g = oo.groupby("Sample", observed=True)
    agg = dict(Dataset=("Dataset", "first"), Patient=("Patient", "first"),
               Sample_original=("Sample_original", "first"), Tissue=("Tissue", "first"),
               Treatment=("Treatment", "first"), Treatment_detail=("Treatment_detail", "first"),
               n_cells=("Patient", "size"), n_CD8_T=("_cd8", "sum"), n_CD4_T=("_cd4", "sum"),
               n_malignant=("_mal", "sum"),
               median_genes=(m[0][0], "median"), median_counts=(m[1][0], "median"))
    if "pct_counts_mt" in o:
        agg["median_pct_mt"] = ("pct_counts_mt", "median")
    if name == "pdac_training":
        agg.update(TR_labelled=("_tr", "sum"), NTR_labelled=("_ntr", "sum"))
    summ = g.agg(**agg).reset_index()
    for c in summ.columns:
        if str(summ[c].dtype) == "category":
            summ[c] = summ[c].astype(str)
    rank = {v: i for i, v in enumerate(sample_order(summ["Sample"]))}
    summ = summ.sort_values("Sample", key=lambda s: s.map(rank)).reset_index(drop=True)

    mapping = pd.DataFrame({"Dataset": name,
                            "cell_type_original": o["cell_type"].astype(str) if "cell_type" in o else "CD8 (deposit)",
                            "Cell_subtype_original": lab["Cell_subtype_original"],
                            "Celltype": lab["Celltype"], "Cell_subtype": lab["Cell_subtype"]})
    mapping = mapping.value_counts().rename("cells").reset_index() \
        .sort_values(["Celltype", "Cell_subtype", "cells"], ascending=[True, True, False])

    qcf = os.path.join(FINAL, name, f"{name}_qc_filtering.csv")
    qclog = pd.read_csv(qcf) if os.path.exists(qcf) else None
    ct_counts = lab["Celltype"].value_counts()
    print(f"  {name}: {len(o):,} cells, {lab.Patient.nunique()} patients, {lab.Sample.nunique()} samples; "
          f"Treatment (samples) {lab.groupby('Sample').Treatment.first().value_counts().to_dict()}; "
          f"CD8 T {int(lab.Cell_subtype.eq('CD8 T cell').sum()):,}; "
          f"checks {'all passed' if chk.passed.all() else 'FAILED: ' + ', '.join(chk.loc[~chk.passed, 'check'])}",
          flush=True)
    return dict(summ=summ, chk=chk, mapping=mapping, figs=figs, qclog=qclog, ct=ct_counts,
                n=len(o), genes=None)


# =========================================================== document
def table_pages(pdf, df, title, rows_per_page=34, fontsize=6.5):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].round(1)
    for start in range(0, max(len(df), 1), rows_per_page):
        part = df.iloc[start:start + rows_per_page]
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        ax.set_title(title + (f"  (rows {start + 1}-{start + len(part)} of {len(df)})"
                              if len(df) > rows_per_page else ""), fontsize=10, weight="bold", loc="left")
        if len(part):
            t = ax.table(cellText=part.astype(str).values, colLabels=list(part.columns),
                         loc="upper left", cellLoc="left")
            t.auto_set_font_size(False); t.set_fontsize(fontsize)
            t.auto_set_column_width(range(part.shape[1]))
        pdf.savefig(fig); plt.close(fig)


def image_page(pdf, path):
    img = plt.imread(path)
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96]); ax.axis("off")
    ax.imshow(img)
    pdf.savefig(fig); plt.close(fig)


INTRO = """Post-filtration QC and labelling check -- final_dataset/

Data: every cell type in each original download (built by build_final_dataset.py),
except pdac_training and pancancer_zheng, whose deposits contain CD8 T cells only.
No model output (P_TR, reactivity calls, activation scores) is stored; PDAC keeps its
ground-truth TR / NTR training labels.

QC (all cells, build_final_dataset.py): >= 200 genes, >= 500 UMI, <= 20% mitochondrial
reads per cell (colorectal: <= 50%, the authors' own threshold -- colon epithelium is
mitochondria-rich; 20% would remove 71% of normal epithelial cells); genes detected in >= 3 kept cells. X = normalize_total(1e4) + log1p,
raw counts in layers["counts"]. Cohort exclusions before QC: Krishna PBMC, lymph node and
cells without a cell type; pan-cancer blood (loc P); Bassez neoadjuvant-chemotherapy
cohort (11 patients, BIOKEY_32-42: T cells have no CD4 / CD8 subtype in the deposit);
Sharma HBV-positive patients (P1, P2, P4, P7, P11, P14).
PDAC: authors' CD8 deposit (already filtered by the authors), no further cells removed.

Harmonised .obs columns: Dataset, Patient, Sample (<Patient>_<n>), Sample_original,
Tissue (Tumor / Normal), Treatment, Treatment_detail, Celltype, Cell_subtype,
Cell_subtype_original (authors' label).

Treatment: Treated = a treatment was given before sampling (normal tissue of a treated
patient included); NA = no treatment given or reported; Unknown_status = nothing known
about the patient (Wu CID4290A / CID4530N). Tumour vs normal is in Tissue.

Celltype vocabulary (all datasets): T cell, NK cell, ILC, B cell, Plasma cell, Myeloid,
Mast cell, Malignant, Epithelial, Endothelial, Stromal, Unassigned (no label in deposit).
Cell_subtype: CD8 T cell / CD4 T cell / Other T cell (each deposit's own CD8 / CD4
labels), NK cell, Macrophage, Monocyte, Dendritic cell, Granulocyte, Fibroblast, ...
The full original -> harmonised mapping is tabulated per dataset."""


def main():
    names = [n for n in ORDER if dataset_file(n)]
    results = {}
    for n in names:
        results[n] = run_dataset(n)

    allsum = pd.concat([r["summ"] for r in results.values()], ignore_index=True)
    allchk = pd.concat([r["chk"] for r in results.values()], ignore_index=True)
    allmap = pd.concat([r["mapping"] for r in results.values()], ignore_index=True)
    allsum.to_csv(DOC + ".csv", index=False)
    allchk.to_csv(os.path.join(FINAL, "postfiltration_qc_label_checks.csv"), index=False)
    allmap.to_csv(os.path.join(FINAL, "postfiltration_celltype_mapping.csv"), index=False)

    overview = allsum.groupby("Dataset", sort=False).agg(
        cells=("n_cells", "sum"), patients=("Patient", "nunique"), samples=("Sample", "nunique"),
        **{f"samples_{t}": ("Treatment", lambda s, t=t: int((s == t).sum())) for t in TREAT_COLORS},
        CD8_T=("n_CD8_T", "sum"), CD4_T=("n_CD4_T", "sum"), malignant=("n_malignant", "sum")).reset_index()
    overview.to_csv(os.path.join(FINAL, "final_dataset_summary.csv"), index=False)
    ct_tab = pd.DataFrame({n: r["ct"] for n, r in results.items()}).fillna(0).astype(int)
    ct_tab = ct_tab.rename_axis("Celltype").reset_index()

    with PdfPages(DOC + ".pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis("off")
        ax.text(0, 1, INTRO, va="top", family="monospace", fontsize=8.5)
        pdf.savefig(fig); plt.close(fig)
        table_pages(pdf, overview, "Overview per dataset (samples counted per Treatment)", fontsize=7.5)
        table_pages(pdf, ct_tab, "Cells per harmonised Celltype", fontsize=8)
        table_pages(pdf, allchk.pivot(index="check", columns="dataset", values="passed").reset_index(),
                    "Label checks (True = passed)", fontsize=7.5)
        for n, r in results.items():
            if r["qclog"] is not None:
                table_pages(pdf, r["qclog"], f"{n} -- QC filtering steps (cells, then genes)", fontsize=8)
            cols = [c for c in ["Sample", "Sample_original", "Patient", "Tissue", "Treatment",
                                "Treatment_detail", "n_cells", "n_CD8_T", "n_CD4_T", "n_malignant",
                                "TR_labelled", "NTR_labelled", "median_genes", "median_counts",
                                "median_pct_mt"] if c in r["summ"]]
            s = r["summ"][cols].copy()
            s["Treatment_detail"] = s["Treatment_detail"].str.slice(0, 40)
            table_pages(pdf, s, f"{n} -- Sample labelling", fontsize=6)
            mp = r["mapping"].drop(columns="Dataset").copy()
            mp["Cell_subtype_original"] = mp["Cell_subtype_original"].str.slice(0, 45)
            table_pages(pdf, mp, f"{n} -- cell type mapping (original -> harmonised)", fontsize=6.5)
            for p in r["figs"]:
                image_page(pdf, p)

    readme = ["# final_dataset", "", "Built by `MANUSCRIPT/build_final_dataset.py` (all cells, QC, "
              "normalisation, embedding) and labelled by `MANUSCRIPT/qc_final.py`. See "
              "`postfiltration_qc_labelling_checking.pdf` for the full description.", "",
              "| dataset | file | cells | patients | samples | CD8 T | CD4 T | malignant |",
              "|---|---|---|---|---|---|---|---|"]
    for row in overview.itertuples():
        readme.append(f"| {row.Dataset} | {os.path.basename(dataset_file(row.Dataset))} | {row.cells:,} | "
                      f"{row.patients} | {row.samples} | {row.CD8_T:,} | {row.CD4_T:,} | {row.malignant:,} |")
    readme += ["", "```", INTRO, "```", ""]
    with open(os.path.join(FINAL, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(readme))

    print(f"\nwrote {DOC}.pdf / .csv")
    print(overview.to_string(index=False))
    if not allchk.passed.all():
        print("\nFAILED checks:\n" + allchk[~allchk.passed].to_string(index=False))


if __name__ == "__main__":
    main()
