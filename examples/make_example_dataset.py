#!/usr/bin/env python
"""
examples/make_example_dataset.py -- a synthetic dataset that exercises EVERY
stage of the pipeline.

The real datasets are hundreds of megabytes each, so there is nothing in the
repository you can run end to end to check an installation, see what the input
contract looks like, or test a change. This writes one that satisfies every
stage's requirements at once:

    training.py                  Reactivity (n=118) labels, patients, the 11
                                 panel genes, clone_size_norm
    scoring.py                   log-normalised .X, the 11 panel genes,
                                 Cell_subtype, Patient
    inference_classification.py  clonotype_id, incl. cells with no TCR
    actcr.activation             the 12 UCell signature genes AND a deep enough
                                 gene background for UCell to rank against
    plotting_results.py          every cell type (not just CD8), Celltype,
                                 Tissue, Treatment, Sample, >= 20 CD8 per
                                 sample, and a spread of reactive fractions

It is written to `examples/final_dataset/example/example_allcells_final.h5ad`,
which is the layout `plotting_results.py --final-dir` expects.

Run `python examples/run_example.py` to take it through all five stages.

IS THIS REAL DATA? NO.
----------------------
Every number is drawn from a generative model. The per-sample trends -- CD8
fraction rising with the reactive fraction, bystander activation rising more
slowly than reactive activation -- are PUT IN BY THIS SCRIPT, on purpose, so
that the figures have something to draw and a broken stage is visible as a
figure that changed. They are assumptions of the simulation, not findings.
Nothing computed from this dataset is evidence of anything biological.

Usage
-----
  python examples/make_example_dataset.py
  python examples/make_example_dataset.py --n-samples 30 --seed 7
  python examples/make_example_dataset.py --out-dir /tmp/ex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from actcr.activation import ACTIVATION_GENES                    # noqa: E402
from actcr.panel import (CLONAL_FEATURE_COL, CLONOTYPE_COL,      # noqa: E402
                         GENE_PANEL, LABEL_COL, SUBSET_COL, SUBSET_VALUE)

# --------------------------------------------------------------------------
# Genes
# --------------------------------------------------------------------------
# UCell's default maxRank is 1500 and it ranks each cell against the whole
# transcriptome, so the file needs a gene background at least that deep or the
# activation score is computed against a truncated ranking. This is the main
# reason a minimal 11-gene file cannot test the pipeline.
N_BACKGROUND = 1600

# Real symbols for the cell-type calls, so a reader inspecting the file sees
# something sensible next to Celltype rather than only the panel.
LINEAGE_GENES = {
    "CD8 T cell":   ["CD8A", "CD8B", "CD3D", "CD3E"],
    "CD4 T cell":   ["CD4", "CD3D", "CD3E", "IL7R"],
    "Treg":         ["FOXP3", "IL2RA", "CD4", "CD3E"],
    "NK cell":      ["NCAM1", "KLRD1", "FCGR3A"],
    "ILC":          ["KIT", "IL1R1"],
    "B cell":       ["MS4A1", "CD79A", "CD19"],
    "Plasma cell":  ["JCHAIN", "MZB1", "XBP1"],
    "Macrophage":   ["CD68", "CD14", "LYZ"],
    "Monocyte":     ["FCN1", "S100A8", "LYZ"],
    "DC":           ["CLEC9A", "CD1C"],
    "Mast cell":    ["TPSAB1", "CPA3"],
    "Epithelial":   ["EPCAM", "KRT18", "KRT19"],
    "Fibroblast":   ["COL1A1", "COL1A2", "DCN"],
    "Endothelial":  ["PECAM1", "VWF", "CDH5"],
}

# Cell_subtype -> Celltype. actcr.plots_composition counts a cell as immune
# when Celltype is in its IMMUNE set, which is exactly these seven labels.
SUBTYPE_TO_CELLTYPE = {
    "CD8 T cell": "T cell", "CD4 T cell": "T cell", "Treg": "T cell",
    "NK cell": "NK cell", "ILC": "ILC", "B cell": "B cell",
    "Plasma cell": "Plasma cell", "Macrophage": "Myeloid",
    "Monocyte": "Myeloid", "DC": "Myeloid", "Mast cell": "Mast cell",
    "Epithelial": "Epithelial", "Fibroblast": "Fibroblast",
    "Endothelial": "Endothelial",
}
NON_CD8_IMMUNE = ["CD4 T cell", "Treg", "NK cell", "ILC", "B cell",
                  "Plasma cell", "Macrophage", "Monocyte", "DC", "Mast cell"]
NON_IMMUNE = ["Epithelial", "Fibroblast", "Endothelial"]

# --------------------------------------------------------------------------
# The CD8 reactive / bystander programme, on the 11 panel genes
# --------------------------------------------------------------------------
# (mean, sd, dropout) on the log-normalised scale. The contrast is the familiar
# one: the reactive / exhausted programme carries CXCL13, LAYN and ITGAE and
# has lost IL7R, while bystanders keep IL7R and GZMK and never express CXCL13.
PANEL_STATES = {
    "reactive": {
        "GAPDH":  (3.4, 0.45, 0.00), "CD74":   (3.1, 0.55, 0.01),
        "NKG7":   (2.3, 0.80, 0.10), "DUSP4":  (1.9, 0.70, 0.12),
        "GZMH":   (2.0, 0.85, 0.18), "GZMK":   (0.7, 0.60, 0.55),
        "CD27":   (1.6, 0.60, 0.20), "IL7R":   (0.4, 0.45, 0.70),
        "CXCL13": (2.4, 0.90, 0.08), "ITGAE":  (1.5, 0.70, 0.25),
        "LAYN":   (1.1, 0.65, 0.35),
    },
    "bystander": {
        "GAPDH":  (3.2, 0.45, 0.00), "CD74":   (2.6, 0.60, 0.02),
        "NKG7":   (2.5, 0.80, 0.08), "DUSP4":  (0.8, 0.55, 0.45),
        "GZMH":   (1.8, 0.90, 0.22), "GZMK":   (2.2, 0.80, 0.12),
        "CD27":   (1.1, 0.55, 0.35), "IL7R":   (2.1, 0.70, 0.15),
        "CXCL13": (0.1, 0.25, 0.94), "ITGAE":  (0.5, 0.45, 0.65),
        "LAYN":   (0.2, 0.30, 0.88),
    },
}

# The 12 UCell signature genes. The second number is how strongly the mean
# rises with the sample's reactive fraction. The bystander coefficient is
# deliberately about half the reactive one, which is the pattern the activation
# figures are built to display -- an ASSUMPTION of this simulation, put here so
# a broken activation stage shows up as a flat figure.
ACT_STATES = {
    "reactive":  dict(mean=1.55, sd=0.70, dropout=0.18, slope=1.10),
    "bystander": dict(mean=0.35, sd=0.32, dropout=0.68, slope=0.55),
}
# Non-CD8 cells get a low, flat activation score.
ACT_OTHER = dict(mean=0.25, sd=0.28, dropout=0.75, slope=0.0)

P_SINGLETON_CLONE = 0.75   # share of real clonotypes that are one cell
P_NO_TCR = 0.12            # CD8 cells with no recovered TCR -> NaN
MAX_CLONE = 14
# plots_composition.MIN_CD8 is 20 and plots_activation.MIN_CELLS is 50, so
# every sample must clear the larger of the two with room to spare.
MIN_CD8_PER_SAMPLE = 60
# plots_activation.MIN_CLASS_CELLS is 5 reactive AND 5 bystander per sample.
MIN_CLASS_CELLS = 6
# Ceiling for every drawn value. log1p(CP10K) expression does not exceed this
# in practice, and check_expression_scale warns above 20 because that is the
# signature of raw counts.
MAX_LOGNORM = 6.0
N_LABELLED_CLONOTYPES = 118   # matches the real training set's 118


def _obj_index(values) -> pd.Index:
    """An Index anndata will write as a plain `string-array`.

    pandas >= 3 infers its nullable string dtype for a string Index, which
    anndata 0.12 refuses to write without
    `settings.allow_write_nullable_strings`, and which anndata < 0.11 cannot
    read at all. Forcing object dtype gives the same on-disk encoding the real
    datasets use.
    """
    return pd.Index(np.array(list(values), dtype=object), dtype=object)


def _cat(values) -> pd.Categorical:
    """A categorical column, as every string column in the real files is.

    The categories need the same treatment as the index: they are written as
    their own array, so nullable-string categories fail the same check.
    """
    arr = np.array(list(values), dtype=object)
    present = sorted({v for v in arr if not _isna(v)})
    return pd.Categorical(arr, categories=_obj_index(present))


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


# --------------------------------------------------------------------------
# Sample design
# --------------------------------------------------------------------------
def design_samples(n_samples: int, rng) -> pd.DataFrame:
    """One row per sample: tissue, treatment, and its latent reactive level.

    Normal tissue sits low on the reactivity axis and tumours spread across
    it, which is what gives the composition figures an x-axis with a real
    gradient instead of a cloud. The four categories are exactly the ones
    actcr.plots_composition.category() derives from Tissue and Treatment.
    """
    n_normal = max(2, int(round(n_samples * 0.35)))
    n_tumour = n_samples - n_normal
    n_treated = max(1, int(round(n_tumour * 0.30)))
    n_unknown = max(1, int(round(n_tumour * 0.15)))
    n_untreated = n_tumour - n_treated - n_unknown

    # Normal tissue is kept at a low but non-zero reactive level rather than
    # near zero: plots_activation needs MIN_CLASS_CELLS of BOTH classes in a
    # sample, so a sample with no reactive cells at all would simply be dropped
    # from every activation figure.
    rows = []
    for i in range(n_normal):
        rows.append(dict(Tissue="Normal", Treatment=np.nan,
                         r=float(rng.uniform(0.10, 0.24))))
    for i in range(n_untreated):
        rows.append(dict(Tissue="Tumor", Treatment=np.nan,
                         r=float(rng.uniform(0.20, 0.80))))
    for i in range(n_treated):
        rows.append(dict(Tissue="Tumor", Treatment="Treated",
                         r=float(rng.uniform(0.25, 0.85))))
    for i in range(n_unknown):
        rows.append(dict(Tissue="Tumor", Treatment="Unknown_status",
                         r=float(rng.uniform(0.22, 0.60))))

    S = pd.DataFrame(rows)
    # Pair each normal with a tumour under one patient, as the real
    # tumour/normal cohorts do; the rest get their own patient.
    tum = list(S.index[S.Tissue == "Tumor"])
    nor = list(S.index[S.Tissue == "Normal"])
    patient = {}
    p = 0
    for t, n in zip(tum, nor):
        p += 1
        patient[t] = patient[n] = f"EXP{p:02d}"
    for i in tum[len(nor):] + nor[len(tum):]:
        p += 1
        patient[i] = f"EXP{p:02d}"

    S["Patient"] = [patient[i] for i in S.index]
    S["Sample"] = [f"{S.Patient[i]}_{'T' if S.Tissue[i] == 'Tumor' else 'N'}"
                   for i in S.index]
    # a patient with two tumours would collide, so de-duplicate
    seen: dict[str, int] = {}
    names = []
    for s in S.Sample:
        seen[s] = seen.get(s, 0) + 1
        names.append(s if seen[s] == 1 else f"{s}{seen[s]}")
    S["Sample"] = names
    # Sized from the CD8 count outwards, not from the total cells inwards.
    # plots_activation drops a sample with fewer than MIN_CELLS (50) CD8 cells,
    # and a realistic CD8 share of all cells is only ~10-15%, so picking a
    # total first gives samples that pass composition's floor of 20 and then
    # vanish from every activation figure.
    S["n_cd8"] = rng.integers(MIN_CD8_PER_SAMPLE, MIN_CD8_PER_SAMPLE + 70, len(S))
    return S


def cell_table(S: pd.DataFrame, rng) -> pd.DataFrame:
    """One row per cell: sample, cell type, and for CD8 cells its state.

    The CD8 share of immune cells rises with the sample's reactive level, so
    the composition figures have the relationship they are built to show.
    """
    rows = []
    for _, s in S.iterrows():
        n_cd8 = int(s.n_cd8)
        immune_frac = 0.45 + 0.22 * s.r
        cd8_of_immune = 0.20 + 0.34 * s.r
        n_immune = int(round(n_cd8 / cd8_of_immune))
        n_cells = int(round(n_immune / immune_frac))
        n_other_immune = n_immune - n_cd8
        n_non_immune = n_cells - n_immune

        # The reactive count is clamped so both classes always clear
        # plots_activation.MIN_CLASS_CELLS. That biases the realised reactive
        # fraction slightly at the ends of the axis, which is the price of
        # every sample surviving into the figures.
        n_react = int(np.clip(rng.binomial(n_cd8, s.r),
                              MIN_CLASS_CELLS, n_cd8 - MIN_CLASS_CELLS))
        cd8_states = ["reactive"] * n_react + ["bystander"] * (n_cd8 - n_react)

        subtypes = ([SUBSET_VALUE] * n_cd8
                    + list(rng.choice(NON_CD8_IMMUNE, n_other_immune))
                    + list(rng.choice(NON_IMMUNE, n_non_immune)))
        for i, st in enumerate(subtypes):
            state = cd8_states[i] if st == SUBSET_VALUE else "other"
            rows.append(dict(Sample=s.Sample, Patient=s.Patient,
                             Tissue=s.Tissue, Treatment=s.Treatment,
                             sample_r=s.r, Cell_subtype=st, state=state))
    C = pd.DataFrame(rows)
    C["Celltype"] = C.Cell_subtype.map(SUBTYPE_TO_CELLTYPE)
    return C.sample(frac=1.0, random_state=0).reset_index(drop=True)


def assign_clonotypes(C: pd.DataFrame, rng) -> pd.Series:
    """Raw per-cell clonotype ids on the CD8 cells, NaN where no TCR.

    Clones are built within a sample and within a state, so a clone is
    internally coherent -- otherwise the top-quartile aggregation would be
    averaging noise. Sizes are mostly one, matching the real deposits (75.8%
    of the pan-cancer clonotypes and 78.1% of the PDAC ones are singletons).
    """
    ids = np.full(len(C), np.nan, dtype=object)
    counter = 0
    is_cd8 = C.Cell_subtype.eq(SUBSET_VALUE).to_numpy()
    for sample in C.Sample.unique():
        for state in ("reactive", "bystander"):
            pool = np.flatnonzero(is_cd8 & (C.Sample == sample).to_numpy()
                                  & (C.state == state).to_numpy())
            pool = rng.permutation(pool)
            i = 0
            while i < len(pool):
                size = 1 if rng.random() < P_SINGLETON_CLONE else int(
                    rng.integers(2, MAX_CLONE + 1))
                counter += 1
                ids[pool[i:i + size]] = f"clonotype{counter}"
                i += size
    # drop the TCR for a slice of CD8 cells: the singleton rule in
    # actcr/thresholds.py exists for exactly these
    drop = is_cd8 & (rng.random(len(C)) < P_NO_TCR)
    ids[drop] = np.nan
    return pd.Series(ids, index=C.index, dtype=object)


def assign_labels(C: pd.DataFrame, rng) -> pd.Series:
    """TR / NTR on a sample of clonotypes, "-" elsewhere, for training.py.

    Reactivity belongs to the TCR, so the label is assigned per clonotype and
    broadcast to its cells -- never per cell.
    """
    lab = np.full(len(C), "-", dtype=object)
    ct = C[CLONOTYPE_COL]
    known = ct.dropna().unique()
    take = rng.choice(known, size=min(N_LABELLED_CLONOTYPES, len(known)),
                      replace=False)
    state_of = C.dropna(subset=[CLONOTYPE_COL]).groupby(
        CLONOTYPE_COL, observed=True).state.first()
    for c in take:
        lab[(ct == c).to_numpy()] = "TR" if state_of[c] == "reactive" else "NTR"
    return pd.Series(lab, index=C.index, dtype=object)


# --------------------------------------------------------------------------
# Expression
# --------------------------------------------------------------------------
def build_matrix(C: pd.DataFrame, genes: list[str], rng) -> sparse.csr_matrix:
    """Log-normalised expression: background + lineage + the two programmes."""
    n, g = len(C), len(genes)
    pos = {name: j for j, name in enumerate(genes)}
    X = np.zeros((n, g), dtype=np.float32)

    # 1. background, the ranking depth UCell needs. A per-gene mean so the
    #    background is not exchangeable, and heavy dropout to keep the matrix
    #    sparse and the file small.
    bg = [name for name in genes if name.startswith("BG")]
    bg_idx = np.array([pos[name] for name in bg])
    # mu clipped to the range log1p(CP10K) data actually occupies: a handful
    # of housekeeping genes reach ~5 and nothing goes near 20. Without the
    # clip the lognormal tail produces values no real log-normalised matrix
    # has, and check_expression_scale exists to catch exactly that mistake.
    mu = np.clip(rng.lognormal(-0.6, 0.6, size=len(bg)), 0.05, 2.2).astype(np.float32)
    vals = rng.normal(mu, 0.40 * mu + 0.05, size=(n, len(bg))).astype(np.float32)
    vals[rng.random((n, len(bg))) < 0.87] = 0.0
    X[:, bg_idx] = np.clip(vals, 0.0, MAX_LOGNORM)

    # 2. lineage markers for the cell's own subtype
    for subtype, markers in LINEAGE_GENES.items():
        rows = np.flatnonzero(C.Cell_subtype.eq(subtype).to_numpy())
        if not len(rows):
            continue
        for name in markers:
            v = rng.normal(2.6, 0.6, size=len(rows))
            v[rng.random(len(rows)) < 0.08] = 0.0
            X[rows, pos[name]] = np.clip(v, 0.0, MAX_LOGNORM)

    # 3. the 11 panel genes, by CD8 state
    for state, spec in PANEL_STATES.items():
        rows = np.flatnonzero(C.state.eq(state).to_numpy())
        if not len(rows):
            continue
        for name, (m, sd, drop) in spec.items():
            v = rng.normal(m, sd, size=len(rows))
            v[rng.random(len(rows)) < drop] = 0.0
            X[rows, pos[name]] = np.clip(v, 0.0, MAX_LOGNORM)

    # 4. the 12 activation genes: level depends on state AND on the sample's
    #    reactive fraction, with the bystander slope about half the reactive
    #    one (an assumption of this simulation -- see the module docstring)
    for state in ("reactive", "bystander", "other"):
        rows = np.flatnonzero(C.state.eq(state).to_numpy())
        if not len(rows):
            continue
        spec = ACT_STATES.get(state, ACT_OTHER)
        r = C.sample_r.to_numpy()[rows]
        for name in ACTIVATION_GENES:
            m = spec["mean"] + spec["slope"] * r
            v = rng.normal(m, spec["sd"])
            v[rng.random(len(rows)) < spec["dropout"]] = 0.0
            X[rows, pos[name]] = np.clip(v, 0.0, MAX_LOGNORM)

    # non-CD8 cells still need the panel genes present, or the model would be
    # scoring structural zeros for them
    other = np.flatnonzero(C.state.eq("other").to_numpy())
    for name in GENE_PANEL:
        v = rng.normal(1.0, 0.7, size=len(other))
        v[rng.random(len(other)) < 0.45] = 0.0
        X[other, pos[name]] = np.clip(v, 0.0, MAX_LOGNORM)

    return sparse.csr_matrix(X)


def build(n_samples: int, seed: int) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    S = design_samples(n_samples, rng)
    C = cell_table(S, rng)
    C[CLONOTYPE_COL] = assign_clonotypes(C, rng)
    C[LABEL_COL] = assign_labels(C, rng)

    # clone_size_norm: training.py's optional 12th feature. Derived here from
    # the raw assignment -- a per-patient z-score of the cell's clone size --
    # because the package never takes a precomputed clone size as input.
    size = C[CLONOTYPE_COL].map(
        C[CLONOTYPE_COL].value_counts()).astype(float)
    C[CLONAL_FEATURE_COL] = (
        size.groupby(C.Patient).transform(lambda v: (v - v.mean()) / (v.std(ddof=0) or 1.0))
    ).fillna(0.0)

    genes = (list(GENE_PANEL) + list(ACTIVATION_GENES)
             + sorted({m for ms in LINEAGE_GENES.values() for m in ms})
             + [f"BG{i:05d}" for i in range(N_BACKGROUND)])
    genes = list(dict.fromkeys(genes))          # de-duplicate, keep order

    cells = _obj_index([f"example_cell_{i:06d}" for i in range(len(C))])
    obs = pd.DataFrame(index=cells)
    obs["cell_id"] = _cat(cells)
    obs["Patient"] = _cat(C.Patient)
    obs["orig.ident"] = _cat(C.Patient)         # training.py's default
    obs["Sample"] = _cat(C.Sample)
    obs["Sample_original"] = _cat(C.Sample)
    obs["Tissue"] = _cat(C.Tissue)
    obs["Treatment"] = _cat(C.Treatment)        # NaN = untreated
    obs["Celltype"] = _cat(C.Celltype)
    obs[SUBSET_COL] = _cat(C.Cell_subtype)
    obs[CLONOTYPE_COL] = _cat(C[CLONOTYPE_COL])
    obs[LABEL_COL] = _cat(C[LABEL_COL])
    obs[CLONAL_FEATURE_COL] = C[CLONAL_FEATURE_COL].to_numpy(dtype=np.float32)
    obs["Dataset"] = _cat(["example"] * len(C))
    # NOT part of the contract: kept so a reader can check the pipeline's
    # calls against the state each cell was drawn from.
    obs["true_state_synthetic"] = _cat(C.state)

    X = build_matrix(C, genes, rng)
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=_obj_index(genes)))


def describe(adata: ad.AnnData, path: Path) -> None:
    o = adata.obs
    X = adata.X
    nz = X.data[X.data > 0]
    cd8 = o[SUBSET_COL].astype(str).eq(SUBSET_VALUE)
    per_sample = cd8.groupby(o.Sample, observed=True).sum()
    ct = o[CLONOTYPE_COL]
    sizes = ct.dropna().astype(str).value_counts()
    lab = o[LABEL_COL].astype(str)

    print(f"\n{'=' * 74}\n{path.name}")
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes  "
          f"({'csr' if sparse.isspmatrix_csr(X) else type(X).__name__}, {X.dtype})")
    print(f"  {nz.size / X.shape[0] / X.shape[1]:.1%} dense, "
          f"{nz.size / X.shape[0]:.0f} expressed genes per cell "
          f"(UCell maxRank is 1500), max {nz.max():.2f}, "
          f"{np.mean(np.isclose(nz, np.round(nz))):.1%} integral")
    print(f"  panel genes {sum(g in adata.var_names for g in GENE_PANEL)}/11, "
          f"activation genes "
          f"{sum(g in adata.var_names for g in ACTIVATION_GENES)}/12")
    print(f"  {o.Sample.nunique()} samples, {o.Patient.nunique()} patients, "
          f"{o.Tissue.value_counts().to_dict()}")
    print(f"  CD8: {int(cd8.sum()):,} cells "
          f"({cd8.mean():.1%}); per sample min {int(per_sample.min())}, "
          f"median {int(per_sample.median())} (plots_composition needs >= 20)")
    print(f"  cell types: {o.Celltype.nunique()} "
          f"({', '.join(map(str, o.Celltype.value_counts().head(5).index))}, ...)")
    print(f"  clonotypes: {sizes.size:,} over {int(ct.notna().sum()):,} CD8 "
          f"cells; {(sizes == 1).mean():.1%} singletons; largest "
          f"{int(sizes.max())}")
    print(f"  CD8 cells with no TCR: "
          f"{int(cd8.sum() - ct.notna().sum()):,} -- each becomes a one-cell "
          f"clonotype")
    print(f"  training labels: TR={int((lab == 'TR').sum()):,} "
          f"NTR={int((lab == 'NTR').sum()):,} unlabelled={int((lab == '-').sum()):,} "
          f"over {int(ct[lab.isin(['TR','NTR'])].nunique())} clonotypes")
    print(f"  size on disk: {path.stat().st_size / 1e6:.1f} MB")
    print(f"  wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Write a synthetic dataset that exercises every pipeline "
                    "stage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--out-dir", default=str(here / "final_dataset"),
                    help="a <out-dir>/example/example_allcells_final.h5ad is "
                         "written, the layout plotting_results.py expects")
    ap.add_argument("--n-samples", type=int, default=14,
                    help="composition bins samples 8 ways, so keep this >= 12")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir) / "example"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "example_allcells_final.h5ad"

    adata = build(args.n_samples, args.seed)
    adata.write_h5ad(path, compression="gzip")
    describe(adata, path)
    print("\nNext: python examples/run_example.py")


if __name__ == "__main__":
    main()
