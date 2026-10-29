"""
inference.py

Applies a saved production model bundle to a new, unlabeled AnnData and
classifies each cell as "Reactive" or "Bystander".

WHICH FEATURES ARE USED IS READ OFF THE BUNDLE, not chosen here. A bundle
whose feature_cols include 'clone_size_norm' (the 12-feature panel) gets that
feature built from the raw clonotype assignment; an 11-gene bundle is handed
gene expression only and never sees a clonal column.

THE SHIPPED MODEL is results/production_final/elasticnet_lr_production_11gene
.joblib -- elastic net, 11 genes, fit on all 9 PDAC patients. The 12-feature
models were retired: seven of this project's eight datasets have no TCR, so
the feature cannot be computed for them, and at clonotype level it buys
nothing even where it can (pooled AUC 0.783 with it, 0.814 without).

That distinction matters: the 12-feature Random Forest puts 41.9% of its Gini
importance on clone_size_norm, and five of this project's six external
datasets have no TCR/VDJ data at all. Imputing a constant 0.0 there does not
merely add noise -- every tree routes every cell down its "average clone size"
branch, so the scores collapse toward one point. For data without TCR, use an
11-gene bundle, which the ablation shows costs nothing at clonotype level
(RF macro 0.811 -> 0.816). --no_clonal_expansion against a 12-feature bundle
is therefore an error now, not a warning; --force-impute-clonal overrides it
if you really want to reproduce the old behaviour.

Required input (AnnData):
  - .var_names must contain all 11 modified11genes panel genes, log-normalized
    on the same scale as training (normalize_total + log1p, no extra scaling).
    Extra genes beyond the panel are allowed -- they are ignored for scoring,
    not deleted from the data you get back.
  - .obs must have a patient-ID column (name given via --patient-col, default
    "orig.ident" -- this is the real column name in this project's own raw
    data, e.g. GSE176078 BRCA's metadata.csv).
  - .obs should have a column named EXACTLY "clonotype_id" holding each
    cell's RAW clonotype assignment (whatever your TCR/VDJ pipeline calls
    each clone -- a string or category, e.g. "clonotype3"; NaN for a cell
    with no recovered TCR). This is the SAME raw shape this project's own
    training data uses (see NEW_MODEL_ANALYSIS/1_preprocessing.py's
    add_clonal_expansion_features -- clonotype_id in, clone size derived by
    counting). You do NOT compute clone size, log1p, or any z-score
    yourself -- this script does all of that from the raw clonotype
    assignment alone. If your data has no TCR/VDJ information at all
    (no such column exists), the script raises an error by default -- pass
    --no_clonal_expansion to proceed anyway (clone_size_norm is then
    imputed to 0.0 for every cell; predictions will be less reliable, since
    this feature ranked as the single most important one in this project's
    earlier SHAP analysis).

Example minimal input (illustrative -- not executed by this script):

    import anndata as ad, numpy as np, pandas as pd

    genes = ["GAPDH", "CD74", "NKG7", "DUSP4", "GZMH", "GZMK",
             "CD27", "IL7R", "CXCL13", "ITGAE", "LAYN"]
    X = np.random.lognormal(mean=0.5, sigma=1.0, size=(6, len(genes)))  # log-normalized expression

    obs = pd.DataFrame({
        "orig.ident":   ["P1", "P1", "P1", "P2", "P2", "P2"],            # patient ID (--patient-col)
        "clonotype_id": ["ctA", "ctA", "ctB", "ctC", "ctC", "ctC"],      # RAW clonotype per cell
    }, index=[f"cell{i}" for i in range(6)])
    # -- that's it. This script derives clone size itself (P1/ctA has 2 cells,
    # P1/ctB has 1, P2/ctC has 3), then log1p + within-patient z-score --
    # you never hand it a pre-computed size or a z-score.

    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    adata.write_h5ad("example_input.h5ad")

CD8 T CELLS ONLY: by default only cells with Cell_subtype == "CD8 T cell" (the
harmonised label qc_final.py writes into every final_dataset file) are read and
scored; every other cell type is never touched (--subset-col / --subset-value,
or --no-subset for an input that is already CD8-only). The CD8 rows and the 11
panel genes are read straight from the .h5ad on disk, so all-cell files that do
not fit in memory (e.g. colorectal, ~340k cells) still work. The Fisher-Jenks
threshold is fitted per input file, on that dataset's CD8 cells.

CLI usage (one or more inputs; each is scored and thresholded on its own):
    python inference.py \\
        --input final_dataset/hcc_sharma/hcc_sharma_allcells_final.h5ad \\
                final_dataset/breast_wu/breast_wu_allcells_final.h5ad \\
        --model-path results/production/random_forest_production.joblib \\
        --output-dir inference_results --no_clonal_expansion
    options: --patient-col Patient (default)   --write-cd8-h5ad   --write-back
             --clonotype-csv final_dataset/pancancer_zheng/pancancer_zheng_clonotypes.csv
                 (cell_id, clonotype_id table for an .h5ad without a clonotype_id column)
    single-input legacy form still works:
    python inference.py --input example_input.h5ad --model-path model.joblib \\
        --patient-col orig.ident --output example_scored.h5ad

What it does, in order:
  1. Validates the input (see validate_* / build_clonal_feature below) --
     every failure raises InferenceInputError with the EXACT problem and
     what to do about it, not a generic message.
  2. Builds clone_size_norm from the raw 'clonotype_id' column: counts cells
     per (patient, clonotype) to get clone size, then log1p, then a
     within-patient z-score (same recipe as
     NEW_MODEL_ANALYSIS/1_preprocessing.py's add_clonal_expansion_features --
     except grouped explicitly by (patient, clonotype) rather than assuming
     the clonotype label is already patient-prefixed, so it's safe even if
     two different patients happen to reuse the same clonotype label).
  3. Scores every cell with the bundle handed to --model-path -> P_TR.
     The shipped bundle is the 11-gene elastic net
     (results/production_final/elasticnet_lr_production_11gene.joblib).
  4. Finds a Fisher-Jenks threshold on THIS dataset's own P_TR distribution
     (same convention as NEW_MODEL_ANALYSIS/testing_new_datasets.py --
     external/unlabeled data doesn't share PDAC training's calibration, so a
     fixed 0.5 cutoff isn't assumed to transfer). Falls back to fixed 0.5,
     with a loud warning, if FJ degenerates to a 0%/100% split.
  5. Labels every cell "Reactive"/"Bystander" at that threshold and returns
     both the label and the raw P_TR score, added to adata.obs.

Output (per input, in --output-dir; default: next to the input):
  <stem>_scored.csv               one row per scored CD8 cell: cell_id, patient, P_TR,
                                  reactivity_call, clone_size_norm (+ Dataset, Sample,
                                  Tissue, Treatment when present)
  <stem>_inference_summary.csv    threshold, counts, per-patient reactive fraction
  <stem>_cd8_scored.h5ad          (--write-cd8-h5ad) the CD8 cells with ALL genes,
                                  counts layer and the scores -- input for the
                                  activation-scoring scripts
  --write-back                    also adds P_TR / reactivity_call / clone_size_norm to
                                  the input file's .obs (NaN / "NA" for non-CD8 cells)

Requires: anndata, scikit-learn, pandas, numpy, joblib, jenkspy, scipy
"""

import sys
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import anndata as ad
import joblib
import jenkspy
from scipy import sparse
# anndata moved these from .experimental to .io in 0.11; this project runs
# against both, so import from whichever this environment provides.
try:
    from anndata.io import read_elem, write_elem
except ImportError:                      # anndata < 0.11
    from anndata.experimental import read_elem, write_elem

CLONOTYPE_COL = "clonotype_id"   # exact required raw-input column name in adata.obs (NOT a clone size)

# The two constants this script used to import from training.py, spelled out
# here so inference.py has no dependency on the model-building code: training
# is a one-time step (training.py / production_model.py, run via run_model_training.py), while this
# script runs on every new dataset.
#
# These MUST match what the production model was fitted with -- the panel is
# the feature order the saved joblib expects, so changing either silently
# produces wrong predictions rather than an error. Verified against
# training.py (GENE_PANEL, CLONAL_FEATURE_COL).
#
# identification_modified11genes = IDENTIFICATION_GENES_TOP8 + CXCL13 + ITGAE + LAYN
# (NEW_MODEL_ANALYSIS/model_config.py, IDENTIFICATION_GENES_MODIFIED11).
IDENTIFICATION_GENES_TOP8 = ["GAPDH", "CD74", "NKG7", "DUSP4", "GZMH", "GZMK", "CD27", "IL7R"]
GENE_PANEL = IDENTIFICATION_GENES_TOP8 + ["CXCL13", "ITGAE", "LAYN"]

CLONAL_FEATURE_COL = "clone_size_norm"   # within-patient z-score of log1p(clone_size)


class InferenceInputError(Exception):
    """Any problem with user-supplied input data. Caught in main() and
    printed as a clean, actionable message -- no Python traceback noise
    for something that's a data problem, not a code bug."""


# =============================================================================
# 1. Structural checks
# =============================================================================
def check_non_empty(adata: ad.AnnData):
    if adata.n_obs == 0:
        raise InferenceInputError("Input AnnData has 0 cells -- nothing to score.")


def check_obs_names_unique(adata: ad.AnnData):
    dup_mask = adata.obs_names.duplicated()
    if dup_mask.any():
        dups = adata.obs_names[dup_mask].unique().tolist()
        raise InferenceInputError(
            f"adata.obs_names has {dup_mask.sum()} duplicate cell ID(s), e.g. {dups[:5]}. "
            f"Cell IDs (adata.obs_names) must be unique."
        )


def validate_patient_col(adata: ad.AnnData, patient_col: str):
    if patient_col not in adata.obs.columns:
        raise InferenceInputError(
            f"Patient-ID column '{patient_col}' not found in adata.obs. "
            f"Available obs columns: {list(adata.obs.columns)}. "
            f"Pass the correct column name via --patient-col."
        )
    n_missing = adata.obs[patient_col].isna().sum()
    if n_missing:
        raise InferenceInputError(
            f"{n_missing} of {adata.n_obs} cells have a missing/NaN value in the patient-ID "
            f"column '{patient_col}'. Per-patient clonal-expansion normalization needs a valid "
            f"patient assignment for every cell -- fix or remove these cells before scoring."
        )


# =============================================================================
# 2. Gene panel validation
# =============================================================================
def validate_genes(adata: ad.AnnData) -> list:
    panel = GENE_PANEL
    missing = [g for g in panel if g not in adata.var_names]
    if missing:
        present = [g for g in panel if g in adata.var_names]
        raise InferenceInputError(
            f"Input is missing {len(missing)} of the {len(panel)} required modified11genes panel "
            f"genes: {missing}. Found {len(present)}/{len(panel)} present: {present}. All 11 genes "
            f"must be present (log-normalized) in adata.var_names -- there is no reliable way to "
            f"impute a missing gene."
        )

    extra = [g for g in adata.var_names if g not in panel]
    if extra:
        print(f"NOTE: input has {adata.n_vars} genes; only the {len(panel)} modified11genes panel "
              f"genes are used for scoring: {panel}. All other genes ({len(extra)}) are being "
              f"dropped -- ignored for prediction, not deleted from the AnnData you get back.")
    return panel


def check_expression_scale(X: np.ndarray):
    """Heuristic, NON-FATAL sanity check: raw UMI/read counts (rather than
    log-normalized expression) look like mostly-integer values with a large
    max. This can't be proven from the data alone, so it only warns."""
    vals = np.asarray(X).ravel()
    nonzero = vals[vals > 0]
    if nonzero.size == 0:
        return
    frac_integer = float(np.mean(np.isclose(nonzero, np.round(nonzero))))
    if frac_integer > 0.95 and nonzero.max() > 20:
        print(f"WARNING: the panel-gene expression values look like raw (non-log-normalized) counts "
              f"-- {frac_integer:.0%} of nonzero values are integers and the max value is "
              f"{nonzero.max():.1f}. The production model was trained on log-normalized expression "
              f"(normalize_total + log1p); scoring raw counts directly will likely give unreliable "
              f"predictions. This is a heuristic check, not a hard stop -- proceeding anyway.")


# =============================================================================
# 3. Clonal-expansion feature construction
# =============================================================================
def build_clonal_feature(adata: ad.AnnData, patient_col: str, allow_missing_clonal: bool) -> pd.Series:
    """Builds clone_size_norm from a RAW per-cell clonotype assignment --
    the caller provides only 'clonotype_id' (patient ID + which clonotype
    each cell belongs to, NaN if no TCR was recovered for that cell); this
    function does everything else: count cells per (patient, clonotype) to
    get clone size, log1p it, then a within-patient z-score. Same recipe as
    NEW_MODEL_ANALYSIS/1_preprocessing.py's add_clonal_expansion_features(),
    except grouped explicitly by (patient, clonotype) instead of assuming
    the clonotype label is already patient-prefixed the way this project's
    own training data's clonotype_id happens to be -- safe even if two
    different patients coincidentally reuse the same clonotype label.

    Extends the zero-variance guard to ALSO cover a patient with exactly
    one recovered clonotype (pandas' ddof=1 std is NaN there, not 0 -- both
    cases mean 'no within-patient contrast to standardize against')."""
    obs = adata.obs

    if CLONOTYPE_COL not in obs.columns:
        if not allow_missing_clonal:
            raise InferenceInputError(
                f"'{CLONOTYPE_COL}' column not found in adata.obs. The production model requires "
                f"a per-cell RAW clonotype assignment (whatever your TCR/VDJ pipeline calls each "
                f"clone, e.g. 'clonotype3'; NaN where no TCR was recovered) in a column named "
                f"exactly '{CLONOTYPE_COL}'. You do NOT need to compute clone size or any z-score "
                f"yourself -- this script derives clone_size_norm from the raw clonotype assignment "
                f"alone. Found obs columns: {list(obs.columns)}.\n"
                f"To proceed WITHOUT this feature, rerun with --no_clonal_expansion (clone_size_norm "
                f"will be imputed to 0.0 for every cell -- note this was the single most important "
                f"feature in this project's earlier SHAP analysis, so predictions will be less "
                f"reliable without it)."
            )
        print(f"WARNING: '{CLONOTYPE_COL}' not found in adata.obs and --no_clonal_expansion was "
              f"passed -- imputing clone_size_norm=0.0 (cohort-average expansion) for all "
              f"{adata.n_obs} cells. Predictions will not use any clonal-expansion signal.")
        return pd.Series(0.0, index=obs.index)

    clonotype = obs[CLONOTYPE_COL]
    has_tcr = clonotype.notna()
    n_no_tcr = int((~has_tcr).sum())
    if n_no_tcr:
        print(f"NOTE: {n_no_tcr} of {adata.n_obs} cells have no recovered clonotype (NaN in "
              f"'{CLONOTYPE_COL}') -- clone size is unknown for these; imputed to "
              f"clone_size_norm=0.0 after normalization.")

    # clone size = number of cells sharing the same (patient, clonotype) pair
    # -- grouped jointly so two different patients reusing the same
    # clonotype label (e.g. both calling their biggest clone "clonotype1")
    # don't get pooled together
    clone_size = pd.Series(np.nan, index=obs.index)
    key_df = pd.DataFrame({"patient": obs[patient_col], "clonotype": clonotype})[has_tcr]
    clone_size.loc[has_tcr] = key_df.groupby(["patient", "clonotype"], observed=True)["clonotype"] \
        .transform("size").values

    log1p = np.log1p(clone_size)
    grp = log1p.groupby(obs[patient_col], observed=True)
    mean = grp.transform("mean")
    std = grp.transform("std")
    # std is NaN for a patient with exactly 1 recovered clonotype (ddof=1),
    # and 0 for a patient with >=2 recovered clonotypes that are all the
    # same size -- both mean "no within-patient contrast available", so
    # both get clone_size_norm=0.0
    degenerate = std.isna() | (std == 0)
    norm = (log1p - mean) / std
    n_degenerate = int((degenerate & log1p.notna()).sum())
    if n_degenerate:
        print(f"NOTE: {n_degenerate} cell(s) belong to a patient with no within-patient clonal-size "
              f"variation (a single recovered clonotype, or every recovered clone tied at the same "
              f"size) -- clone_size_norm set to 0.0 for these cells.")
    norm[degenerate & log1p.notna()] = 0.0
    norm = norm.fillna(0.0)  # no recovered TCR -> cohort-average expansion
    return norm


# =============================================================================
# 4. Scoring
# =============================================================================
def build_feature_matrix(adata: ad.AnnData, panel: list, patient_col: str,
                          allow_missing_clonal: bool,
                          need_clonal: bool = True) -> tuple:
    """Returns (X, clone_norm). X carries the clonal column only when
    need_clonal -- i.e. only when the bundle was trained with it.

    clone_norm is returned either way: when the input has clonotype data it is
    a real within-patient z-score and worth keeping in the output CSV as a
    diagnostic (it is how you check clonal coverage per dataset), and when the
    input has none it is all-NaN. An 11-gene bundle therefore reports clonal
    coverage without that coverage touching its predictions."""
    Xraw = adata[:, panel].X
    if sparse.issparse(Xraw):
        Xraw = Xraw.toarray()
    X = pd.DataFrame(np.asarray(Xraw), index=adata.obs_names, columns=panel)
    check_expression_scale(X.values)

    if need_clonal:
        clone_norm = build_clonal_feature(adata, patient_col, allow_missing_clonal)
        X[CLONAL_FEATURE_COL] = clone_norm.values
        return X, clone_norm

    if CLONOTYPE_COL in adata.obs.columns:
        # Diagnostic only -- computed, reported, and deliberately NOT added to X.
        clone_norm = build_clonal_feature(adata, patient_col, allow_missing_clonal)
        print(f"NOTE: this bundle is gene-expression only, so clone_size_norm is reported as a "
              f"diagnostic but NOT used for scoring "
              f"({int(adata.obs[CLONOTYPE_COL].notna().sum()):,} of {adata.n_obs:,} cells have a "
              f"clonotype).")
    else:
        clone_norm = pd.Series(np.nan, index=adata.obs_names)
        print(f"NOTE: no '{CLONOTYPE_COL}' column, and this bundle does not need one "
              f"(gene-expression only) -- clone_size_norm reported as NaN.")
    return X, clone_norm


def score(adata: ad.AnnData, patient_col: str, model_path, allow_missing_clonal: bool = False,
          force_impute_clonal: bool = False):
    """Returns (p_tr, clone_norm, bundle). The bundle is loaded FIRST, because
    its feature_cols decide whether the clonal feature is built at all --
    see the module docstring. clone_norm comes back separately so callers can
    report it whether or not the model used it.

    model_path: a production .joblib (production_model.py for the 12-feature
    panel, production_models_11gene.py for the transferable 11-gene arms, or
    the published weights -- see README)."""
    check_non_empty(adata)
    check_obs_names_unique(adata)
    validate_patient_col(adata, patient_col)
    panel = validate_genes(adata)

    bundle = joblib.load(model_path)
    feature_cols = bundle["feature_cols"]
    need_clonal = CLONAL_FEATURE_COL in feature_cols
    arm = bundle.get("arm", "random_forest")
    print(f"Model: {arm}, {len(feature_cols)} features, "
          f"clonal feature {'USED' if need_clonal else 'not used'}")

    # The silent failure this guard exists to stop: a 12-feature model handed a
    # constant for the feature it leans on hardest. Refuse by default.
    if need_clonal and CLONOTYPE_COL not in adata.obs.columns and allow_missing_clonal \
            and not force_impute_clonal:
        raise InferenceInputError(
            f"this bundle was trained WITH '{CLONAL_FEATURE_COL}' "
            f"({len(feature_cols)} features) but the input has no '{CLONOTYPE_COL}' column, so "
            f"that feature would be imputed to a constant 0.0 for all {adata.n_obs:,} cells.\n"
            f"In the 12-feature Random Forest this feature carries 41.9% of the Gini importance, "
            f"so a constant does not degrade the model gracefully -- every tree routes every cell "
            f"down the same branch and the scores collapse toward one point.\n"
            f"Use an 11-gene bundle instead (results/production_11gene/<arm>_production_11gene.joblib, "
            f"built by production_models_11gene.py); the ablation shows it costs nothing at "
            f"clonotype level. To override anyway, pass --force-impute-clonal."
        )

    X, clone_norm = build_feature_matrix(adata, panel, patient_col, allow_missing_clonal,
                                         need_clonal=need_clonal)
    X = X[feature_cols]  # enforce exact training column order
    p_tr = bundle["model"].predict_proba(X)[:, 1]
    return p_tr, clone_norm, bundle


# =============================================================================
# 5. Fisher-Jenks thresholding -- same convention as
#    NEW_MODEL_ANALYSIS/testing_new_datasets.py's fj_threshold/fj_calls
# =============================================================================
def fj_threshold(scores) -> float:
    vals = pd.Series(scores).dropna().values
    return jenkspy.jenks_breaks(vals, n_classes=2)[1]


def fj_calls(p_tr: np.ndarray):
    s = pd.Series(p_tr)
    thresh = fj_threshold(s)
    frac_reactive = (s >= thresh).mean()
    if frac_reactive <= 0.0 or frac_reactive >= 1.0:
        print(f"WARNING: FJ threshold degenerate (threshold={thresh:.4f} calls "
              f"{frac_reactive:.0%} of cells Reactive) -- likely a large tied point-mass in the "
              f"score distribution. Falling back to fixed 0.5.")
        thresh = 0.5
    calls = pd.Series(np.where(s >= thresh, "Reactive", "Bystander"), index=s.index)
    return calls, thresh


# =============================================================================
# 6. Orchestration
# =============================================================================
def run_inference(adata: ad.AnnData, model_path, patient_col: str = "orig.ident",
                   allow_missing_clonal: bool = False, force_impute_clonal: bool = False):
    p_tr, clone_norm, bundle = score(adata, patient_col, model_path, allow_missing_clonal,
                                     force_impute_clonal)
    calls, threshold = fj_calls(p_tr)

    adata_out = adata.copy()
    adata_out.obs["P_TR"] = p_tr
    adata_out.obs["reactivity_call"] = calls.values
    adata_out.obs["clone_size_norm"] = clone_norm.values

    n_reactive = int((calls == "Reactive").sum())
    n_bystander = int((calls == "Bystander").sum())
    print(f"\nFJ threshold used: {threshold:.4f}")
    print(f"Classified {len(calls)} cells: {n_reactive} Reactive ({n_reactive / len(calls):.1%}), "
          f"{n_bystander} Bystander ({n_bystander / len(calls):.1%})")

    per_patient = (
        pd.DataFrame({patient_col: adata.obs[patient_col].values, "call": calls.values})
        .groupby(patient_col, observed=True)["call"].apply(lambda s: (s == "Reactive").mean())
        .rename("reactive_fraction")
    )
    print("\nPer-patient reactive fraction:")
    print(per_patient.round(3).to_string())

    summary = {"threshold": threshold, "n_reactive": n_reactive, "n_bystander": n_bystander,
               "per_patient_reactive_fraction": per_patient,
               "arm": bundle.get("arm", "random_forest"),
               "n_features": len(bundle["feature_cols"]),
               "used_clonal_feature": CLONAL_FEATURE_COL in bundle["feature_cols"]}
    return adata_out, summary


# =============================================================================
# 7. Memory-light loading: CD8 rows (and optionally only the panel genes)
#    read straight from the .h5ad, never the whole matrix
# =============================================================================
def _read_rows(g, rows, cols=None):
    """Rows (sorted int array) of an on-disk CSR group or dense dataset."""
    if isinstance(g, h5py.Dataset):
        m = g[rows, :] if len(rows) else np.zeros((0, g.shape[1]), g.dtype)
        m = m if cols is None else m[:, cols]
        return sparse.csr_matrix(m)
    enc = g.attrs.get("encoding-type", "")
    if enc == "csc_matrix":
        raise InferenceInputError("matrix stored as CSC; re-save the .h5ad with CSR .X")
    shape = tuple(int(v) for v in g.attrs["shape"])
    indptr = g["indptr"]
    out, B = [], 50_000
    for s0 in range(0, shape[0], B):
        e0 = min(s0 + B, shape[0])
        sel = rows[(rows >= s0) & (rows < e0)]
        if not len(sel):
            continue
        ip = indptr[s0:e0 + 1]
        lo, hi = int(ip[0]), int(ip[-1])
        blk = sparse.csr_matrix((g["data"][lo:hi], g["indices"][lo:hi], ip - lo), shape=(e0 - s0, shape[1]))
        blk = blk[sel - s0]
        out.append(blk if cols is None else blk[:, cols])
    ncol = shape[1] if cols is None else len(cols)
    return sparse.vstack(out, format="csr") if out else sparse.csr_matrix((0, ncol))


def load_input(path, subset_col, subset_value, all_genes=False):
    """AnnData of the selected (CD8) cells. all_genes=False reads only the
    panel genes (enough for scoring); True also reads every gene and the
    counts layer (for --write-cd8-h5ad)."""
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        if subset_col:
            if subset_col not in obs.columns:
                raise InferenceInputError(
                    f"'{subset_col}' not in .obs of {path} -- run qc_final.py first (it adds "
                    f"Cell_subtype), or pass --no-subset if the file is already CD8-only.")
            mask = obs[subset_col].astype(str).eq(subset_value).to_numpy()
            print(f"CD8 selection: {mask.sum():,} of {len(obs):,} cells have "
                  f"{subset_col} == '{subset_value}'")
        else:
            mask = np.ones(len(obs), bool)
        rows = np.flatnonzero(mask)
        if all_genes:
            cols, vnames = None, var.index
        else:
            pos = pd.Series(np.arange(len(var)), index=var.index.astype(str))
            present = [g for g in GENE_PANEL if g in pos.index]
            cols = pos[present].to_numpy() if present else np.array([], int)
            vnames = pd.Index(present)
        X = _read_rows(f["X"], rows, cols)
        layers = {}
        if all_genes and "layers" in f and "counts" in f["layers"]:
            layers["counts"] = _read_rows(f["layers"]["counts"], rows)
    a = ad.AnnData(X=X, obs=obs.iloc[rows].copy(),
                   var=var if all_genes else pd.DataFrame(index=vnames), layers=layers or None)
    return a, mask


def write_back(path, mask, adata_out):
    """Adds the scores to the input file's .obs (non-selected cells: NaN / 'NA')."""
    with h5py.File(path, "r+") as f:
        obs = read_elem(f["obs"])
        obs["P_TR"] = np.nan
        obs["clone_size_norm"] = np.nan
        obs["reactivity_call"] = "NA"
        obs.loc[mask, "P_TR"] = adata_out.obs["P_TR"].values
        obs.loc[mask, "clone_size_norm"] = adata_out.obs["clone_size_norm"].values
        obs.loc[mask, "reactivity_call"] = adata_out.obs["reactivity_call"].astype(str).values
        obs["reactivity_call"] = obs["reactivity_call"].astype("category")
        del f["obs"]
        write_elem(f, "obs", obs)
    print(f"Wrote P_TR / reactivity_call / clone_size_norm into {path} (.obs)")


# =============================================================================
# 8. CLI
# =============================================================================
LABEL_EXTRA = ["Dataset", "Sample", "Sample_original", "Tissue", "Treatment"]


def score_one(input_path, args, out_dir):
    print(f"\n==================== {input_path}")
    subset_col = None if args.no_subset else args.subset_col
    adata, mask = load_input(input_path, subset_col, args.subset_value, all_genes=args.write_cd8_h5ad)
    print(f"Loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes for scoring")
    if args.clonotype_csv:
        ct = pd.read_csv(args.clonotype_csv, dtype=str).set_index("cell_id")[CLONOTYPE_COL]
        adata.obs[CLONOTYPE_COL] = ct.reindex(adata.obs_names).values
        print(f"clonotypes from {args.clonotype_csv}: {adata.obs[CLONOTYPE_COL].notna().sum():,} of "
              f"{adata.n_obs:,} cells have one")
    adata_out, summary = run_inference(adata, model_path=args.model_path, patient_col=args.patient_col,
                                       allow_missing_clonal=args.no_clonal_expansion,
                                       force_impute_clonal=args.force_impute_clonal)
    stem = input_path.stem
    multi = len(args.input) > 1
    csv_path = (Path(args.output_csv) if (args.output_csv and not multi)
                else out_dir / f"{stem}_scored.csv")
    table = pd.DataFrame({
        "cell_id": adata_out.obs_names,
        "patient": adata_out.obs[args.patient_col].values,
        "P_TR": adata_out.obs["P_TR"].values,
        "reactivity_call": adata_out.obs["reactivity_call"].values,
        "clone_size_norm": adata_out.obs["clone_size_norm"].values,
    })
    for c in LABEL_EXTRA:
        if c in adata_out.obs.columns:
            table[c] = adata_out.obs[c].astype(str).values
    table.to_csv(csv_path, index=False)
    print(f"Saved per-cell scores: {csv_path}")

    pp = summary["per_patient_reactive_fraction"].rename("reactive_fraction").reset_index()
    pp.insert(0, "input", input_path.name)
    pp["fj_threshold"] = summary["threshold"]
    pp["n_scored_total"] = adata_out.n_obs
    pp["arm"] = summary["arm"]
    pp["n_features"] = summary["n_features"]
    pp["used_clonal_feature"] = summary["used_clonal_feature"]
    pp.to_csv(out_dir / f"{stem}_inference_summary.csv", index=False)

    if args.output and not multi:
        adata_out.write_h5ad(args.output)
        print(f"Saved scored AnnData: {args.output}")
    if args.write_cd8_h5ad:
        p = out_dir / f"{stem}_cd8_scored.h5ad"
        adata_out.write_h5ad(p, compression="gzip")
        print(f"Saved CD8 AnnData (all genes, counts layer, scores): {p}")
    if args.write_back:
        write_back(input_path, mask, adata_out)


def main():
    parser = argparse.ArgumentParser(
        description="Score CD8 T cells in one or more AnnData files with a saved production "
                    "model bundle and classify them as Reactive/Bystander. The bundle's own "
                    "feature_cols decide whether the clonal feature is used.",
        epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, nargs="+",
                        help="One or more .h5ad files (e.g. final_dataset/*/*_allcells_final.h5ad). "
                             "Each is scored and Fisher-Jenks-thresholded separately.")
    parser.add_argument("--model-path", required=True,
                        help="Production model .joblib (from run_model_training.py / production_model.py)")
    parser.add_argument("--output-dir", default=None,
                        help="Folder for the outputs (default: next to each input)")
    parser.add_argument("--patient-col", default="Patient",
                        help="obs column with patient ID (default: Patient, written by qc_final.py; "
                             "use orig.ident for older files)")
    parser.add_argument("--subset-col", default="Cell_subtype",
                        help="obs column used to select CD8 T cells (default: Cell_subtype)")
    parser.add_argument("--subset-value", default="CD8 T cell",
                        help="value of --subset-col that marks CD8 T cells (default: 'CD8 T cell')")
    parser.add_argument("--no-subset", action="store_true",
                        help="score every cell (only for inputs that are already CD8-only)")
    parser.add_argument("--no_clonal_expansion", action="store_true",
                        help="Proceed even if 'clonotype_id' is missing. Harmless for an 11-gene "
                             "bundle (which never uses the feature); an ERROR for a 12-feature "
                             "bundle unless --force-impute-clonal is also given")
    parser.add_argument("--force-impute-clonal", action="store_true",
                        help="Override the guard and impute clone_size_norm=0.0 into a bundle that "
                             "was trained with it. Not recommended -- see the module docstring")
    parser.add_argument("--clonotype-csv", default=None,
                        help="CSV with cell_id, clonotype_id (e.g. from add_pancancer_clonotypes.py); "
                             "used when the .h5ad itself has no clonotype_id column")
    parser.add_argument("--write-cd8-h5ad", action="store_true",
                        help="also write <stem>_cd8_scored.h5ad (CD8 cells, all genes, counts, scores)")
    parser.add_argument("--write-back", action="store_true",
                        help="also add the scores to the input file's .obs (modifies the input)")
    parser.add_argument("--output", default=None,
                        help="(single input only) path for a scored .h5ad of the selected cells")
    parser.add_argument("--output-csv", default=None,
                        help="(single input only) path for the per-cell CSV")
    args = parser.parse_args()

    paths = [Path(p) for p in args.input]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"ERROR: input file(s) not found: {missing}")
        sys.exit(1)
    if not Path(args.model_path).exists():
        print(f"ERROR: model not found: {args.model_path}")
        sys.exit(1)

    failed = []
    for p in paths:
        out_dir = Path(args.output_dir) if args.output_dir else p.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            score_one(p, args, out_dir)
        except InferenceInputError as e:
            print(f"\nERROR ({p.name}): {e}")
            failed.append(p.name)
    if failed:
        print(f"\nFinished with errors in: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
