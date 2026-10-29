"""
training.py

Self-contained Random Forest training pipeline for the "modified11genes"
identification panel (IDENTIFICATION_GENES_TOP8 + CXCL13, ITGAE, LAYN --
see NEW_MODEL_ANALYSIS/model_config.py's IDENTIFICATION_GENES_MODIFIED11),
trained on the PDAC CD8 T-cell patients
(final_dataset/pdac_training/pdac_training_cd8_final.h5ad).

Run all three training steps (this file, production_model.py,
plots_training.py) with one command via run_model_training.py.

CD8 T CELLS ONLY: if the input has a Cell_subtype column (added by
qc_final.py), only cells with Cell_subtype == "CD8 T cell" are used
(--subset-col / --subset-value). The PDAC deposit is CD8-only anyway.

Runs, in order:
  1. Patient-level Leave-One-Group-Out (LOGO) cross-validation, with an
     inner GridSearchCV per fold to tune Random Forest hyperparameters.
     Saves BOTH views of held-out performance, because which one is the
     honest summary depends on patient-to-patient cell-count imbalance:
       - macro  = mean of each patient's OWN AUC, unweighted -- a patient
                  with 500 held-out cells counts exactly as much as one
                  with 20,000.
       - pooled = one AUC computed from every held-out cell combined --
                  implicitly weighted by how many cells each patient has.
     Both are saved; plots_training.py renders both so this can be judged
     figure-by-figure rather than decided here.
  2. Seed-sensitivity testing: refits every fold at 5 different
     random_state values, hyperparameters held fixed at whatever LOGO-CV
     already picked for that fold -- isolates "does the model's own
     stochasticity (bootstrap sampling, random feature subsets per split)
     move the result" from "did we get a lucky/unlucky train/test split."

Deliberately NOT included:
  - SHAP. That was scoped to an earlier, much larger gene-panel/3-model
    comparison and is out of scope for this single-panel, single-model
    pipeline.
  - Any plotting. See plots_training.py, which reads everything this
    script saves under RESULTS_DIR and turns it into figures. Keeping
    computation and plotting in separate scripts means the figures can be
    restyled without rerunning cross-validation.
  - The final "fit on all 9 patients, save the deployable model" step.
    See production_model.py -- deliberately a separate script, meant to
    be run only after this one's cross-validated results look acceptable.

Output (all under manuscript/results/):
  logo_cv_metrics.csv                one row per held-out patient: auc, accuracy, n_train, n_test, best_params
  oof_predictions.csv                one row per labeled cell: pooled out-of-fold P_TR, y_true, held_out_patient
  seed_sensitivity_per_patient.csv   one row per (patient, seed): that patient's fold AUC at that seed
  seed_sensitivity_pooled.csv        one row per seed: AUC from all patients' predictions pooled at that seed
  feature_cols.json                  the exact feature order used (11 genes + clone_size_norm)
  fold_models/fold_<patient>.joblib  per-fold fitted model + train/test data, for reproducibility / reuse

Requires: anndata, scikit-learn, pandas, numpy, joblib
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import joblib
from scipy import sparse

from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

# =============================================================================
# 0. Config -- IN_H5AD/RESULTS_DIR below are placeholder defaults, always
#    overridden by --input-h5ad/--results-dir when run from the CLI (see
#    main()). Everything else you'd plausibly want to change lives here too.
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
IN_H5AD = None
RESULTS_DIR = None
FOLD_MODELS_DIR = None

LABEL_COL = "Reactivity (n=118)"       # TR / NTR / "-" (unlabeled); see NEW_MODEL_ANALYSIS/model_config.py
# n=118 is Meng et al.'s own primary analysis (their Fig. 6) and the set
# predicTCR evaluate on: 63 strongly-reactive TR + 55 NTR clonotypes. It
# excludes the 31 weakly-reactive clonotypes (409 cells) that "Reactivity
# (n=149)" labels as TR -- Meng exclude them from Fig. 6 as "less likely to
# play a substantial role in the context of immunotherapeutic strategies",
# and report that their own signature scores them as NTR. Switching to n=118
# raises clonotype-level macro AUC from 0.747 to 0.811.
PATIENT_COL = "orig.ident"
SUBSET_COL = "Cell_subtype"             # CD8-only filter (skipped if the column is absent)
SUBSET_VALUE = "CD8 T cell"
# Patients left out of LOGO cross-validation ENTIRELY (never held out, never
# used to train a fold). Normally empty.
#
# Two patients are single-class under n=118 -- TIPC249 (242 TR, 0 NTR) and
# TIPC418 (0 TR, 135 NTR) -- so a per-patient AUC is undefined for them. They
# are NOT excluded: being useless as a TEST fold does not make a patient
# useless as TRAINING data, and dropping them would discard 377 labelled cells
# (9.4%) from every fold. Instead run_logo_cv holds out all 9 patients in turn
# and records auc = NaN for those two. Consequences:
#   - macro AUC  = unweighted mean over the 7 patients that have an AUC
#   - pooled AUC = one ROC over all 9 patients' held-out cells (118 clonotypes),
#                  which is what makes it comparable to predicTCR's 0.88
# The production model (production_model.py) uses every patient regardless.
CV_EXCLUDE_PATIENTS = []
CLONAL_FEATURE_COL = "clone_size_norm"  # within-patient z-score of log1p(clone_size);
                                         # added by NEW_MODEL_ANALYSIS/1_preprocessing.py's
                                         # add_clonal_expansion_features(). Must already be in adata.obs.

# identification_modified11genes = IDENTIFICATION_GENES_TOP8 + CXCL13 + ITGAE + LAYN
# (NEW_MODEL_ANALYSIS/model_config.py, IDENTIFICATION_GENES_MODIFIED11). Kept spelled out here
# rather than imported so this script has no dependency on NEW_MODEL_ANALYSIS/ to run.
IDENTIFICATION_GENES_TOP8 = ["GAPDH", "CD74", "NKG7", "DUSP4", "GZMH", "GZMK", "CD27", "IL7R"]
GENE_PANEL = IDENTIFICATION_GENES_TOP8 + ["CXCL13", "ITGAE", "LAYN"]

RANDOM_STATE = 0                 # default seed, used for the base estimator handed to GridSearchCV
SEEDS_FOR_SENSITIVITY = [0, 1, 2, 3, 4]

# Random Forest hyperparameter grid + fixed settings -- identical to the
# random_forest entry in NEW_MODEL_ANALYSIS/model_config.py's get_models(),
# so results here are comparable to the earlier multi-model pipeline.
RF_PARAM_GRID = {
    "n_estimators": [300, 500],
    "max_depth": [3, 4, 6],
}
RF_FIXED_PARAMS = dict(max_features="sqrt", class_weight="balanced", min_samples_leaf=20)


def make_rf(random_state=RANDOM_STATE, **override_params):
    """Build a RandomForestClassifier with this project's fixed settings,
    optionally overriding/adding params (e.g. the grid's n_estimators/max_depth,
    or a different random_state for seed-sensitivity refits)."""
    params = {**RF_FIXED_PARAMS, "random_state": random_state}
    params.update(override_params)
    return RandomForestClassifier(**params)


# =============================================================================
# 1. Dataset construction
# =============================================================================
def build_dataset(adata: ad.AnnData):
    """Restrict to functionally-labeled cells (Reactivity in {TR, NTR}) and
    build X (11-gene panel + clonal-expansion feature), y (TR=1, NTR=0),
    groups (patient). Missing panel genes or a missing clonal-feature column
    raise immediately rather than silently dropping/imputing -- this is a
    small, final, curated panel, not an exploratory candidate list."""
    obs = adata.obs
    for col in (LABEL_COL, PATIENT_COL):
        if col not in obs.columns:
            raise ValueError(f"column '{col}' not found in adata.obs (pass --label-col / "
                             f"--patient-col). Available: {list(obs.columns)}")
    if SUBSET_COL and SUBSET_COL in obs.columns:
        cd8 = obs[SUBSET_COL].astype(str).eq(SUBSET_VALUE)
        print(f"CD8 filter: {cd8.sum()} / {adata.n_obs} cells have {SUBSET_COL} == '{SUBSET_VALUE}'")
    else:
        cd8 = pd.Series(True, index=obs.index)
        print(f"CD8 filter: no '{SUBSET_COL}' column -- input assumed to be CD8 T cells only")
    labeled_mask = obs[LABEL_COL].astype(str).isin(["TR", "NTR"]) & cd8
    print(f"Labeled cells: {labeled_mask.sum()} / {adata.n_obs} "
          f"(TR={(obs[LABEL_COL] == 'TR').sum()}, NTR={(obs[LABEL_COL] == 'NTR').sum()})")

    missing_genes = [g for g in GENE_PANEL if g not in adata.var_names]
    if missing_genes:
        raise ValueError(
            f"{len(missing_genes)} of the {len(GENE_PANEL)} modified11genes panel genes "
            f"not found in adata.var_names: {missing_genes}"
        )
    if CLONAL_FEATURE_COL and CLONAL_FEATURE_COL not in obs.columns:
        raise ValueError(
            f"'{CLONAL_FEATURE_COL}' not found in adata.obs -- rerun "
            f"NEW_MODEL_ANALYSIS/1_preprocessing.py's add_clonal_expansion_features() first."
        )

    sub = adata[labeled_mask.values, GENE_PANEL].copy()
    Xm = sub.X.toarray() if sparse.issparse(sub.X) else np.asarray(sub.X)
    X = pd.DataFrame(Xm, index=sub.obs_names, columns=GENE_PANEL)
    feature_cols = list(GENE_PANEL)
    if CLONAL_FEATURE_COL:          # None / "" -> gene expression only
        X[CLONAL_FEATURE_COL] = sub.obs[CLONAL_FEATURE_COL].values
        feature_cols.append(CLONAL_FEATURE_COL)
    y = (sub.obs[LABEL_COL].astype(str) == "TR").astype(int)
    groups = sub.obs[PATIENT_COL].astype(str).values

    print(f"Using {len(feature_cols)} features: {feature_cols}")
    return X, y, groups, feature_cols


def valid_logo_splits(X, y, groups):
    """LeaveOneGroupOut splits, filtered to drop any split whose TEST fold
    has only one class present (e.g. a patient with zero NTR cells --
    roc_auc_score is undefined there).

    This matters more than it looks: GridSearchCV averages per-fold scores
    with a plain mean (not nanmean). A single NaN-scoring fold poisons every
    candidate's mean score identically -- at which point GridSearchCV can't
    tell candidates apart and silently falls back to the first grid entry
    every time. Filtering single-class folds out before they ever reach
    GridSearchCV's cv= argument fixes this at the source."""
    splits = []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        if np.unique(np.asarray(y)[test_idx]).size == 2:
            splits.append((train_idx, test_idx))
    return splits


# =============================================================================
# 2. Patient-level LOGO cross-validation
# =============================================================================
def run_logo_cv(X, y, groups, feature_cols):
    """For each of the 9 patients, hold them out entirely, tune Random
    Forest hyperparameters via an inner LOGO-CV on the remaining patients,
    fit on those remaining patients, and score on the held-out one.

    Returns:
      metrics_df -- one row per held-out patient (the "macro" view: every
                    patient counts equally regardless of cell count).
      oof_df     -- one row per labeled cell, with its out-of-fold P_TR
                    (the "pooled" view: naturally weighted toward
                    high-cell-count patients, since they contribute more rows).
    """
    logo = LeaveOneGroupOut()
    fold_records = []
    oof_records = []
    FOLD_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        held_out_patient = np.unique(groups[test_idx])[0]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # A single-class held-out patient (TIPC249: all TR; TIPC418 under
        # n=118: all NTR) has no defined AUC, but the fold is still trained and
        # its predictions still count toward the pooled metric. Only the
        # per-patient AUC is NaN.
        single_class = y_test.nunique() < 2

        inner_splits = valid_logo_splits(X_train, y_train.values, groups[train_idx])
        gs = GridSearchCV(make_rf(), RF_PARAM_GRID, cv=inner_splits, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train, y_train)
        best_model = gs.best_estimator_

        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        y_pred = best_model.predict(X_test)
        auc_p = np.nan if single_class else roc_auc_score(y_test, y_pred_proba)
        acc_p = accuracy_score(y_test, y_pred)
        auc_str = "n/a (single class)" if single_class else f"{auc_p:.3f}"
        print(f"  fold {fold_i} [{held_out_patient}]: AUC={auc_str} acc={acc_p:.3f} "
              f"n_test={len(y_test)} params={gs.best_params_}")

        fold_records.append({
            "held_out_patient": held_out_patient, "fold": fold_i,
            "auc": auc_p, "accuracy": acc_p,
            "n_train": len(y_train), "n_test": len(y_test),
            "best_params": json.dumps(gs.best_params_),
        })
        for cell_id, p_tr, y_true in zip(X_test.index, y_pred_proba, y_test.values):
            oof_records.append({
                "cell_id": cell_id, "held_out_patient": held_out_patient,
                "P_TR": p_tr, "y_true": y_true,
            })

        joblib.dump(
            {
                "model": best_model, "feature_cols": feature_cols,
                "held_out_patient": held_out_patient, "best_params": gs.best_params_,
                "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
            },
            FOLD_MODELS_DIR / f"fold_{held_out_patient}.joblib",
        )

    metrics_df = pd.DataFrame(fold_records)
    oof_df = pd.DataFrame(oof_records)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(RESULTS_DIR / "logo_cv_metrics.csv", index=False)
    oof_df.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)

    macro_auc = metrics_df["auc"].mean()          # skips NaN (single-class patients)
    n_scored = int(metrics_df["auc"].notna().sum())
    n_nan = len(metrics_df) - n_scored
    pooled_auc = roc_auc_score(oof_df["y_true"], oof_df["P_TR"])
    print(f"\nMacro AUC  (mean of {n_scored} per-patient AUCs, unweighted): {macro_auc:.4f}")
    if n_nan:
        skipped = sorted(metrics_df.loc[metrics_df["auc"].isna(), "held_out_patient"])
        print(f"           {n_nan} patient(s) single-class, no per-patient AUC: {', '.join(skipped)}")
        print(f"           (their held-out cells still count toward the pooled AUC)")
    print(f"Pooled AUC (all {len(oof_df)} held-out cells, {len(metrics_df)} patients):  {pooled_auc:.4f}")

    return metrics_df, oof_df


# =============================================================================
# 3. Seed sensitivity -- same folds and hyperparameters as run_logo_cv;
#    only the model's own random_state varies, to separate "did we get
#    lucky/unlucky with algorithmic randomness" from genuine
#    between-patient variability (already visible in metrics_df).
# =============================================================================
def run_seed_sensitivity(X, y, groups, metrics_df):
    """Refits every valid LOGO-CV fold at each of SEEDS_FOR_SENSITIVITY,
    reusing the hyperparameters already chosen for that fold in
    run_logo_cv (no re-tuning here -- this isolates fit stochasticity from
    hyperparameter search). Saves both the per-patient breakdown and the
    pooled-per-seed AUC, same macro/pooled split as run_logo_cv."""
    params_by_patient = {
        row["held_out_patient"]: json.loads(row["best_params"])
        for _, row in metrics_df.iterrows()
    }
    logo = LeaveOneGroupOut()
    per_patient_records = []
    pooled_records = []

    for seed in SEEDS_FOR_SENSITIVITY:
        oof = pd.Series(index=X.index, dtype=float)
        for train_idx, test_idx in logo.split(X, y, groups):
            held_out_patient = np.unique(groups[test_idx])[0]
            if held_out_patient not in params_by_patient:
                continue  # excluded single-class patient, same as run_logo_cv
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = make_rf(random_state=seed, **params_by_patient[held_out_patient])
            model.fit(X_train, y_train)
            preds = model.predict_proba(X_test)[:, 1]
            oof.loc[X_test.index] = preds

            per_patient_records.append({
                "held_out_patient": held_out_patient, "seed": seed,
                "auc": np.nan if y_test.nunique() < 2 else roc_auc_score(y_test, preds),
            })

        oof = oof.dropna()
        y_true = y.reindex(oof.index)
        pooled_auc = roc_auc_score(y_true, oof.values)
        pooled_records.append({"seed": seed, "pooled_auc": pooled_auc})
        print(f"  seed {seed}: pooled AUC={pooled_auc:.4f}")

    per_patient_df = pd.DataFrame(per_patient_records)
    pooled_df = pd.DataFrame(pooled_records)
    per_patient_df.to_csv(RESULTS_DIR / "seed_sensitivity_per_patient.csv", index=False)
    pooled_df.to_csv(RESULTS_DIR / "seed_sensitivity_pooled.csv", index=False)

    macro_per_seed = per_patient_df.groupby("seed")["auc"].mean()
    print("\nMacro AUC per seed (mean of per-patient AUCs):")
    print(macro_per_seed.round(4).to_string())
    print(f"Macro AUC across seeds:  mean={macro_per_seed.mean():.4f} std={macro_per_seed.std():.4f}")
    print(f"Pooled AUC across seeds: mean={pooled_df['pooled_auc'].mean():.4f} "
          f"std={pooled_df['pooled_auc'].std():.4f}")

    return per_patient_df, pooled_df


# =============================================================================
# 4. Orchestration
# =============================================================================
def add_column_args(parser):
    """Column-name options shared with production_model.py."""
    parser.add_argument("--label-col", default=LABEL_COL,
                        help=f"obs column with TR / NTR labels (default: '{LABEL_COL}')")
    parser.add_argument("--patient-col", default=PATIENT_COL,
                        help=f"obs column with patient IDs, used for LOGO folds (default: '{PATIENT_COL}')")
    parser.add_argument("--clonal-col", default=CLONAL_FEATURE_COL,
                        help=f"obs column with the clonal-expansion feature (default: '{CLONAL_FEATURE_COL}')")
    parser.add_argument("--subset-col", default=SUBSET_COL,
                        help=f"obs column used to keep CD8 T cells only (default: '{SUBSET_COL}'; "
                             f"skipped if absent)")
    parser.add_argument("--subset-value", default=SUBSET_VALUE,
                        help=f"value of --subset-col to keep (default: '{SUBSET_VALUE}')")
    parser.add_argument("--cv-exclude-patients", default=",".join(CV_EXCLUDE_PATIENTS),
                        help="comma-separated patients left out of LOGO-CV entirely (default: "
                             f"{','.join(CV_EXCLUDE_PATIENTS)}; '' for none). The production "
                             "model always uses every patient.")


def apply_column_args(args):
    global LABEL_COL, PATIENT_COL, CLONAL_FEATURE_COL, SUBSET_COL, SUBSET_VALUE, CV_EXCLUDE_PATIENTS
    LABEL_COL, PATIENT_COL, CLONAL_FEATURE_COL = args.label_col, args.patient_col, args.clonal_col or None
    SUBSET_COL, SUBSET_VALUE = args.subset_col, args.subset_value
    CV_EXCLUDE_PATIENTS = [p for p in args.cv_exclude_patients.split(",") if p]


def cv_subset(X, y, groups):
    """Drop CV_EXCLUDE_PATIENTS before cross-validation (not used for the
    production model)."""
    keep = ~pd.Series(groups).isin(CV_EXCLUDE_PATIENTS).to_numpy()
    dropped = sorted(set(np.asarray(groups)[~keep]))
    print(f"LOGO-CV: excluding {dropped or 'no patients'} -> {keep.sum()} cells, "
          f"{len(set(np.asarray(groups)[keep]))} patients")
    return X[keep], y[keep], np.asarray(groups)[keep]


def main():
    parser = argparse.ArgumentParser(
        description="Train + cross-validate the modified11genes Random Forest identification model."
    )
    parser.add_argument("--input-h5ad", required=True,
                        help="Path to the training .h5ad -- log-normalized CD8 T cell expression, "
                             "with the 11 panel genes in .var_names, a patient-ID column and "
                             "clone_size_norm in .obs, and a labeled TR/NTR reactivity column "
                             "(see LABEL_COL/PATIENT_COL/CLONAL_FEATURE_COL below to match your data)")
    parser.add_argument("--results-dir", required=True,
                        help="Directory to write logo_cv_metrics.csv, oof_predictions.csv, "
                             "seed-sensitivity CSVs, and fold_models/ to")
    add_column_args(parser)
    args = parser.parse_args()
    apply_column_args(args)

    global IN_H5AD, RESULTS_DIR, FOLD_MODELS_DIR
    IN_H5AD = Path(args.input_h5ad)
    RESULTS_DIR = Path(args.results_dir)
    FOLD_MODELS_DIR = RESULTS_DIR / "fold_models"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {IN_H5AD}")
    adata = ad.read_h5ad(IN_H5AD)
    X, y, groups, feature_cols = build_dataset(adata)
    print(f"Dataset: {len(y)} cells, {len(np.unique(groups))} patients")
    X, y, groups = cv_subset(X, y, groups)

    with open(RESULTS_DIR / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    print("\n=== LOGO cross-validation ===")
    metrics_df, oof_df = run_logo_cv(X, y, groups, feature_cols)

    print("\n=== Seed sensitivity ===")
    run_seed_sensitivity(X, y, groups, metrics_df)

    print(f"\nDone. Results saved to {RESULTS_DIR}/")
    print("Next: run production_model.py to fit and save the deployable model, "
          "then plots_training.py to generate figures from these results.")


if __name__ == "__main__":
    main()
