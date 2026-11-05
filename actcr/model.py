"""
actcr.model -- building the feature matrix and turning it into P_TR.

The shipped model is an 11-gene random forest. It has NO clonal feature, so
the per-cell score is identical whether or not TCR data is available; the
clonotype information changes only how those scores are turned into calls
(see thresholds.py). That is the whole reason the 11-gene panel was chosen
over the 12-feature one: five of the six external datasets have no TCR data,
and the 12-feature model put 42% of its importance on clone size.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from .data import InputError, check_expression_scale, validate_genes
from .panel import CLONAL_FEATURE_COL, GENE_PANEL

__all__ = ["load_bundle", "feature_matrix", "score_cells", "describe_bundle"]


def load_bundle(model_path):
    """Load a saved model bundle: {'model', 'feature_cols', ...}."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise InputError(
            f"model not found: {model_path}\nTrain one with training.py, or point "
            f"--model-path at the shipped bundle in models/.")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_cols" not in bundle:
        raise InputError(
            f"{model_path.name} is not a model bundle -- expected a dict with "
            f"'model' and 'feature_cols' keys, got {type(bundle).__name__}.")
    return bundle


def describe_bundle(bundle) -> str:
    cols = bundle["feature_cols"]
    kind = type(bundle["model"]).__name__
    clonal = CLONAL_FEATURE_COL in cols
    return (f"{bundle.get('arm', kind)} | {len(cols)} features | "
            f"clonal feature: {'yes' if clonal else 'no'}")


def feature_matrix(adata: ad.AnnData, feature_cols) -> pd.DataFrame:
    """Panel-gene expression in the exact order the model was fitted with.

    Feature ORDER matters: a saved sklearn model indexes columns positionally,
    so a reordered matrix produces wrong predictions silently rather than an
    error. The columns are therefore selected by name and reindexed to
    `feature_cols` at the end.
    """
    validate_genes(adata)
    sub = adata[:, GENE_PANEL]
    X = sub.X.toarray() if sparse.issparse(sub.X) else np.asarray(sub.X)
    check_expression_scale(X)
    df = pd.DataFrame(X, index=adata.obs_names, columns=GENE_PANEL)

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        if missing == [CLONAL_FEATURE_COL]:
            raise InputError(
                f"This model was fitted WITH the clonal feature "
                f"'{CLONAL_FEATURE_COL}', which this package does not build. Use "
                f"the 11-gene model (models/random_forest_11gene.joblib), which "
                f"needs gene expression only.")
        raise InputError(f"model expects features this input cannot supply: {missing}")
    return df[list(feature_cols)]


def score_cells(adata: ad.AnnData, model_path) -> tuple[pd.Series, dict]:
    """P_TR for every cell, as a Series indexed by obs_names."""
    bundle = load_bundle(model_path)
    print(f"Model: {describe_bundle(bundle)}")
    X = feature_matrix(adata, bundle["feature_cols"])
    # The DataFrame, not X.values: sklearn then checks the column names against
    # the ones it was fitted with and raises on a mismatch, instead of
    # silently scoring a reordered matrix.
    p = bundle["model"].predict_proba(X)[:, 1]
    print(f"Scored {len(p):,} cells: P_TR mean {p.mean():.4f}, "
          f"range {p.min():.4f}-{p.max():.4f}")
    return pd.Series(p, index=adata.obs_names, name="P_TR"), bundle
