"""
actcr -- tumour-reactive vs bystander CD8 T cell classification.

An 11-gene random forest scores each cell; each clonotype is summarised by the
mean of its top quartile of cells; a Fisher-Jenks natural break on those
clonotype scores splits reactive from bystander. Without TCR data the break is
taken on the cell scores directly.

Pipeline, in order:

    training.py                 fit and cross-validate the model (PDAC, 9 patients)
    scoring.py                  model  -> P_TR per cell, for any dataset
    inference_classification.py P_TR   -> Reactive / Bystander calls
    plotting_train.py           figures about the model
    plotting_results.py         composition and activation figures

Library use:

    from actcr import score_cells, classify_with_clonotypes

    p_tr, _ = score_cells(adata, "models/random_forest_11gene.joblib")
    cells = adata.obs.assign(P_TR=p_tr.values)
    cells, clonotypes, threshold = classify_with_clonotypes(cells)
"""
from .panel import (CLONAL_FEATURE_COL, CLONOTYPE_COL, GENE_PANEL, LABEL_COL,
                    MODEL_NAME, PATIENT_COL, SUBSET_COL, SUBSET_VALUE)
from .thresholds import (TOP_FRACTION, classify_with_clonotypes,
                         classify_without_clonotypes, clonotype_scores,
                         fj_break_raw, fj_threshold, top_fraction_score)
from .data import (InputError, attach_clonotypes, check_expression_scale,
                   load_cells, validate_genes, write_back)
from .model import describe_bundle, feature_matrix, load_bundle, score_cells
from .metrics import (bootstrap_clonotypes, counts_and_rates, per_group_table,
                      ranking_metrics)

__version__ = "1.0.0"

__all__ = [
    "GENE_PANEL", "CLONAL_FEATURE_COL", "CLONOTYPE_COL", "PATIENT_COL",
    "LABEL_COL", "SUBSET_COL", "SUBSET_VALUE", "MODEL_NAME",
    "TOP_FRACTION", "fj_threshold", "fj_break_raw", "top_fraction_score",
    "clonotype_scores", "classify_with_clonotypes", "classify_without_clonotypes",
    "InputError", "load_cells", "attach_clonotypes", "validate_genes",
    "check_expression_scale", "write_back",
    "load_bundle", "describe_bundle", "feature_matrix", "score_cells",
    "counts_and_rates", "ranking_metrics", "per_group_table",
    "bootstrap_clonotypes",
    "__version__",
]
