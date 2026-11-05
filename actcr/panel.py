"""
actcr.panel -- the gene panel and the column names, spelled out once.

These MUST match what the production model was fitted with. The panel is the
feature ORDER the saved joblib expects, so changing it silently produces wrong
predictions rather than an error.

identification_modified11genes = the top 8 identification genes by SHAP rank
on the 75-gene candidate panel, plus the three exhaustion / tissue-residency
markers CXCL13, ITGAE and LAYN.
"""
from __future__ import annotations

IDENTIFICATION_GENES_TOP8 = [
    "GAPDH", "CD74", "NKG7", "DUSP4", "GZMH", "GZMK", "CD27", "IL7R",
]
GENE_PANEL = IDENTIFICATION_GENES_TOP8 + ["CXCL13", "ITGAE", "LAYN"]

# The shipped model is the 11-gene random forest: genes only, no clonal
# feature. clone_size_norm is named here because training.py can still build
# the 12-feature variant for comparison, and because inference has to be able
# to say clearly that it is NOT using it.
CLONAL_FEATURE_COL = "clone_size_norm"

CLONOTYPE_COL = "clonotype_id"      # RAW per-cell clonotype assignment, not a clone size
PATIENT_COL = "orig.ident"          # default for the PDAC training data
LABEL_COL = "Reactivity (n=118)"    # TR / NTR / "-" (unlabelled)

SUBSET_COL = "Cell_subtype"
SUBSET_VALUE = "CD8 T cell"

MODEL_NAME = "random_forest_11gene"
