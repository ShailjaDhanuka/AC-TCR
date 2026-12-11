# AC-TCR 11-gene tumour-reactivity classifier

`random_forest_11gene.joblib` — a scikit-learn `RandomForestClassifier` that
scores a CD8 T cell's probability of being tumour-reactive (`P_TR`) from 11
genes.

## What it does

Input is one log-normalised expression vector per cell over exactly these
genes, in this order:

```
GAPDH  CD74  NKG7  DUSP4  GZMH  GZMK  CD27  IL7R  CXCL13  ITGAE  LAYN
```

The first eight are the top identification genes by SHAP rank on a 75-gene
candidate panel; the last three are exhaustion / tissue-residency markers.
Output is `P_TR` in [0, 1]. The panel is the feature **order** the pickle
expects, so changing it produces wrong predictions rather than an error — use
`actcr.panel.GENE_PANEL` rather than retyping it.

`P_TR` is a per-cell score. Turning it into a Reactive / Bystander **call**
is a separate, unsupervised step (`actcr/thresholds.py`): where TCR data
exists, each clonotype is summarised by the mean of its top quartile of cells
and a Fisher–Jenks natural break splits those clonotype scores; without TCR,
the break is taken on the cell scores directly. No threshold is baked into
the model.

## Training data

Pancreatic cancer CD8 T cells with TCR-validated reactivity labels: **118
labelled clonotypes over 3,990 cells**, TR (tumour-reactive) vs NTR
(bystander). Validation is leave-one-patient-out cross-validation; confidence
intervals use a cluster bootstrap over clonotypes, because 3,990 cells carry
only 118 independent labels and a naive cell-level interval is about 5.8×
too narrow.

## Performance

Out-of-fold, on the training cohort:

| unit | AUC |
|---|---|
| per cell | 0.763 |
| per clonotype | 0.854 |

These two numbers are **not** a like-for-like comparison — they are computed
over different units. For the cell-level effect of clonotype aggregation, see
the repository's evaluation section.

## Intended use

Research use on CD8 T cells from single-cell RNA-seq, log-normalised with
`normalize_total(target_sum=1e4)` + `log1p`.

## Limits

- **CD8 T cells only.** `P_TR` is not interpretable for other lineages.
- **Not a diagnostic.** It has not been validated for any clinical use.
- Trained on one cancer type (pancreatic); performance on other tumours is
  assessed only indirectly, through label-free sanity checks.
- Three of the eleven genes are exhaustion / tissue-residency markers, so
  tumour-vs-normal differences are partly expected from the panel's
  construction and are a sanity check rather than independent validation.
- Scores are comparable **within** a dataset. Each cohort is thresholded on
  its own distribution, so reactive fractions are not comparable between
  cohorts.

## Reproducibility

Pickled with **scikit-learn 1.5.1** (`requirements.txt` pins it). Loading it
under another version prints `InconsistentVersionWarning` — harmless for a
random forest, but the pin is what the reported numbers were produced with.

A joblib pickle executes arbitrary code when loaded. Load it only from a
source you trust.
