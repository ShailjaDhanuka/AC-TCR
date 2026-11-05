# AC-TCR

Tumour-reactive vs bystander classification of CD8 T cells from single-cell
RNA-seq, with or without TCR data.

An **11-gene random forest** scores each cell. Where TCR data exists, each
clonotype is summarised by the **mean of its top quartile of cells** and a
**Fisher–Jenks natural break** on those clonotype scores separates reactive
from bystander. Where it does not, the break is taken on the cell scores
directly.

---

## Quick start

```bash
pip install anndata scikit-learn pandas numpy scipy joblib h5py matplotlib jenkspy

# score a dataset that has no TCR data
python scoring.py --input your_data.h5ad --output-dir results/scoring/mine \
                  --patient-col Patient

python inference_classification.py \
    --scores results/scoring/mine/your_data_cell_scores.csv \
    --output-dir results/classification/mine --no-tcr
```

With TCR data, drop `--no-tcr` and make sure `clonotype_id` is in `.obs` (or
pass `--clonotype-csv`).

As a library:

```python
from actcr import score_cells, classify_with_clonotypes

p_tr, _ = score_cells(adata, "models/random_forest_11gene.joblib")
cells = adata.obs.assign(P_TR=p_tr.values)
cells, clonotypes, threshold = classify_with_clonotypes(cells)
```

---

## The five steps

| | Script | In | Out |
|---|---|---|---|
| 1 | `training.py` | labelled PDAC `.h5ad` | model + cross-validated metrics |
| 2 | `scoring.py` | any `.h5ad` + model | `P_TR` per cell |
| 3 | `inference_classification.py` | cell scores | Reactive / Bystander calls |
| 4 | `plotting_train.py` | training results | figures about the model |
| 5 | `plotting_results.py` | classifications | composition + activation figures |

Steps 2 and 3 are deliberately separate: re-classifying under a different rule
should not mean re-scoring an 844 MB file.

Shared logic lives in `actcr/` — `thresholds.py` (the rule), `model.py`
(scoring), `data.py` (loading), `metrics.py`, `panel.py`, and the two plotting
modules. `tests/` re-runs the validation.

---

## Input requirements

| | |
|---|---|
| `.X` | log-normalised expression (`normalize_total` + `log1p`) |
| `.var_names` | all 11 panel genes: GAPDH, CD74, NKG7, DUSP4, GZMH, GZMK, CD27, IL7R, CXCL13, ITGAE, LAYN |
| `.obs` | a patient column; a CD8 subset column (or `--no-subset`) |
| `.obs.clonotype_id` | *optional* — the **raw** per-cell clonotype assignment from your TCR/VDJ pipeline, e.g. `"clonotype3"`, NaN where no TCR was recovered. **Not** a clone size; anything derived is derived here. |

A missing panel gene is fatal — there is no reliable way to impute one, and a
silently dropped feature shifts every score.

---

## With and without TCR

The model takes **gene expression only**. It has no clonal feature, so
`--no-tcr` does not change a single `P_TR`. It changes only how scores become
calls:

| | with TCR | `--no-tcr` |
|---|---|---|
| unit scored | cell | cell |
| unit classified | **clonotype** | cell |
| aggregation | mean of top 25% of the clone's cells, min 1 cell | none |
| Fisher–Jenks fitted on | clonotype scores | cell scores |
| a clone can be split | no | yes |

This is why the 11-gene panel is used rather than the 12-feature version that
included clone size: five of six external datasets have no TCR data at all,
and the 12-feature model put 42% of its importance on that one feature.

---

## Why the top quartile, not the mean

Reactivity belongs to the **TCR** and is shared by every cell carrying it. The
11-gene score describes the **cell's activation state** and is not shared. In
clonotypes of ≥8 cells, a median **59%** of cells in reactive clones clear the
cell-level break, against **10%** in bystander clones.

So a reactive clone is roughly half quiet cells, and a bystander clone is
almost entirely quiet. **Averaging all cells dilutes one class and not the
other.** The top fraction asks whether a clonotype *contains* an activated
subpopulation rather than whether it is activated on average.

The quartile sits above the bystander upper quartile and below the reactive
lower quartile for both models, and a sweep of `f` from 0.05 to 1.00 is flat
for `f ≤ 0.33` and declines steadily above it. `tests/test_labelling_rules.py`
regenerates the sweep; `tests/test_model_validity.py` regenerates the
quartiles.

---

## The Fisher–Jenks boundary

`jenkspy.jenks_breaks(x, n_classes=2)[1]` returns the **maximum of the lower
class**, not the minimum of the upper one. Comparing `score >= break` puts
that value in the upper class and makes the lower class one element too small:

```
x = [0.10 0.12 0.15 0.20 0.22 | 0.80 0.82 0.85 0.90]
jenks_breaks(x, 2) -> [0.1, 0.22, 0.9]
x >= 0.22          -> lower class of 4     wrong
x >  0.22          -> lower class of 5     the Jenks optimum
```

`actcr.fj_threshold` returns the **minimum of the upper class**, so the
natural `score >= threshold` is exact. `actcr.fj_break_raw` returns jenkspy's
own value for comparison with older output. `tests/test_thresholds.py` pins
this against a brute-force search.

---

## Reproducing everything

```bash
python training.py --input-h5ad final_dataset/pdac_training/pdac_training_cd8_final.h5ad
python plotting_train.py
python tests/run_all.py

# pan-cancer has TCR data; the other five do not
python scoring.py --input final_dataset/pancancer_zheng/pancancer_zheng_allcells_final.h5ad \
    --clonotype-csv final_dataset/pancancer_zheng/pancancer_zheng_clonotypes.csv \
    --output-dir results/scoring/pancancer_zheng --patient-col Patient
python inference_classification.py \
    --scores results/scoring/pancancer_zheng/pancancer_zheng_cell_scores.csv \
    --output-dir results/classification/pancancer_zheng

python plotting_results.py
```

---

## Evaluation

Cross-validation is **leave-one-patient-out**. 3,990 labelled cells carry only
118 independent clonotype labels, and clonotypes sit inside patients, so a
random cell split would measure memorisation rather than transfer. Confidence
intervals come from a **cluster bootstrap over clonotypes** — resampling cells
would understate them by roughly √(3990/118) ≈ 5.8×.

Headline numbers are at **clonotype** level, the unit the label belongs to.
Cell-level numbers are reported for comparability but are pseudo-replicated: a
122-cell clone counts 122 times.

Two patients are single-class under the n=118 labels (TIPC249 all TR, TIPC418
all NTR) so their per-patient AUC is undefined. They still train and still
contribute to pooled metrics.

---

## Layout

```
training.py  scoring.py  inference_classification.py
plotting_train.py  plotting_results.py
actcr/      shared library
tests/      validation suite
models/     the shipped random forest
results/    training, scoring, classification, validation output
figures/    training, composition, activation
to_delete_later/   superseded runs, kept for comparison
```
