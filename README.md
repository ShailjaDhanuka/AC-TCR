# AC-TCR

Tumour-reactive vs bystander classification of CD8 T cells from single-cell
RNA-seq, with or without TCR data.

An **11-gene random forest** scores each cell. Where TCR data exists, each
clonotype is summarised by the **mean of its top quartile of cells** and a
**Fisher–Jenks natural break** on those clonotype scores separates reactive
from bystander. Where it does not, the break is taken on the cell scores
directly.

---

## Requirements

**Python 3.9+**

```bash
pip install -r requirements.txt
# or: pip install anndata scikit-learn pandas numpy scipy joblib h5py matplotlib jenkspy
```

The shipped model was fitted with **scikit-learn 1.5.1**. Loading it under a
different version prints an `InconsistentVersionWarning` — harmless for a
random forest, but `requirements.txt` pins what these results were produced
with.

**R — needed only for the activation figures.** The activation score is
computed by [UCell](https://bioconductor.org/packages/UCell), an R package, so
that one step needs R:

```r
install.packages("BiocManager")
BiocManager::install(c("UCell", "BiocParallel"))   # Matrix ships with R
```

Any R ≥ 4.1 works; these results used **R 4.3.3**. `Rscript` is found
automatically via `$RSCRIPT`, `$R_HOME`, `PATH` and the usual install
directories, and an R **without** UCell is skipped rather than used — a conda
environment often ships its own R with no Bioconductor packages. Override with
`--rscript /path/to/Rscript`.

**Everything else works without R.** Scoring, classification, the training
figures, the composition figures and the full test suite are pure Python.
Without R, `plotting_results.py` still produces the composition figures and
reports what it skipped.

---

## Try it first: the worked example

Before pointing the pipeline at your own data, run it end to end on a
synthetic cohort. Nothing is downloaded and no real data is needed — the
example dataset is generated on your machine in about 20 seconds.

```bash
python examples/make_example_dataset.py     # writes examples/final_dataset/
python examples/run_example.py              # all five stages, ~2 minutes
```

That produces a trained model, per-cell scores, clonotype calls, UCell
activation scores and ~90 figures under `examples/_run/`. Everything stays
inside `examples/` — your own `models/`, `results/` and `figures/` are not
touched.

The dataset is **synthetic**: 7,392 cells, 14 samples, 9 patients, 10 cell
types, with a planted reactivity programme. It exists to prove the pipeline
runs and to show the exact input format — not to reproduce any published
number. See `examples/README.md` for the per-stage contract.

Without R, `run_example.py` skips the UCell step and still produces the
composition figures.

---

## Quick start

> **`.X` must be log-normalised** — `sc.pp.normalize_total(adata, target_sum=1e4)`
> then `sc.pp.log1p(adata)`. That is the scale the model was fitted on, and it
> is the one assumption that cannot be checked reliably: raw counts and
> un-logged data are warned about, but data on a *plausible* wrong scale is
> scored as if it were right. See [Input requirements](#input-requirements).

```bash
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
(scoring), `data.py` (loading), `activation.py` (the UCell score),
`metrics.py`, `panel.py`, and the two plotting modules. `tests/` re-runs the
validation.

### The second score

Two scores run through this project and they do different jobs:

| | `P_TR` | `ActivationScore_UCell` |
|---|---|---|
| what | random-forest probability of tumour-reactive | rank-based signature score |
| from | the 11 panel genes | a separate 12-gene activation signature |
| thresholded? | **yes** — top quartile, then Fisher–Jenks | no, never |
| role | **the classifier** — it makes the call | **the readout** — it describes the cells called Reactive |

`ActivationScore_UCell` enters only at step 5, after the calls are fixed, and
is only ever plotted. Delete every UCell file and the calls are unchanged.

The two gene sets share **no genes at all** — classifier: GAPDH, CD74, NKG7,
DUSP4, GZMH, GZMK, CD27, IL7R, CXCL13, ITGAE, LAYN; signature: HAVCR2, CTLA4,
CXCR6, VCAM1, ACP5, IGFLR1, GEM, KRT86, IFNG, GZMB, LAG3, ENTPD1. The model is
never told about CTLA4, LAG3, HAVCR2, IFNG or ENTPD1, so the fact that its
Reactive calls are high for them is independent support rather than a
restatement of its own input.

`plotting_results.py --compute-ucell` generates any missing score (needs R);
UCell ranks genes within each cell, so the 20,000-cell chunking it uses to
bound memory changes no value.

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

### Figures need more than the model does

Scoring needs the 11 genes. The **figures** need whole-tissue cells and a
little metadata, because they compare compartments:

| needed by | what |
|---|---|
| composition figures | non-CD8 cells, and `Celltype` / `Cell_subtype` so CD8 cells can be counted against immune and total cells |
| activation figures | the 12 activation-signature genes **and the rest of the transcriptome** — UCell ranks each cell against every gene it has (default `maxRank` 1500), so an 11-gene file cannot produce an activation score |
| grouping / colouring | `Sample`, `Patient`, `Tissue`, `Treatment` |

So score CD8 cells, but keep every cell in the file. `scoring.py --no-subset`
scores all cells and warns that **only the CD8 T cells will be used for
classification**.

---

## Naming things: the config file

Nothing about *your* cohort is hardcoded — not the column names, the category
values, the cell-count cutoffs, the colours, nor the output paths. Only the two
gene lists are fixed, because they define the published model.

Print every setting with its default:

```bash
python -m actcr.config
```

Copy the keys you need into a JSON file and pass it with `--config`. Anything
you leave out keeps its default:

```json
{
  "columns": { "cell_subtype": "annotation", "patient": "donor_id" },
  "values":  { "cd8": "CD8+ T", "tissue_normal": "adjacent_normal" },
  "thresholds": { "min_cd8": 10 },
  "datasets": [
    { "key": "mycohort", "label": "My cohort (2026)",
      "composition": true, "activation": true }
  ]
}
```

```bash
python plotting_results.py --config my_cohort.json --datasets mycohort
```

`config/example.json` is a working example — short, because the example
dataset uses the default spellings. `--config` is accepted by
`plotting_results.py`, `actcr/plots_composition.py` and
`actcr/plots_activation.py`; `training.py` and `scoring.py` take the same
settings as individual flags (`--patient-col`, `--subset-col`,
`--subset-value`, …).

The `composition` and `activation` flags say which figures a cohort can
support. A CD8-only delivery has no immune denominator, so it sets
`"composition": false` — that is why the pan-cancer and PDAC cohorts appear in
the activation figures only.

---

## Adding your own dataset

1. Put it at `<final-dir>/<key>/<key>_allcells_final.h5ad`, log-normalised,
   with the 11 panel genes and every cell type you have.
2. Write a config naming your `key` and any column or value that differs.
3. Score → classify → plot:

```bash
python scoring.py --input <path>.h5ad --output-dir results/scoring/<key>                   --name <key> --patient-col <your patient column>
python inference_classification.py --scores results/scoring/<key>/<key>_cell_scores.csv                   --output-dir results/classification/<key> --name <key>
python plotting_results.py --config my_cohort.json --datasets <key> --compute-ucell
```

A dataset that is not in the config is routed by what its files actually
support, so an unlisted cohort still produces whatever figures it can.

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
clonotypes of ≥8 cells, a median **56%** of cells in reactive clones clear the
cell-level break, against **9%** in bystander clones (78 clones: 38 reactive,
40 bystander; cell-level break 0.490).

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

Run these in order from the repository root. Six datasets: pan-cancer has TCR
data, the other five do not.

```bash
# 1. fit and cross-validate            ~45 min; writes models/ + results/training/
python training.py --input-h5ad final_dataset/pdac_training/pdac_training_cd8_final.h5ad

# 2. validation suite                  writes results/validation/
python tests/run_all.py

# 3. training figures                  writes figures/training/
python plotting_train.py

# 4. score every dataset               writes results/scoring/
python scoring.py --input final_dataset/pancancer_zheng/pancancer_zheng_allcells_final.h5ad \
    --clonotype-csv final_dataset/pancancer_zheng/pancancer_zheng_clonotypes.csv \
    --output-dir results/scoring/pancancer_zheng --patient-col Patient

for d in colorectal_pelka breast_wu breast_bassez kidney_krishna hcc_sharma; do
  python scoring.py --input final_dataset/$d/${d}_allcells_final.h5ad \
      --output-dir results/scoring/$d --patient-col Patient
done

# 5. classify                          writes results/classification/
python inference_classification.py \
    --scores results/scoring/pancancer_zheng/pancancer_zheng_cell_scores.csv \
    --output-dir results/classification/pancancer_zheng

for d in colorectal_pelka breast_wu breast_bassez kidney_krishna hcc_sharma; do
  python inference_classification.py --scores results/scoring/$d/${d}_cell_scores.csv \
      --output-dir results/classification/$d --no-tcr
done

# 6. composition + activation figures   writes figures/
#    --compute-ucell generates the activation scores first; it needs R, and it
#    skips any score already in results/activation_ucell/
python plotting_results.py --compute-ucell
```

Without R, use `python plotting_results.py --skip-activation` for step 6.

Expected, with the shipped settings:

| | |
|---|---|
| clonotype accuracy / AUC | 0.7797 / 0.8540 at threshold 0.6541 |
| cell accuracy / pooled AUC | 0.8707 / 0.7629 |
| seed sensitivity | pooled AUC 0.7629 ± 0.0042 over 5 seeds |
| unit tests | 18 / 18 |
| figures | 7 training, 11 composition, 114 activation |

CSV output is deterministic — the seeds are fixed — so it should match
exactly. PNGs will not compare byte-for-byte, because matplotlib embeds
metadata.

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
plotting_train.py  plotting_results.py          the five entry points
requirements.txt

actcr/            shared library
  thresholds.py     the labelling rule -- top fraction + Fisher-Jenks
  model.py          feature matrix -> P_TR
  data.py           .h5ad loading, validation, clonotype attachment
  activation.py     UCell activation score (calls R)
  activation_ucell.R  the UCell scoring itself
  metrics.py        accuracy, AUC, cluster bootstrap
  panel.py          the 11 genes and the column names
  config.py         every cohort name, column, cutoff and colour
  plots_composition.py  plots_activation.py

config/           ready-made configs (example.json)
examples/         synthetic cohort + end-to-end runner (see examples/README.md)
tests/            validation suite -- run_all.py runs all three
models/           the shipped random forest (tracked, 1.3 MB)
results/          training, scoring, classification, activation_ucell, validation
```

`figures/` and `examples/_run/` are generated, and are not tracked: they come
from data that is not in the repo, so a clone could neither reproduce nor check
them. Run the example to generate figures locally.

The rule has exactly one definition — `actcr/thresholds.py`. The previous
pipeline had four hand-rolled copies of the Fisher–Jenks call, which is how
the off-by-one above survived unnoticed in all of them.
