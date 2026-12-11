# examples/

A synthetic dataset that exercises **every stage** of the pipeline, and a
runner that takes it through all five. Use it to check an installation, to see
what the input contract looks like, or to test a change before running anything
on real data.

```bash
python examples/make_example_dataset.py     # build the dataset  (~20 s)
python examples/run_example.py              # run all five stages (~2 min)
```

| file | what it is |
|---|---|
| `make_example_dataset.py` | the generator |
| `run_example.py` | runs training → scoring → classification → UCell → figures |
| `../config/example.json` | the cohort config the runner passes to the figures |
| `final_dataset/example/example_allcells_final.h5ad` | the dataset, 9.5 MB — **generated, not in the repo** |
| `_run/` | everything the runner produces; safe to delete |

Neither the dataset nor `_run/` is committed: both are rebuilt by the two
commands above, which is why step one is to build the dataset.

> **This is not real data.** Every number is drawn from a generative model, and
> the per-sample trends — CD8 fraction rising with the reactive fraction,
> bystander activation rising more slowly than reactive activation — are **put
> in by the generator on purpose**, so the figures have something to draw and a
> broken stage shows up as a figure that changed. They are assumptions of the
> simulation, not findings. Nothing computed from this dataset is evidence of
> anything biological.

## What the dataset contains

7,392 cells × 1,659 genes, 14 samples, 9 patients, CSR `float32`.

| | |
|---|---|
| cell types | 10, across `T cell`, `NK cell`, `ILC`, `B cell`, `Plasma cell`, `Myeloid`, `Mast cell` and three non-immune — composition needs non-CD8 cells for its denominators |
| CD8 | 1,235 cells (16.7%), **61–135 per sample** |
| tissue | `Tumor` and matched `Normal`, with `Treatment` ∈ {`Treated`, `Unknown_status`, NA} — the four categories `plots_composition.category()` derives |
| clonotypes | 417 over 1,060 CD8 cells, 72.4% singletons; **175 CD8 cells have no TCR** and become one-cell clonotypes |
| training labels | `Reactivity (n=118)`: TR on 147 cells, NTR on 150, over exactly **118 clonotypes** |
| genes | all 11 panel genes, all 12 UCell activation genes, 14 lineage markers, and 1,600 `BG*****` background genes |

### Why the background genes exist

UCell ranks each cell against the **whole transcriptome** and its default
`maxRank` is 1500. A minimal 11-gene file can be scored and classified but
cannot produce an activation score at all — there is nothing to rank against.
That is the single biggest reason this dataset is not small.

### Why the sample sizes are what they are

Three floors in the plotting code have to be cleared at once, or a sample is
silently dropped from a figure family:

| floor | where | value |
|---|---|---|
| CD8 cells per sample | `plots_composition.MIN_CD8` | 20 |
| CD8 cells per sample | `plots_activation.MIN_CELLS` | 50 |
| reactive **and** bystander cells per sample | `plots_activation.MIN_CLASS_CELLS` | 5 each |

So samples are sized from the CD8 count outwards, not from a cell total
inwards, and the reactive count is clamped into `[6, n_cd8 − 6]`. That clamp
biases the realised reactive fraction slightly at the ends of the axis, which
is the price of all 14 samples surviving into every figure. A side effect: the
low-reactivity `Normal` samples need more total cells to reach the CD8 floor,
so there are more normal cells than tumour cells here — the reverse of a real
cohort, and harmless for a plumbing test.

## The five stages

`run_example.py` writes everything under `--work-dir` (default
`examples/_run`). **Nothing touches `models/`, `results/` or `figures/`.**

That matters more than it sounds. `training.py --model-out` defaults to
`models/random_forest_11gene.joblib` and `--results-dir` to `results/training`,
so running stage 1 with its own defaults would **overwrite the shipped
production model and the real training results**. The runner always redirects
both, and stage 2 scores with the *shipped* model rather than the one stage 1
just fit, so a failure in training cannot quietly change what gets scored.

| stage | script | ~time | output |
|---|---|---|---|
| 1 | `training.py` | 55 s | `_run/training/example_model.joblib` + CV metrics |
| 2 | `scoring.py` | 6 s | `P_TR` for the 1,235 CD8 cells |
| 3 | `inference_classification.py` | 4 s | Reactive / Bystander calls |
| 4 | UCell activation (needs R) | ~15 s | `ActivationScore_UCell` per CD8 cell |
| 5 | `plotting_results.py` | ~35 s | 27 composition + 64 activation figures |

```bash
python examples/run_example.py --stages 2 3        # just score and classify
python examples/run_example.py --skip-activation   # no R available
python examples/run_example.py --skip-training     # skip the slow stage
python examples/run_example.py --rscript "C:/Program Files/R/R-4.3.3/bin/Rscript.exe"
```

Each stage echoes the exact command it runs, so a failure can be reproduced by
hand. Stage 4 is the only one needing R (`UCell`, `Matrix`, `BiocParallel`);
without it, skip it and stage 5 still produces the composition figures.

### Expected results

Reproducible from `--seed 0`:

| | |
|---|---|
| stage 2 | `P_TR` mean 0.5403, range 0.1286–0.9728 over 1,235 CD8 cells |
| stage 3 | 592 clonotypes (417 real + 175 one-cell from the no-TCR cells), Fisher–Jenks break **0.5913**, 565 of 1,235 cells Reactive (45.7%) |
| stage 4 | UCell mean **0.850** for Reactive cells against **0.547** for Bystander |
| stage 5 | 14 of 14 samples pass every floor |

The calls agree with the latent state each cell was drawn from for **95.6%** of
cells. `obs` keeps `true_state_synthetic` so you can check that yourself — it
is **not** part of the input contract and no real dataset has it.

## The input contract

### Required by the model itself (`score_cells`)

| what | requirement |
|---|---|
| `.X` | log-normalised (`normalize_total` + `log1p`). Raw counts only **warn** — `check_expression_scale` cannot prove it, so it does not refuse |
| `.var_names` | all 11 panel genes: `GAPDH CD74 NKG7 DUSP4 GZMH GZMK CD27 IL7R CXCL13 ITGAE LAYN`. A missing gene is **fatal** — there is no safe way to impute one. Order is irrelevant; extras are ignored |
| `.obs_names` | cell identifiers |

**`.X` must be CSR on disk.** `actcr.data._read_rows` reads selected rows
straight out of the HDF5 file and rejects a CSC `.X`. In memory any sparse
format or a dense array is fine — that check belongs to the on-disk reader.

### Required by each later stage

| stage | needs in `.obs` |
|---|---|
| `scoring.py` | `Cell_subtype == "CD8 T cell"` (fatal if the column is absent, unless `--no-subset`); a patient column (`--patient-col`, default `Patient` — missing is not fatal, but `patient` becomes `"all"` and every per-sample summary disappears) |
| `inference_classification.py` | `clonotype_id`, the **raw** per-cell assignment — a string like `"clonotype3"`, `NaN` where no TCR was recovered. **Not** a clone size. May live in a side-car CSV via `--clonotype-csv`. Absent entirely → `--no-tcr` |
| `training.py` | `Reactivity (n=118)` with values `TR` / `NTR` (anything else is unlabelled); a patient column (`--patient-col`, default `orig.ident`); `clone_size_norm` only for the 12-feature variant — the default `--clonal-col ""` trains the shipped 11-gene arm |
| UCell activation | the 12 signature genes `HAVCR2 CTLA4 CXCR6 VCAM1 ACP5 IGFLR1 GEM KRT86 IFNG GZMB LAG3 ENTPD1`, **and a gene background ≥ 1500** |
| `plotting_results.py` | `Sample`, `Sample_original`, `Patient`, `Tissue`, `Treatment`, `Celltype` (composition's immune denominator), `Cell_subtype`, and non-CD8 cells |

`NaN` in `clonotype_id` is fully supported: such a cell becomes its own
one-cell clonotype, scored on its own `P_TR`, counted in the Fisher–Jenks break
and called by it.

`cell_id` is not needed by the CLI, which takes it from `.obs_names`, but is
recommended for library use: `actcr.thresholds.singleton_units` names a no-TCR
cell's one-cell clonotype after `cell_id` when the column exists, and otherwise
falls back to a positional integer that cannot be joined to anything.

## The config file

The runner passes `config/example.json` to the figure stage. That file is
short because the generator writes the **default** column names and category
values, so nothing needs overriding except the cohort entry itself:

```json
{ "datasets": [ { "key": "example", "label": "Example (synthetic)",
                  "composition": true, "activation": true } ] }
```

For your own data, copy it and override whatever differs — column names,
category values, cell-count cutoffs, colours. `python -m actcr.config` prints
every available key with its default. The two gene lists are deliberately not
configurable.

## Adding your own dataset

The example is routed through the pipeline the same way a new cohort would be,
so this is the template. Put the file at
`<final-dir>/<key>/<key>_allcells_final.h5ad` (or `<key>_cd8_final.h5ad` for a
CD8-only delivery) and pass `--datasets <key>`.

Both plotting modules carry a fixed registry of the seven **published** cohorts
with their labels and colours, and the overlay figures pool exactly those. A
dataset outside that registry is not written into it — it gets a neutral style
and is routed by what its files can actually support. So your dataset, and this
example, cannot appear as an extra curve in the manuscript overlays.

Before this, a dataset not named in `plotting_results.COMPOSITION_DATASETS` /
`ACTIVATION_DATASETS` was scored, classified and UCell'd and then **silently
produced no figures at all**. That is fixed; the seven published cohorts keep
their exact previous routing, `pancancer_zheng` included (it has an all-cells
file *with* a `Celltype` column but is still deliberately excluded from
composition, because as a CD8-only delivery its CD8/immune ratio is
meaningless).

## A note on pandas 3

Writing an `.h5ad` under pandas ≥ 3 with anndata 0.12 fails unless every string
index and every categorical's categories are forced to object dtype — pandas
infers its nullable `StringArray`, which anndata refuses to write without
`settings.allow_write_nullable_strings`, and which anndata < 0.11 cannot read
back at all. `make_example_dataset.py` does this in `_obj_index` and `_cat`,
which is also why the file matches the real datasets' encoding exactly: a plain
`string-array` index, `categorical` obs columns, CSR `.X`. The same applies to
anything you write yourself, **including an AnnData you just read back** — a
plain `read_h5ad` → `write_h5ad` round-trip hits it.

Separately, every run prints a `InconsistentVersionWarning`: the shipped model
was pickled with scikit-learn 1.5.1 and this environment has 1.7.2.
