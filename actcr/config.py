"""
config.py -- every dataset name, column name, category label and cutoff the
pipeline uses, in one place.

Nothing here is a gene. The 11-gene panel and the 12-gene activation signature
are deliberately hardcoded (actcr/panel.py, actcr/activation.py): they define
the published model and changing them silently would invalidate it.

Everything else is data about *your* cohort, so it is configurable:

    python plotting_results.py --config config/example.json

A config file need only hold the keys it changes; the rest fall back to
DEFAULTS below, which reproduce the published seven-dataset analysis exactly.
Any single value can also be overridden on the command line, which wins over
the file.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from . import panel

# ----------------------------------------------------------------- defaults
DEFAULTS = {
    # .obs column names. Change these to match your own h5ad rather than
    # renaming columns in your data.
    "columns": {
        "sample": "Sample",
        "sample_label": "Sample_original",
        # The patient column of the cohort .obs. Note training.py's own default
        # is panel.PATIENT_COL ("orig.ident"), which is the PDAC training file's
        # spelling -- a different stage, so deliberately a separate setting.
        "patient": "Patient",
        "tissue": "Tissue",
        "treatment": "Treatment",
        "celltype": "Celltype",
        "cell_subtype": panel.SUBSET_COL,
        "clonotype": panel.CLONOTYPE_COL,
        "reactivity": panel.LABEL_COL,
        "clone_size": panel.CLONAL_FEATURE_COL,
    },

    # The category values expected inside those columns.
    "values": {
        "cd8": panel.SUBSET_VALUE,
        "tissue_normal": "Normal",
        "treatment_treated": "Treated",
        "treatment_unknown": "Unknown_status",
        "reactive": "TR",
        "bystander": "NTR",
    },

    # Cell types counted as immune, for the CD8-of-immune denominator.
    "immune_celltypes": ["T cell", "NK cell", "ILC", "B cell", "Plasma cell",
                         "Myeloid", "Mast cell"],

    # Minimum cell counts. A sample below one of these is dropped from the
    # figure that uses it, with a printed note -- never silently.
    "thresholds": {
        "min_cd8": 20,            # composition: CD8 cells per sample
        "min_cells": 50,          # activation: scored CD8 cells per sample
        "min_class_cells": 5,     # activation: reactive AND bystander per sample
        "min_for_bins": 24,       # binned figures need enough samples to bin
        "window": 4,              # rolling window, per-cancer infiltration
        "n_bins_composition": 8,   # equal-count sample bins, infiltration figures
        "n_bins_activation": 4,    # activation-score bins per sample (dose-response)
        "low_ratio_quantile": 0.25,
        "baseline_max_reactive": 0.5,
        "top_fraction": 0.25,     # clonotype score = mean of its top quartile
    },

    # Plot styling.
    "style": {
        "cd8_ymax": 0.8,
        "cd8_color": "#2a78d6",
        "category_colors": {
            "normal": "#1e8449",
            "untreated tumour": "#c0392b",
            "treated tumour": "#7d3c98",
            "tumour (treatment unknown)": "#7f7f7f",
        },
        "extra_color": "#4d4d4d",
        "extra_marker": "o",
    },

    # The cohorts. `composition` needs an all-cells h5ad with >1 cell type;
    # `activation` needs UCell output. A dataset can do one, both or neither.
    "datasets": [
        {"key": "colorectal_pelka", "label": "Colorectal (Pelka)",
         "color": "#2a78d6", "marker": "o", "composition": True, "activation": True},
        {"key": "breast_wu", "label": "Breast (Wu)",
         "color": "#eda100", "marker": "s", "composition": True, "activation": True},
        {"key": "breast_bassez", "label": "Breast (Bassez)",
         "color": "#4a3aa7", "marker": "^", "composition": True, "activation": True},
        {"key": "kidney_krishna", "label": "Kidney (Krishna)",
         "color": "#008300", "marker": "D", "composition": True, "activation": True},
        {"key": "hcc_sharma", "label": "HCC (Sharma)",
         "color": "#e34948", "marker": "v", "composition": True, "activation": True},
        # CD8-only deposits: no non-CD8 cells, so a CD8/immune ratio would be
        # meaningless. Activation only.
        {"key": "pancancer_zheng", "label": "Pan-cancer (Zheng)",
         "color": "#8c564b", "marker": "P", "composition": False, "activation": True},
        # pdac_training is also the cohort the model was fitted on: its labelled
        # clonotypes keep their true call and only the unlabelled are predicted.
        {"key": "pdac_training", "label": "PDAC (Meng)",
         "color": "#17becf", "marker": "X", "composition": False, "activation": True},
    ],
}


# ----------------------------------------------------------------- loading
def _merge(base: dict, over: dict) -> dict:
    """Recursive dict merge. A list (e.g. datasets) replaces, never appends."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path=None) -> dict:
    """DEFAULTS, with `path` (a JSON file) merged over it if given."""
    if not path:
        return copy.deepcopy(DEFAULTS)
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"config file not found: {p}")
    with open(p, encoding="utf-8") as f:
        user = json.load(f)
    cfg = _merge(DEFAULTS, user)
    _validate(cfg, p)
    return cfg


def _validate(cfg: dict, src) -> None:
    cfg.pop("_comment", None)          # allow a note at the top of a config file
    for section in ("columns", "values", "thresholds", "style"):
        unknown = set(cfg[section]) - set(DEFAULTS[section])
        if unknown:
            raise SystemExit(f"{src}: unknown {section} key(s): {sorted(unknown)}")
    keys = [d.get("key") for d in cfg["datasets"]]
    if not all(keys):
        raise SystemExit(f"{src}: every dataset entry needs a 'key'")
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{src}: duplicate dataset key(s)")


# -------------------------------------------------------------- CLI helpers
def add_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None,
                        help="JSON file overriding any of actcr.config.DEFAULTS")


def datasets(cfg: dict, keys=None, need=None) -> list:
    """
    Dataset entries, in config order.

    keys  -- restrict to these (an unknown key still works, with neutral style,
             so a new cohort needs no edit to the config)
    need  -- "composition" or "activation": keep only entries with that flag
    """
    by_key = {d["key"]: d for d in cfg["datasets"]}
    if keys:
        st = cfg["style"]
        chosen = [by_key.get(k, {"key": k, "label": k.replace("_", " "),
                                 "color": st["extra_color"], "marker": st["extra_marker"],
                                 "composition": True, "activation": True})
                  for k in keys]
    else:
        chosen = list(cfg["datasets"])
    if need:
        chosen = [d for d in chosen if d.get(need, True)]
    return chosen


if __name__ == "__main__":
    # `python -m actcr.config` prints every key, with the published defaults.
    # Copy any subset into a JSON file and pass it as --config.
    import sys
    print(json.dumps(load(sys.argv[1] if len(sys.argv) > 1 else None), indent=2))
