"""
plots_training.py

Publication-figure generation for the modified11genes Random Forest
pipeline. Reads everything training.py and production_model.py saved
(--results-dir / --production-dir) and turns it into figures
(--figures-dir), 300dpi PNG + vector PDF, for manuscript submission.

Does NOT retrain or recompute any model -- purely a plotting layer, so
it is cheap to rerun after tweaking colors/labels without rerunning
cross-validation. Run training.py and production_model.py first.

CLI usage:
    python plots_training.py --results-dir results --production-dir results/production \\
        --figures-dir figures

Figures (each saved as <name>.png and <name>.pdf under manuscript/figures/):
  roc_macro, roc_pooled, roc_macro_vs_pooled
      Macro = one ROC curve per held-out patient, headline = mean of each
      patient's own AUC (unweighted by cell count).
      Pooled = one ROC curve from every held-out cell combined, headline =
      AUC on that pooled set (naturally weighted toward high-cell-count
      patients).
  per_patient_auc_summary
      Per-patient AUC, dot size = that patient's held-out cell count, so
      it is visually obvious the (macro) AUC is not cell-count-weighted.
  confusion_matrix_macro, confusion_matrix_pooled, confusion_matrix_macro_vs_pooled
      Same macro/pooled split, applied to the confusion matrix at a 0.5
      threshold (macro = average of each patient's own row-normalized
      confusion matrix; pooled = one confusion matrix from all cells combined).
  per_patient_seed_sensitivity
      AUC per patient across the 5 seeds, no pooling -- distinguishes
      algorithmic noise from genuine between-patient heterogeneity.
  production_fit_check
      Final production model's predicted P(TR), split by true label, on
      its own training data (in-sample fit-quality check only).

Requires: pandas, numpy, matplotlib, scikit-learn
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# Placeholders -- always set by --results-dir/--production-dir/--figures-dir
# when run from the CLI (see main()).
RESULTS_DIR = None
PRODUCTION_DIR = None
FIGURES_DIR = None

DPI = 300
COLOR_MACRO = "#2a9d8f"   # teal
COLOR_POOLED = "#e76f51"  # orange
COLOR_CHANCE = "#999999"
COLOR_NTR = "#0072B2"
COLOR_TR = "#e76f51"
FONT_TITLE = dict(fontsize=12, weight="bold")
FONT_LABEL = dict(fontsize=10.5)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIGURES_DIR / name}.[png|pdf]")


# =============================================================================
# Data loading
# =============================================================================
def load_data():
    metrics_df = pd.read_csv(RESULTS_DIR / "logo_cv_metrics.csv")
    oof_df = pd.read_csv(RESULTS_DIR / "oof_predictions.csv")
    seed_patient_df = pd.read_csv(RESULTS_DIR / "seed_sensitivity_per_patient.csv")
    in_sample_df = pd.read_csv(PRODUCTION_DIR / "in_sample_predictions.csv")
    return metrics_df, oof_df, seed_patient_df, in_sample_df


# =============================================================================
# ROC curves -- macro vs. pooled
# =============================================================================
def _draw_per_patient_roc(ax, oof_df):
    patients = sorted(oof_df["held_out_patient"].unique())
    cmap = plt.get_cmap("tab10")
    per_patient_auc = []
    for i, patient in enumerate(patients):
        sub = oof_df[oof_df["held_out_patient"] == patient]
        # Single-class held-out patients (TIPC249: all TR; TIPC418 under
        # n=118: all NTR) have no ROC curve and no AUC. They are omitted here
        # and from the macro mean, but their cells remain in the pooled ROC.
        if sub["y_true"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(sub["y_true"], sub["P_TR"])
        auc_p = roc_auc_score(sub["y_true"], sub["P_TR"])
        per_patient_auc.append(auc_p)
        ax.plot(fpr, tpr, color=cmap(i % 10), linewidth=1.5, alpha=0.85,
                label=f"{patient} (AUC={auc_p:.2f})")
    ax.plot([0, 1], [0, 1], color=COLOR_CHANCE, linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate", **FONT_LABEL)
    ax.set_ylabel("True positive rate", **FONT_LABEL)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    return float(np.mean(per_patient_auc))


def _draw_pooled_roc(ax, oof_df):
    fpr, tpr, _ = roc_curve(oof_df["y_true"], oof_df["P_TR"])
    pooled_auc = roc_auc_score(oof_df["y_true"], oof_df["P_TR"])
    ax.plot(fpr, tpr, color=COLOR_POOLED, linewidth=2)
    ax.plot([0, 1], [0, 1], color=COLOR_CHANCE, linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate", **FONT_LABEL)
    ax.set_ylabel("True positive rate", **FONT_LABEL)
    return float(pooled_auc)


def plot_roc_macro(oof_df):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    macro_auc = _draw_per_patient_roc(ax, oof_df)
    ax.set_title(f"Random Forest, modified11genes\nPer-patient LOGO-CV ROC -- Macro AUC = {macro_auc:.3f}",
                 **FONT_TITLE)
    save_fig(fig, "roc_macro")


def plot_roc_pooled(oof_df):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    pooled_auc = _draw_pooled_roc(ax, oof_df)
    ax.set_title(f"Random Forest, modified11genes\nPooled LOGO-CV ROC -- Pooled AUC = {pooled_auc:.3f} "
                 f"(n={len(oof_df)} cells)", **FONT_TITLE)
    save_fig(fig, "roc_pooled")


def plot_roc_macro_vs_pooled(oof_df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    macro_auc = _draw_per_patient_roc(axes[0], oof_df)
    axes[0].set_title(f"Macro (per-patient)\nMacro AUC = {macro_auc:.3f}", fontsize=11, weight="bold")
    pooled_auc = _draw_pooled_roc(axes[1], oof_df)
    axes[1].set_title(f"Pooled (all cells combined)\nPooled AUC = {pooled_auc:.3f}", fontsize=11, weight="bold")
    fig.suptitle("Random Forest, modified11genes -- LOGO-CV ROC: macro vs. pooled", fontsize=13, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    save_fig(fig, "roc_macro_vs_pooled")


# =============================================================================
# Per-patient AUC summary
# =============================================================================
def plot_per_patient_auc_summary(metrics_df):
    # Single-class patients have auc = NaN (no per-patient AUC exists); they
    # are not plotted and not in the macro mean.
    n_dropped = int(metrics_df["auc"].isna().sum())
    df = (metrics_df.dropna(subset=["auc"])
          .sort_values("auc").reset_index(drop=True))
    macro_auc = df["auc"].mean()
    if n_dropped:
        print(f"  per_patient_auc_summary: {n_dropped} single-class patient(s) omitted")

    fig, ax = plt.subplots(figsize=(7, 5))
    y_pos = np.arange(len(df))
    sizes = 20 + 180 * (df["n_test"] / df["n_test"].max())
    ax.scatter(df["auc"], y_pos, s=sizes, color=COLOR_MACRO, edgecolor="black", linewidth=0.5, zorder=3)
    for yi, row in zip(y_pos, df.itertuples()):
        ax.text(row.auc + 0.012, yi, f"n={int(row.n_test)}", va="center", fontsize=8)
    ax.axvline(macro_auc, color="black", linestyle="--", linewidth=1.3,
               label=f"Macro AUC = {macro_auc:.3f}")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["held_out_patient"])
    ax.set_xlabel("Per-patient held-out AUC", **FONT_LABEL)
    # dynamic, data-driven range -- a hardcoded lower bound would silently
    # clip off-chart any patient whose AUC falls below it (as happened here
    # with TIPC301's AUC=0.20)
    ax.set_xlim(min(0.0, df["auc"].min() - 0.05), max(1.0, df["auc"].max()) + 0.05)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title("Random Forest, modified11genes -- per-patient LOGO-CV AUC\n"
                 "(dot size = held-out cell count; AUC is unweighted by cell count)", **FONT_TITLE)
    plt.tight_layout()
    save_fig(fig, "per_patient_auc_summary")


# =============================================================================
# Confusion matrix -- macro vs. pooled
# =============================================================================
def _macro_confusion(oof_df, threshold=0.5):
    mats = []
    for _, sub in oof_df.groupby("held_out_patient"):
        # normalize="true" divides by the row total, so a single-class patient
        # contributes a NaN row and would poison the mean. Skipped, to match
        # the macro AUC, which is also over the both-class patients only.
        if sub["y_true"].nunique() < 2:
            continue
        y_pred = (sub["P_TR"] >= threshold).astype(int)
        mats.append(confusion_matrix(sub["y_true"], y_pred, labels=[0, 1], normalize="true"))
    return np.mean(mats, axis=0)


def _pooled_confusion(oof_df, threshold=0.5):
    y_pred = (oof_df["P_TR"] >= threshold).astype(int)
    return confusion_matrix(oof_df["y_true"], y_pred, labels=[0, 1], normalize="true")


def _draw_confusion(ax, cm, title):
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    labels = ["NTR", "TR"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted", **FONT_LABEL)
    ax.set_ylabel("True", **FONT_LABEL)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=12)
    ax.set_title(title, fontsize=11, weight="bold")
    return im


def plot_confusion_matrix_macro(oof_df):
    cm = _macro_confusion(oof_df)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    im = _draw_confusion(ax, cm, "Macro-averaged\n(each patient's own confusion matrix, averaged unweighted)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalized rate")
    plt.tight_layout()
    save_fig(fig, "confusion_matrix_macro")


def plot_confusion_matrix_pooled(oof_df):
    cm = _pooled_confusion(oof_df)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    im = _draw_confusion(ax, cm, f"Pooled\n(all {len(oof_df)} held-out cells combined)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalized rate")
    plt.tight_layout()
    save_fig(fig, "confusion_matrix_pooled")


def plot_confusion_matrix_macro_vs_pooled(oof_df):
    cm_macro = _macro_confusion(oof_df)
    cm_pooled = _pooled_confusion(oof_df)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8))
    _draw_confusion(axes[0], cm_macro, "Macro-averaged")
    im1 = _draw_confusion(axes[1], cm_pooled, f"Pooled (n={len(oof_df)})")
    fig.colorbar(im1, ax=axes, fraction=0.035, pad=0.02, label="row-normalized rate")
    fig.suptitle("Random Forest, modified11genes -- confusion matrix at 0.5 threshold: macro vs. pooled",
                 fontsize=13, weight="bold")
    save_fig(fig, "confusion_matrix_macro_vs_pooled")


# =============================================================================
# Per-patient seed sensitivity (no pooling concern -- already patient-level)
# =============================================================================
def plot_per_patient_seed_sensitivity(seed_patient_df):
    # Single-class patients have auc = NaN at every seed -- nothing to plot.
    seed_patient_df = seed_patient_df.dropna(subset=["auc"])
    patient_order = (seed_patient_df.groupby("held_out_patient")["auc"].mean()
                      .sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(9, 5.5))
    rng = np.random.default_rng(0)
    for i, patient in enumerate(patient_order):
        vals = seed_patient_df[seed_patient_df["held_out_patient"] == patient]["auc"].values
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=COLOR_MACRO, alpha=0.85, s=45, zorder=3)
        if len(vals):
            ax.plot([i - 0.2, i + 0.2], [np.median(vals)] * 2, color="black", linewidth=1.5, zorder=4)
    ax.set_xticks(range(len(patient_order)))
    ax.set_xticklabels(patient_order, rotation=45, ha="right")
    ax.set_ylabel("Per-patient AUC across 5 seeds", **FONT_LABEL)
    ax.set_title("Random Forest, modified11genes -- per-patient AUC across 5 seeds\n"
                 "(dots = individual seed refits, black tick = median)", **FONT_TITLE)
    plt.tight_layout()
    save_fig(fig, "per_patient_seed_sensitivity")


# =============================================================================
# Production model in-sample fit check
# =============================================================================
def plot_production_fit_check(in_sample_df):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label, color, name in [(0, COLOR_NTR, "NTR"), (1, COLOR_TR, "TR")]:
        vals = in_sample_df.loc[in_sample_df["y_true"] == label, "P_TR"]
        ax.hist(vals, bins=40, range=(0, 1), alpha=0.6, color=color,
                label=f"{name} (n={len(vals)})", density=True)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted P(TR)", **FONT_LABEL)
    ax.set_ylabel("Density", **FONT_LABEL)
    ax.legend(fontsize=9)
    ax.set_title("Production model in-sample fit check\n"
                 f"(trained on all {in_sample_df['patient'].nunique()} patients; NOT a generalization "
                 "estimate -- see LOGO-CV results)",
                 **FONT_TITLE)
    plt.tight_layout()
    save_fig(fig, "production_fit_check")


# =============================================================================
# Orchestration
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Generate publication figures from training.py/production_model.py's saved outputs."
    )
    parser.add_argument("--results-dir", required=True,
                        help="Directory training.py wrote logo_cv_metrics.csv etc. to")
    parser.add_argument("--production-dir", required=True,
                        help="Directory production_model.py wrote in_sample_predictions.csv to")
    parser.add_argument("--figures-dir", required=True, help="Directory to write figures to")
    args = parser.parse_args()

    global RESULTS_DIR, PRODUCTION_DIR, FIGURES_DIR
    RESULTS_DIR = Path(args.results_dir)
    PRODUCTION_DIR = Path(args.production_dir)
    FIGURES_DIR = Path(args.figures_dir)

    metrics_df, oof_df, seed_patient_df, in_sample_df = load_data()

    plot_roc_macro(oof_df)
    plot_roc_pooled(oof_df)
    plot_roc_macro_vs_pooled(oof_df)

    plot_per_patient_auc_summary(metrics_df)

    plot_confusion_matrix_macro(oof_df)
    plot_confusion_matrix_pooled(oof_df)
    plot_confusion_matrix_macro_vs_pooled(oof_df)

    plot_per_patient_seed_sensitivity(seed_patient_df)

    plot_production_fit_check(in_sample_df)

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
