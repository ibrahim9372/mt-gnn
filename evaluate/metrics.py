# evaluate/metrics.py — Evaluation metrics, result tables, and ROC curve plots

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    roc_auc_score, average_precision_score,
    f1_score, precision_recall_curve, roc_curve,
)
from scipy import stats

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

os.makedirs(config.PLOTS_DIR,   exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)


# ── Per-task metric computation ───────────────────────────────────────────────

def compute_regression_metrics(preds, labels):
    """RMSE and MAE for regression tasks."""
    rmse = np.sqrt(mean_squared_error(labels, preds))
    mae  = mean_absolute_error(labels, preds)
    return {"RMSE": rmse, "MAE": mae}


def compute_classification_metrics(preds_prob, labels):
    """ROC-AUC, PR-AUC, F1 for classification tasks."""
    # Binary predictions at 0.5 threshold
    preds_bin = (preds_prob >= 0.5).astype(int)

    try:
        roc_auc = roc_auc_score(labels, preds_prob)
    except ValueError:
        roc_auc = float('nan')

    try:
        pr_auc = average_precision_score(labels, preds_prob)
    except ValueError:
        pr_auc = float('nan')

    try:
        f1 = f1_score(labels, preds_bin, zero_division=0)
    except ValueError:
        f1 = float('nan')

    # Cost metric: FN costs 10x FP (drug screening scenario)
    tn = np.sum((preds_bin == 0) & (labels == 0))
    fp = np.sum((preds_bin == 1) & (labels == 0))
    fn = np.sum((preds_bin == 0) & (labels == 1))
    tp = np.sum((preds_bin == 1) & (labels == 1))
    cost_per_1000 = ((fp * 1 + fn * 10) / max(len(labels), 1)) * 1000

    return {
        "ROC-AUC"       : roc_auc,
        "PR-AUC"        : pr_auc,
        "F1"            : f1,
        "Cost/1000"     : cost_per_1000,
    }


def aggregate_metrics(metrics_per_seed):
    """Compute mean ± std across seeds."""
    keys   = metrics_per_seed[0].keys()
    result = {}
    for k in keys:
        vals = [m[k] for m in metrics_per_seed if not np.isnan(m[k])]
        result[k] = {
            "mean": np.mean(vals),
            "std" : np.std(vals),
        }
    return result


# ── Statistical significance ──────────────────────────────────────────────────

def paired_ttest(single_scores, multi_scores):
    """
    Paired t-test between single-task and multi-task model scores.
    Returns t-statistic and p-value.
    """
    t_stat, p_val = stats.ttest_rel(single_scores, multi_scores)
    return t_stat, p_val


# ── Results table ─────────────────────────────────────────────────────────────

def build_results_table(single_results, multi_results):
    """
    Build a comparison DataFrame.
    single_results: dict {task: aggregated_metrics}
    multi_results:  dict {task: aggregated_metrics}
    """
    rows = []

    # Solubility (regression)
    for model_name, res in [("Single-Task GNN", single_results),
                             ("MT-GNN (Ours)",   multi_results)]:
        sol = res["solubility"]
        tox = res["toxicity"]
        per = res["permeability"]

        rows.append({
            "Model"          : model_name,
            "ESOL RMSE ↓"   : f"{sol['RMSE']['mean']:.4f} ± {sol['RMSE']['std']:.4f}",
            "ESOL MAE ↓"    : f"{sol['MAE']['mean']:.4f} ± {sol['MAE']['std']:.4f}",
            "Tox21 ROC-AUC ↑": f"{tox['ROC-AUC']['mean']:.4f} ± {tox['ROC-AUC']['std']:.4f}",
            "Tox21 PR-AUC ↑" : f"{tox['PR-AUC']['mean']:.4f} ± {tox['PR-AUC']['std']:.4f}",
            "BBBP ROC-AUC ↑" : f"{per['ROC-AUC']['mean']:.4f} ± {per['ROC-AUC']['std']:.4f}",
            "BBBP PR-AUC ↑"  : f"{per['PR-AUC']['mean']:.4f} ± {per['PR-AUC']['std']:.4f}",
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(config.RESULTS_DIR, "results_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults table saved to: {csv_path}")
    print(df.to_string(index=False))
    return df


# ── Learning curves ───────────────────────────────────────────────────────────

def plot_learning_curves(single_histories, multi_history, task_name):
    """Plot train/val loss curves for single vs multi-task."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Single-task
    for i, hist in enumerate(single_histories):
        axes[0].plot(hist["train"], alpha=0.6, label=f"seed {i} train")
        axes[0].plot(hist["val"],   alpha=0.6, linestyle='--', label=f"seed {i} val")
    axes[0].set_title(f"Single-Task GNN — {task_name}", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)

    # Multi-task
    axes[1].plot(multi_history["train_loss"], label="train", color="#4C72B0")
    axes[1].plot(multi_history["val_loss"],   label="val",   color="#DD8452",
                 linestyle='--')
    axes[1].set_title("MT-GNN — Combined Loss", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Combined Loss")
    axes[1].legend()

    plt.tight_layout()
    fname = os.path.join(config.PLOTS_DIR, f"learning_curves_{task_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Learning curves saved: {fname}")


# ── ROC Curves ────────────────────────────────────────────────────────────────

def plot_roc_curves(single_preds_labels, multi_preds_labels, task_name):
    """
    Plot ROC curves comparing single-task vs MT-GNN.
    preds_labels: list of (preds_prob, labels) per seed
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    # Single-task
    for i, (preds, labels) in enumerate(single_preds_labels):
        fpr, tpr, _ = roc_curve(labels, preds)
        auc          = roc_auc_score(labels, preds)
        ax.plot(fpr, tpr, alpha=0.5, color="#DD8452",
                label=f"Single seed {i} (AUC={auc:.3f})")

    # MT-GNN
    for i, (preds, labels) in enumerate(multi_preds_labels):
        fpr, tpr, _ = roc_curve(labels, preds)
        auc          = roc_auc_score(labels, preds)
        ax.plot(fpr, tpr, alpha=0.8, color="#4C72B0",
                label=f"MT-GNN seed {i} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves — {task_name}", fontsize=14)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()

    fname = os.path.join(config.PLOTS_DIR, f"roc_{task_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  ROC curve saved: {fname}")


def plot_pr_curves(single_preds_labels, multi_preds_labels, task_name):
    """Precision-Recall curves (especially important for imbalanced Tox21)."""
    fig, ax = plt.subplots(figsize=(7, 6))

    for i, (preds, labels) in enumerate(single_preds_labels):
        prec, rec, _ = precision_recall_curve(labels, preds)
        ap = average_precision_score(labels, preds)
        ax.plot(rec, prec, alpha=0.5, color="#DD8452",
                label=f"Single seed {i} (AP={ap:.3f})")

    for i, (preds, labels) in enumerate(multi_preds_labels):
        prec, rec, _ = precision_recall_curve(labels, preds)
        ap = average_precision_score(labels, preds)
        ax.plot(rec, prec, alpha=0.8, color="#4C72B0",
                label=f"MT-GNN seed {i} (AP={ap:.3f})")

    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curves — {task_name}", fontsize=14)
    ax.legend(fontsize=8)
    plt.tight_layout()

    fname = os.path.join(config.PLOTS_DIR, f"pr_{task_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  PR curve saved: {fname}")
