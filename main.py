# main.py — End-to-end pipeline: data → EDA → train baselines → train MT-GNN → evaluate

import os
import sys
import json
import numpy as np
import torch

import config
from data.dataset  import (load_esol, load_tox21, load_bbbp,
                            build_multitask_graphs, get_dataloaders,
                            dc_dataset_to_graphs)
from data.eda      import run_eda
from train.train_single import train_single_task
from train.train_multi  import train_multitask, multitask_evaluate, get_loss_fns
from train.train_single import evaluate as single_evaluate, get_loss_fn
from evaluate.metrics   import (
    compute_regression_metrics, compute_classification_metrics,
    aggregate_metrics, build_results_table,
    plot_learning_curves, plot_roc_curves, plot_pr_curves,
    paired_ttest,
)
from torch_geometric.loader import DataLoader

os.makedirs(config.DATA_DIR,        exist_ok=True)
os.makedirs(config.RESULTS_DIR,     exist_ok=True)
os.makedirs(config.PLOTS_DIR,       exist_ok=True)
os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# W&B (optional)
# ──────────────────────────────────────────────────────────────────────────────
if config.USE_WANDB:
    import wandb
    wandb.init(project=config.WANDB_PROJECT, config={
        "seeds"       : config.SEEDS,
        "epochs"      : config.EPOCHS,
        "batch_size"  : config.BATCH_SIZE,
        "hidden_dim"  : config.HIDDEN_DIM,
        "gin_layers"  : config.NUM_GIN_LAYERS,
        "lr"          : config.LEARNING_RATE,
    })


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load Data
# ──────────────────────────────────────────────────────────────────────────────
def load_all_data():
    print("\n" + "="*60)
    print("STEP 1: Loading Datasets")
    print("="*60)

    esol_tasks,  esol_splits  = load_esol()[0],  load_esol()[1:]
    tox21_tasks, tox21_splits = load_tox21()[0], load_tox21()[1:]
    bbbp_tasks,  bbbp_splits  = load_bbbp()[0],  load_bbbp()[1:]

    return esol_splits, tox21_splits, bbbp_splits


def build_graph_splits(esol_splits, tox21_splits, bbbp_splits):
    """Build PyG graph lists for all splits."""
    print("\nBuilding molecular graphs...")

    graph_splits = {}
    for split in ["train", "val", "test"]:
        idx = {"train": 0, "val": 1, "test": 2}[split]
        print(f"\n  Split: {split}")
        graph_splits[split] = {
            "solubility"  : dc_dataset_to_graphs(esol_splits[idx],  task_idx=0,
                                                 task_type="regression"),
            "toxicity"    : dc_dataset_to_graphs(tox21_splits[idx], task_idx=0,
                                                 task_type="classification"),
            "permeability": dc_dataset_to_graphs(bbbp_splits[idx],  task_idx=0,
                                                 task_type="classification"),
        }

    return graph_splits


def make_loaders(graph_splits, split, shuffle=True):
    return {
        task: DataLoader(graph_splits[split][task],
                         batch_size=config.BATCH_SIZE,
                         shuffle=shuffle)
        for task in ["solubility", "toxicity", "permeability"]
    }


# ──────────────────────────────────────────────────────────────────────────────
# 2. Run EDA
# ──────────────────────────────────────────────────────────────────────────────
def run_eda_step():
    print("\n" + "="*60)
    print("STEP 2: Exploratory Data Analysis")
    print("="*60)
    run_eda()


# ──────────────────────────────────────────────────────────────────────────────
# 3. Train Single-Task Baselines
# ──────────────────────────────────────────────────────────────────────────────
TASK_CONFIGS = {
    "solubility"  : "regression",
    "toxicity"    : "classification",
    "permeability": "classification",
}


def run_single_task_training(graph_splits):
    print("\n" + "="*60)
    print("STEP 3: Single-Task GNN Baselines")
    print("="*60)

    # Per-seed storage: { task: [ {metric: val, ...}, ... ] }
    single_metrics_per_seed = {t: [] for t in TASK_CONFIGS}
    single_preds_labels     = {t: [] for t in TASK_CONFIGS}
    single_histories        = {t: [] for t in TASK_CONFIGS}

    for seed in config.SEEDS:
        print(f"\n--- Seed {seed} ---")
        for task_name, task_type in TASK_CONFIGS.items():
            train_loader = DataLoader(graph_splits["train"][task_name],
                                      batch_size=config.BATCH_SIZE, shuffle=True)
            val_loader   = DataLoader(graph_splits["val"][task_name],
                                      batch_size=config.BATCH_SIZE, shuffle=False)
            test_loader  = DataLoader(graph_splits["test"][task_name],
                                      batch_size=config.BATCH_SIZE, shuffle=False)

            model, tr_losses, val_losses = train_single_task(
                task_name, task_type, train_loader, val_loader,
                seed=seed, verbose=True)

            single_histories[task_name].append(
                {"train": tr_losses, "val": val_losses})

            # Evaluate on test set (unweighted loss for fair metric comparison)
            loss_fn = get_loss_fn(task_type, task_name, weighted=False)
            _, preds, labels = single_evaluate(model, test_loader,
                                               loss_fn, task_type)

            single_preds_labels[task_name].append((preds, labels))

            if task_type == "regression":
                m = compute_regression_metrics(preds, labels)
            else:
                m = compute_classification_metrics(preds, labels)

            single_metrics_per_seed[task_name].append(m)
            print(f"  Test metrics ({task_name}, seed={seed}): {m}")

    # Aggregate across seeds
    single_agg = {
        task: aggregate_metrics(metrics)
        for task, metrics in single_metrics_per_seed.items()
    }

    return single_agg, single_preds_labels, single_histories


# ──────────────────────────────────────────────────────────────────────────────
# 4. Train MT-GNN
# ──────────────────────────────────────────────────────────────────────────────
def run_multitask_training(graph_splits):
    print("\n" + "="*60)
    print("STEP 4: Multi-Task GNN (MT-GNN)")
    print("="*60)

    multi_metrics_per_seed = {t: [] for t in TASK_CONFIGS}
    multi_preds_labels     = {t: [] for t in TASK_CONFIGS}
    multi_histories        = []
    loss_fns               = get_loss_fns(weighted=False)

    for seed in config.SEEDS:
        print(f"\n--- Seed {seed} ---")

        train_loaders = make_loaders(graph_splits, "train", shuffle=True)
        val_loaders   = make_loaders(graph_splits, "val",   shuffle=False)
        test_loaders  = make_loaders(graph_splits, "test",  shuffle=False)

        model, history = train_multitask(train_loaders, val_loaders,
                                         seed=seed, verbose=True)
        multi_histories.append(history)

        # Evaluate on test set
        test_results = multitask_evaluate(model, test_loaders, loss_fns)

        for task_name, task_type in TASK_CONFIGS.items():
            _, preds, labels = test_results[task_name]
            multi_preds_labels[task_name].append((preds, labels))

            if task_type == "regression":
                m = compute_regression_metrics(preds, labels)
            else:
                m = compute_classification_metrics(preds, labels)

            multi_metrics_per_seed[task_name].append(m)
            print(f"  Test metrics ({task_name}, seed={seed}): {m}")

    multi_agg = {
        task: aggregate_metrics(metrics)
        for task, metrics in multi_metrics_per_seed.items()
    }

    return multi_agg, multi_preds_labels, multi_histories


# ──────────────────────────────────────────────────────────────────────────────
# 5. Results & Visualisation
# ──────────────────────────────────────────────────────────────────────────────
def run_evaluation(single_agg, multi_agg,
                   single_preds_labels, multi_preds_labels,
                   single_histories, multi_histories):

    print("\n" + "="*60)
    print("STEP 5: Results & Visualisation")
    print("="*60)

    # Results table
    build_results_table(single_agg, multi_agg)

    # Statistical significance (paired t-test across seeds)
    print("\n--- Statistical Significance (paired t-test) ---")
    for task_name, task_type in TASK_CONFIGS.items():
        metric_key = "RMSE" if task_type == "regression" else "ROC-AUC"
        single_scores = [m[metric_key]
                         for m in [compute_regression_metrics(*pl)
                                   if task_type == "regression"
                                   else compute_classification_metrics(*pl)
                                   for pl in single_preds_labels[task_name]]]
        multi_scores  = [m[metric_key]
                         for m in [compute_regression_metrics(*pl)
                                   if task_type == "regression"
                                   else compute_classification_metrics(*pl)
                                   for pl in multi_preds_labels[task_name]]]
        t, p = paired_ttest(single_scores, multi_scores)
        sig  = "✓ significant" if p < 0.05 else "✗ not significant"
        print(f"  {task_name} ({metric_key}): t={t:.3f}, p={p:.4f} [{sig}]")

    # Learning curves
    print("\n--- Plotting Learning Curves ---")
    for task_name in TASK_CONFIGS:
        plot_learning_curves(
            single_histories[task_name],
            multi_histories[0],           # plot first seed for MT-GNN
            task_name
        )

    # ROC and PR curves for classification tasks
    print("\n--- Plotting ROC / PR Curves ---")
    for task_name in ["toxicity", "permeability"]:
        plot_roc_curves(single_preds_labels[task_name],
                        multi_preds_labels[task_name],
                        task_name)
        plot_pr_curves(single_preds_labels[task_name],
                       multi_preds_labels[task_name],
                       task_name)

    # Save raw aggregated metrics to JSON
    all_results = {
        "single_task": {t: {k: v for k, v in m.items()}
                        for t, m in single_agg.items()},
        "multitask"  : {t: {k: v for k, v in m.items()}
                        for t, m in multi_agg.items()},
    }
    json_path = os.path.join(config.RESULTS_DIR, "all_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to: {json_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\nDevice: {config.DEVICE}")
    print(f"Seeds : {config.SEEDS}")
    print(f"Epochs: {config.EPOCHS} (with early stopping, patience={config.PATIENCE})")
    print(f"Batch : {config.BATCH_SIZE}")

    # Step 1: Load data
    esol_splits, tox21_splits, bbbp_splits = load_all_data()
    graph_splits = build_graph_splits(esol_splits, tox21_splits, bbbp_splits)

    # Step 2: EDA
    run_eda_step()

    # Step 3: Single-task baselines
    single_agg, single_preds_labels, single_histories = \
        run_single_task_training(graph_splits)

    # Step 4: MT-GNN
    multi_agg, multi_preds_labels, multi_histories = \
        run_multitask_training(graph_splits)

    # Step 5: Results & plots
    run_evaluation(single_agg, multi_agg,
                   single_preds_labels, multi_preds_labels,
                   single_histories, multi_histories)

    print("\n" + "="*60)
    print("ALL DONE. Check results/ and results/plots/ for outputs.")
    print("="*60)

    if config.USE_WANDB:
        wandb.finish()
