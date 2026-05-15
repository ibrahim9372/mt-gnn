# train/train_multi.py — Training loop for the Multi-Task GNN

import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from itertools import zip_longest
from torch.optim.lr_scheduler import ReduceLROnPlateau

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.gin_multi import get_multitask_model

os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)


def get_loss_fns(weighted=True):
    """Return dict of loss functions per task."""
    if weighted:
        # Tox21: pos_weight = num_negatives / num_positives ≈ 6008 / 250 = 24.0
        # This handles the severe class imbalance in Tox21 NR-AR
        tox_weight  = torch.tensor([config.TOX21_POS_WEIGHT], device=config.DEVICE)
        bbbp_weight = torch.tensor([config.BBBP_POS_WEIGHT],  device=config.DEVICE)
        return {
            "solubility"  : nn.MSELoss(),
            "toxicity"    : nn.BCEWithLogitsLoss(pos_weight=tox_weight),
            "permeability": nn.BCEWithLogitsLoss(pos_weight=bbbp_weight),
        }
    else:
        return {
            "solubility"  : nn.MSELoss(),
            "toxicity"    : nn.BCEWithLogitsLoss(),
            "permeability": nn.BCEWithLogitsLoss(),
        }


def multitask_train_epoch(model, loaders, optimizer, loss_fns):
    """
    One epoch of multi-task training with Kendall uncertainty weighting.
    """
    model.train()
    total_loss = 0
    n_steps    = 0
    task_losses = {t: 0.0 for t in ["solubility", "toxicity", "permeability"]}
    task_counts = {t: 0 for t in ["solubility", "toxicity", "permeability"]}
    
    log_vars = model.log_vars

    # zip_longest pads shorter loaders with None
    for batches in zip_longest(*[loaders[t] for t in
                                  ["solubility", "toxicity", "permeability"]]):
        sol_batch, tox_batch, perm_batch = batches
        optimizer.zero_grad()

        combined_loss = torch.tensor(0.0, device=config.DEVICE)
        valid_tasks   = 0

        task_map = [
            ("solubility",   sol_batch,  "regression"),
            ("toxicity",     tox_batch,  "classification"),
            ("permeability", perm_batch, "classification"),
        ]

        for i, (task_name, batch, task_type) in enumerate(task_map):
            if batch is None:
                continue
            batch = batch.to(config.DEVICE)

            pred = model(batch, task=task_name)
            y    = batch.y.squeeze(-1)
            mask = ~torch.isnan(y)

            if mask.sum() == 0:
                continue

            task_loss = loss_fns[task_name](pred[mask], y[mask])
            
            # Kendall loss weighting
            if task_type == "regression":
                weighted_loss = task_loss / (2 * torch.exp(log_vars[i])) + log_vars[i] / 2
            else:
                weighted_loss = task_loss / torch.exp(log_vars[i]) + log_vars[i] / 2
                
            combined_loss = combined_loss + weighted_loss
            
            task_losses[task_name] += weighted_loss.item()
            task_counts[task_name] += 1
            valid_tasks  += 1

        if valid_tasks == 0:
            continue

        combined_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += combined_loss.item()
        n_steps    += 1

    avg_total = total_loss / max(n_steps, 1)
    avg_tasks = {t: task_losses[t] / max(task_counts[t], 1) for t in task_losses}
    return avg_total, avg_tasks


@torch.no_grad()
def multitask_evaluate(model, loaders, loss_fns):
    """
    Evaluate MT-GNN on all three validation/test loaders.
    Returns dict of {task: (loss, preds, labels)}.
    """
    model.eval()
    results = {}

    task_types = {
        "solubility"  : "regression",
        "toxicity"    : "classification",
        "permeability": "classification",
    }

    for task_name, task_type in task_types.items():
        total_loss = 0
        n_batches  = 0
        all_preds  = []
        all_labels = []

        for batch in loaders[task_name]:
            batch = batch.to(config.DEVICE)
            pred  = model(batch, task=task_name)
            y     = batch.y.squeeze(-1)
            mask  = ~torch.isnan(y)

            if mask.sum() == 0:
                continue

            loss = loss_fns[task_name](pred[mask], y[mask])
            total_loss += loss.item()
            n_batches  += 1

            if task_type == "classification":
                all_preds.append(torch.sigmoid(pred[mask]).cpu().numpy())
            else:
                all_preds.append(pred[mask].cpu().numpy())

            all_labels.append(y[mask].cpu().numpy())

        avg_loss   = total_loss / max(n_batches, 1)
        all_preds  = np.concatenate(all_preds)  if all_preds  else np.array([])
        all_labels = np.concatenate(all_labels) if all_labels else np.array([])

        results[task_name] = (avg_loss, all_preds, all_labels)

    return results


def train_multitask(train_loaders, val_loaders, seed=42, verbose=True):
    """
    Full training loop for the Multi-Task GNN.

    Args:
        train_loaders: dict {task: DataLoader}
        val_loaders  : dict {task: DataLoader}
        seed         : random seed
        verbose      : print progress

    Returns:
        model, history (dict of loss lists per task)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model          = get_multitask_model()
    train_loss_fns = get_loss_fns(weighted=True)
    val_loss_fns   = get_loss_fns(weighted=False)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                  patience=15, threshold=1e-3, min_lr=1e-5)

    best_val_loss = float('inf')
    patience_ctr  = 0
    history       = {"train_loss": [], "val_loss": []}

    best_ckpt = os.path.join(config.CHECKPOINTS_DIR, f"multitask_seed{seed}.pt")

    if verbose:
        print(f"\n  Training MT-GNN | seed={seed}")

    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_tasks = multitask_train_epoch(
            model, train_loaders, optimizer, train_loss_fns)
        val_results = multitask_evaluate(model, val_loaders, val_loss_fns)

        # Combined val loss (sum of task losses)
        val_loss = sum(v[0] for v in val_results.values())
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience_ctr += 1

        if verbose and epoch % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            sol_loss  = val_results["solubility"][0]
            tox_loss  = val_results["toxicity"][0]
            perm_loss = val_results["permeability"][0]
            
            # Learnable weights (effective multipliers = exp(-log_var))
            eff_w = torch.exp(-model.log_vars).detach().cpu().numpy()
            
            print(f"    Epoch {epoch:3d} | lr={lr:.6f} | train_total={train_loss:.4f}")
            print(f"      [Uncertainty Weights] sol={eff_w[0]:.4f} tox={eff_w[1]:.4f} perm={eff_w[2]:.4f}")
            print(f"      [VAL Unweighted] sol={sol_loss:.4f} tox={tox_loss:.4f} perm={perm_loss:.4f} | p={patience_ctr}")

        if patience_ctr >= config.PATIENCE:
            if verbose:
                print(f"    Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(best_ckpt, map_location=config.DEVICE))
    if verbose:
        print(f"  Best combined val loss: {best_val_loss:.4f}")

    return model, history
