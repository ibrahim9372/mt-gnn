# train/train_single.py — Training loop for single-task GIN baselines

import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.gin_single import get_single_task_model

os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR,     exist_ok=True)


def get_loss_fn(task_type, task_name, weighted=True):
    """Return appropriate loss function per task."""
    if task_type == "regression":
        return nn.MSELoss()
    elif task_name == "toxicity":
        if weighted:
            # pos_weight = num_negatives / num_positives ≈ 6008 / 250 = 24.0
            # This handles the severe class imbalance in Tox21 NR-AR
            pos_weight = torch.tensor([config.TOX21_POS_WEIGHT],
                                      device=config.DEVICE)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            return nn.BCEWithLogitsLoss()
    else:  # permeability
        if weighted:
            pos_weight = torch.tensor([config.BBBP_POS_WEIGHT],
                                      device=config.DEVICE)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            return nn.BCEWithLogitsLoss()


def train_epoch(model, loader, optimizer, loss_fn, task_type):
    model.train()
    total_loss = 0
    n_batches  = 0

    for batch in loader:
        batch = batch.to(config.DEVICE)
        optimizer.zero_grad()

        pred = model(batch)
        y    = batch.y.squeeze(-1)

        # Filter NaN labels
        mask = ~torch.isnan(y)
        if mask.sum() == 0:
            continue

        loss = loss_fn(pred[mask], y[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, loss_fn, task_type):
    model.eval()
    total_loss  = 0
    n_batches   = 0
    all_preds   = []
    all_labels  = []

    for batch in loader:
        batch = batch.to(config.DEVICE)
        pred  = model(batch)
        y     = batch.y.squeeze(-1)

        mask = ~torch.isnan(y)
        if mask.sum() == 0:
            continue

        loss = loss_fn(pred[mask], y[mask])
        total_loss += loss.item()
        n_batches  += 1

        if task_type == "classification":
            preds_prob = torch.sigmoid(pred[mask])
            all_preds.append(preds_prob.cpu().numpy())
        else:
            all_preds.append(pred[mask].cpu().numpy())

        all_labels.append(y[mask].cpu().numpy())

    avg_loss   = total_loss / max(n_batches, 1)
    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    return avg_loss, all_preds, all_labels


def train_single_task(task_name, task_type, train_loader, val_loader,
                      seed=42, verbose=True):
    """
    Full training loop for one single-task GNN baseline.

    Args:
        task_name   : 'solubility' | 'toxicity' | 'permeability'
        task_type   : 'regression' | 'classification'
        train_loader: PyG DataLoader for training set
        val_loader  : PyG DataLoader for validation set
        seed        : random seed
        verbose     : print progress

    Returns:
        model, train_losses, val_losses
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model         = get_single_task_model(task_type=task_type)
    train_loss_fn = get_loss_fn(task_type, task_name, weighted=True)
    val_loss_fn   = get_loss_fn(task_type, task_name, weighted=False)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=40, T_mult=1, eta_min=1e-6)

    best_val_loss = float('inf')
    patience_ctr  = 0
    train_losses  = []
    val_losses    = []

    best_ckpt = os.path.join(config.CHECKPOINTS_DIR,
                             f"single_{task_name}_seed{seed}.pt")

    if verbose:
        print(f"\n  Training single-task GNN: {task_name} | seed={seed}")

    for epoch in range(1, config.EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer,
                                 train_loss_fn, task_type)
        scheduler.step()
        val_loss, _, _ = evaluate(model, val_loader, val_loss_fn, task_type)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience_ctr += 1

        if verbose and epoch % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"    Epoch {epoch:3d} | lr={lr:.6f} | "
                  f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                  f"patience={patience_ctr}/{config.PATIENCE}")

        if patience_ctr >= config.PATIENCE:
            if verbose:
                print(f"    Early stopping at epoch {epoch}")
            break

    # Reload best checkpoint
    model.load_state_dict(torch.load(best_ckpt, map_location=config.DEVICE))
    if verbose:
        print(f"  Best val loss: {best_val_loss:.4f}")

    return model, train_losses, val_losses
