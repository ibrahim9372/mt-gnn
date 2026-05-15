# config.py — Central configuration for all hyperparameters and settings

import torch

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Reproducibility ───────────────────────────────────────────────────────────
SEEDS = [42, 123, 7]          # 3 seeds (feasible in 24 hrs)

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_DIR        = "data/"
RESULTS_DIR     = "results/"
PLOTS_DIR       = "results/plots/"
CHECKPOINTS_DIR = "checkpoints/"

SPLIT_TYPE      = "scaffold"   # Bemis-Murcko scaffold split
TRAIN_RATIO     = 0.8
VAL_RATIO       = 0.1
TEST_RATIO      = 0.1

# ── Atom feature vocabulary size ──────────────────────────────────────────────
ATOM_FEATURE_DIM = 79          # one-hot atoms (44) + degree + charge + etc.
BOND_FEATURE_DIM = 10          # bond type (4) + ring (1) + conj (1) + stereo (4)

# ── Model ─────────────────────────────────────────────────────────────────────
HIDDEN_DIM      = 256
NUM_GIN_LAYERS  = 4
DROPOUT         = 0.3
MLP_HIDDEN_DIM  = 128

# ── Training ──────────────────────────────────────────────────────────────────
EPOCHS          = 100
PATIENCE        = 20           # early stopping patience
BATCH_SIZE      = 256          # RTX 5070 12GB can handle this
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-5

# ── Multi-task loss weights (handled by learnable uncertainty) ──────────────
# LOSS_WEIGHTS removed in favor of Kendall et al. (2018) weighting

# ── Class imbalance (Tox21 ~6% positive rate) ─────────────────────────────────
TOX21_POS_WEIGHT  = 24.0       # approx 6008/250 — upweights the positive class (4% positive)
BBBP_POS_WEIGHT   = 2.0        # mild imbalance

# ── W&B ───────────────────────────────────────────────────────────────────────
WANDB_PROJECT   = "mt-gnn-drug-discovery"
USE_WANDB       = False        # set True if you have a W&B account configured
