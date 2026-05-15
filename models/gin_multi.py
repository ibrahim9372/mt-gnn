# models/gin_multi.py — Multi-Task GNN (MT-GNN) model

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.gin_single import GATEncoder, build_mlp


class MultiTaskGNN(nn.Module):
    """
    Multi-Task GNN with a shared GIN encoder and three task-specific heads.

    Architecture:
        Shared 4-layer GIN encoder
            ↓
        Global mean pooling → 256-dim molecular embedding
            ↙           ↓            ↘
    Solubility      Toxicity      Permeability
    head (MSE)    head (BCE)      head (BCE)

    This implements the core hypothesis of the project: shared molecular
    representations improve prediction across all three properties.
    """

    def __init__(self,
                 in_dim     = config.ATOM_FEATURE_DIM,
                 hidden_dim = config.HIDDEN_DIM,
                 num_layers = config.NUM_GIN_LAYERS,
                 dropout    = config.DROPOUT):
        super().__init__()

        # ── Shared encoder (GAT with Attention Pooling) ────────────────────────
        self.encoder = GATEncoder(in_dim, hidden_dim, num_layers, dropout)
 
        # ── Kendall Uncertainty Weighting (Learnable log variances) ────────────
        # [0]: ESOL, [1]: Tox21, [2]: BBBP
        self.log_vars = nn.Parameter(torch.tensor([-1.0, 0.0, 0.0]))

        # ── Task-specific heads (256 → 128 → 1) ──────────────────────────────
        self.head_solubility   = build_mlp(hidden_dim, config.MLP_HIDDEN_DIM, 1, dropout)
        self.head_toxicity     = build_mlp(hidden_dim, config.MLP_HIDDEN_DIM, 1, dropout)
        self.head_permeability = build_mlp(hidden_dim, config.MLP_HIDDEN_DIM, 1, dropout)

    def forward(self, data, task=None):
        x          = data.x
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch

        # Feature dimension normalisation
        if x.shape[1] < config.ATOM_FEATURE_DIM:
            pad = torch.zeros(x.shape[0],
                              config.ATOM_FEATURE_DIM - x.shape[1],
                              device=x.device)
            x = torch.cat([x, pad], dim=1)
        elif x.shape[1] > config.ATOM_FEATURE_DIM:
            x = x[:, :config.ATOM_FEATURE_DIM]

        # Shared encoding
        embedding = self.encoder(x, edge_index, edge_attr, batch)    # [B, 256]

        # Task heads
        sol  = self.head_solubility(embedding).squeeze(-1)    # [B]
        tox  = self.head_toxicity(embedding).squeeze(-1)      # [B]
        perm = self.head_permeability(embedding).squeeze(-1)  # [B]

        if task == "solubility":
            return sol
        elif task == "toxicity":
            return tox
        elif task == "permeability":
            return perm
        else:
            return {"solubility": sol, "toxicity": tox, "permeability": perm}

    def get_embedding(self, data):
        """Return the shared molecular embedding (useful for interpretability)."""
        x          = data.x
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch

        if x.shape[1] < config.ATOM_FEATURE_DIM:
            pad = torch.zeros(x.shape[0],
                              config.ATOM_FEATURE_DIM - x.shape[1],
                              device=x.device)
            x = torch.cat([x, pad], dim=1)
        elif x.shape[1] > config.ATOM_FEATURE_DIM:
            x = x[:, :config.ATOM_FEATURE_DIM]

        return self.encoder(x, edge_index, edge_attr, batch)


def get_multitask_model():
    """Factory function to create the MT-GNN."""
    return MultiTaskGNN().to(config.DEVICE)
