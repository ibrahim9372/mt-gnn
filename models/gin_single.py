# models/gin_single.py — Single-Task GIN baseline model

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GlobalAttention

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_mlp(in_dim, hidden_dim, out_dim, dropout=0.3):
    """Helper to build a 2-layer MLP."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class GATEncoder(nn.Module):
    """
    4-layer Graph Attention Network (GAT) encoder.
    Consumes 10-dim bond features (edge_attr).
    Uses Global Attention Pooling for molecular embeddings.
    """

    def __init__(self,
                 in_dim    = config.ATOM_FEATURE_DIM,
                 hidden_dim= config.HIDDEN_DIM,
                 num_layers= config.NUM_GIN_LAYERS,
                 dropout   = config.DROPOUT):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(num_layers):
            input_dim = in_dim if i == 0 else hidden_dim
            # GATConv with edge features
            self.convs.append(GATConv(input_dim, hidden_dim, heads=1, 
                                      edge_dim=config.BOND_FEATURE_DIM))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Global Attention Pooling: MLP projects to attention score
        self.att_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.pool = GlobalAttention(self.att_mlp)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)

        # Global attention pooling [batch_size, hidden_dim]
        x = self.pool(x, batch)
        return x


class SingleTaskGNN(nn.Module):
    """
    Single-task GNN for one molecular property prediction task.
    task_type: 'regression' (ESOL) or 'classification' (Tox21, BBBP)
    """

    def __init__(self,
                 task_type  = "regression",
                 in_dim     = config.ATOM_FEATURE_DIM,
                 hidden_dim = config.HIDDEN_DIM,
                 num_layers = config.NUM_GIN_LAYERS,
                 dropout    = config.DROPOUT):
        super().__init__()

        self.task_type = task_type
        self.encoder   = GATEncoder(in_dim, hidden_dim, num_layers, dropout)

        # Prediction head: 256 → 128 → output
        self.head = build_mlp(hidden_dim, config.MLP_HIDDEN_DIM, 1, dropout)

    def forward(self, data):
        x          = data.x
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch

        # Feature dimension normalisation
        if x.shape[1] < config.ATOM_FEATURE_DIM:
            pad = torch.zeros(x.shape[0], config.ATOM_FEATURE_DIM - x.shape[1], device=x.device)
            x = torch.cat([x, pad], dim=1)
        elif x.shape[1] > config.ATOM_FEATURE_DIM:
            x = x[:, :config.ATOM_FEATURE_DIM]

        embedding = self.encoder(x, edge_index, edge_attr, batch)  # [B, 256]
        out       = self.head(embedding)                           # [B, 1]
        return out.squeeze(-1)                                     # [B]


def get_single_task_model(task_type="regression"):
    """Factory function to create a single-task GNN."""
    return SingleTaskGNN(task_type=task_type).to(config.DEVICE)
