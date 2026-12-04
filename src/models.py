"""Neural network architectures for credit default risk prediction.

Includes:
- `CreditMLP`: Baseline 2-layer Multi-Layer Perceptron (ignores graph structure).
- `CreditGCN`: Baseline 2-layer Graph Convolutional Network.
- `CreditGAT`: Primary 2-layer Graph Attention Network with 4 attention heads
  in layer 1 (32 dims/head -> 128 dims), ELU activation, and a single-head
  output projection returning default probabilities P(Default) in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv


class CreditMLP(nn.Module):
    """Baseline MLP operating purely on applicant tabular features."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward_logits(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute raw pre-sigmoid default risk logits of shape `[N, 1]`."""
        return self.net(x)

    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return default probabilities P(Default) in [0, 1]."""
        return torch.sigmoid(self.forward_logits(x, edge_index))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Forward pass returning probabilities (or raw logits if requested)."""
        logits = self.forward_logits(x, edge_index)
        return logits if return_logits else torch.sigmoid(logits)

    def forward_batch(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None,
        num_seed_nodes: int,
        num_hop1_nodes: int | None = None,
        return_logits: bool = True,
    ) -> torch.Tensor:
        """Mini-batch fast path evaluating only the target seed nodes."""
        return self.forward(x[:num_seed_nodes], return_logits=return_logits)


class CreditGCN(nn.Module):
    """Baseline 2-layer Graph Convolutional Network for credit risk."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, 1)

    def forward_logits(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Compute raw pre-sigmoid default risk logits of shape `[N, 1]`."""
        h = self.conv1(x, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)

    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return default probabilities P(Default) in [0, 1]."""
        return torch.sigmoid(self.forward_logits(x, edge_index))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Forward pass returning probabilities (or raw logits if requested)."""
        logits = self.forward_logits(x, edge_index)
        return logits if return_logits else torch.sigmoid(logits)


class CreditGAT(nn.Module):
    """2-Layer Graph Attention Network for explainable credit risk scoring.

    Architecture:
    - Layer 1: `GATConv(in_features, hidden_dim=32, heads=4, dropout=0.3)` + ELU
      producing `32 * 4 = 128`-dimensional node embeddings.
    - Layer 2: `GATConv(128, out_features=1, heads=1, concat=False)` projecting
      to a scalar default risk logit per applicant.
    - Predictor: Sigmoid activation returning `P(Default) in [0, 1]`.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 32,
        heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout = dropout

        self.conv1 = GATConv(
            in_channels=in_features,
            out_channels=hidden_dim,
            heads=heads,
            dropout=dropout,
            concat=True,
        )
        self.conv2 = GATConv(
            in_channels=hidden_dim * heads,
            out_channels=1,
            heads=1,
            dropout=dropout,
            concat=False,
        )

    def forward_logits(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Compute raw pre-sigmoid default risk logits of shape `[N, 1]`."""
        h = self.conv1(x, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.conv2(h, edge_index)
        return logits

    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return default probabilities P(Default) in [0, 1]."""
        return torch.sigmoid(self.forward_logits(x, edge_index))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Forward pass returning Sigmoid probabilities (or raw logits)."""
        logits = self.forward_logits(x, edge_index)
        return logits if return_logits else torch.sigmoid(logits)

    def forward_batch(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        num_seed_nodes: int,
        num_hop1_nodes: int | None = None,
        return_logits: bool = True,
    ) -> torch.Tensor:
        """Optimized 2-hop bipartite forward pass for NeighborLoader batches.

        Mathematically equivalent to `forward(x, edge_index)[:num_seed_nodes]`,
        restricting Layer 1 destination outputs to `[0 : num_hop1_nodes]` and
        Layer 2 message passing to edges targeting `[0 : num_seed_nodes]`.
        """
        if edge_index.numel() > 0:
            max_dst = int(edge_index[1].max().item()) + 1
            dst_limit = max(num_hop1_nodes or 0, max_dst, num_seed_nodes)
            l2_mask = edge_index[1] < num_seed_nodes
            l2_edge_index = edge_index[:, l2_mask]
        else:
            dst_limit = num_seed_nodes
            l2_edge_index = edge_index

        h = self.conv1((x, x[:dst_limit]), edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.conv2((h, h[:num_seed_nodes]), l2_edge_index)
        return logits if return_logits else torch.sigmoid(logits)


def build_model(
    model_name: str,
    in_features: int,
    hidden_dim: int = 32,
    heads: int = 4,
    dropout: float = 0.3,
) -> nn.Module:
    """Factory function to instantiate `gat`, `gcn`, or `mlp` models."""
    name = model_name.lower()
    if name == "gat":
        return CreditGAT(
            in_features=in_features,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
        )
    if name == "gcn":
        return CreditGCN(
            in_features=in_features,
            hidden_dim=hidden_dim * heads,
            dropout=dropout,
        )
    if name == "mlp":
        return CreditMLP(
            in_features=in_features,
            hidden_dim=hidden_dim * heads,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model_name='{model_name}'. Choose gat, gcn, or mlp.")
