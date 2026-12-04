"""Explainable AI (XAI) engine using PyTorch Geometric's GNNExplainer.

Identifies high-risk test applicants (P(Default) >= 0.50), extracts their
2-hop computational subgraph, optimizes edge masks (ME) and feature masks (MX),
and reports the top 3 risk-driving node features and top 2 connected edges.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph

from src.data_pipeline import FEATURE_COLUMNS
from src.models import build_model
from src.train import create_neighbor_loader

logger = logging.getLogger(__name__)


@dataclass
class NodeExplanation:
    """Structured GNNExplainer output for a single high-risk applicant node."""

    node_idx: int
    sk_id_curr: Optional[int]
    default_prob: float
    true_label: int
    top_features: List[Tuple[str, float, float]]  # (name, mask_score, feature_val)
    top_edges: List[Tuple[int, int, float]]       # (u_global, v_global, edge_mask)
    subset_nodes: torch.Tensor
    sub_edge_index: torch.Tensor
    edge_mask: torch.Tensor
    node_mask: torch.Tensor
    sub_node_probs: torch.Tensor


@torch.no_grad()
def predict_test_probabilities(
    model: nn.Module,
    data: Data,
    batch_size: int = 512,
    num_neighbors: Optional[List[int]] = None,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute P(Default) for all nodes in `data.test_mask` (full-graph fast path)."""
    if num_neighbors is None:
        num_neighbors = [15, 10]

    model.eval()
    test_indices = torch.where(data.test_mask)[0]

    try:
        all_probs = model(
            data.x.to(device), data.edge_index.to(device)
        ).squeeze(-1)[test_indices.to(device)]
        return test_indices.cpu(), all_probs.cpu()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        logger.warning("Full-graph inference OOM; falling back to NeighborLoader.")

    loader = create_neighbor_loader(
        data=data,
        mask=test_indices,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
    )

    probs_list: List[torch.Tensor] = []
    for batch in loader:
        batch = batch.to(device)
        batch_probs = model(batch.x, batch.edge_index)[: batch.batch_size].squeeze(-1)
        probs_list.append(batch_probs.cpu())

    all_probs = torch.cat(probs_list, dim=0) if probs_list else torch.empty(0)
    return test_indices.cpu(), all_probs


def load_trained_model(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Restore a trained CreditGNN/MLP model from a checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        model_name=ckpt["model_name"],
        in_features=int(ckpt["in_features"]),
        hidden_dim=int(ckpt.get("hidden_dim", 32)),
        heads=int(ckpt.get("heads", 4)),
        dropout=float(ckpt.get("dropout", 0.3)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _extract_top_features(
    node_mask: torch.Tensor,
    target_local_idx: int,
    sub_x: torch.Tensor,
    feature_names: List[str],
    top_k: int = 3,
) -> List[Tuple[str, float, float]]:
    """Extract top-k node features from GNNExplainer's feature mask MX."""
    if node_mask.dim() == 2:
        scores = node_mask[target_local_idx].detach().cpu().numpy()
    elif node_mask.dim() == 1:
        scores = node_mask.detach().cpu().numpy()
    else:
        scores = node_mask.mean(dim=0).detach().cpu().numpy()

    target_vals = sub_x[target_local_idx].detach().cpu().numpy()
    ranked_idx = np.argsort(-scores)[:top_k]
    return [
        (feature_names[i], float(scores[i]), float(target_vals[i]))
        for i in ranked_idx
    ]


def _extract_top_edges(
    sub_edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    subset_nodes: torch.Tensor,
    top_k: int = 2,
) -> List[Tuple[int, int, float]]:
    """Extract top-k unique undirected connected edges from edge mask ME."""
    if sub_edge_index.numel() == 0 or edge_mask.numel() == 0:
        return []

    edge_scores: Dict[Tuple[int, int], float] = {}
    src_local = sub_edge_index[0].detach().cpu().tolist()
    dst_local = sub_edge_index[1].detach().cpu().tolist()
    scores = edge_mask.detach().cpu().tolist()
    subset_list = subset_nodes.detach().cpu().tolist()

    for u_loc, v_loc, score in zip(src_local, dst_local, scores):
        u_glob = int(subset_list[u_loc])
        v_glob = int(subset_list[v_loc])
        if u_glob == v_glob:
            continue
        key = (min(u_glob, v_glob), max(u_glob, v_glob))
        if key not in edge_scores or score > edge_scores[key]:
            edge_scores[key] = float(score)

    sorted_edges = sorted(
        edge_scores.items(), key=lambda item: item[1], reverse=True
    )[:top_k]
    return [(u, v, score) for (u, v), score in sorted_edges]


def explain_node(
    model: nn.Module,
    data: Data,
    node_idx: int,
    explainer_epochs: int = 200,
    num_hops: int = 2,
    device: torch.device | str = "cpu",
) -> NodeExplanation:
    """Run GNNExplainer on a single node's 2-hop subgraph."""
    model.eval()
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=node_idx,
        num_hops=num_hops,
        edge_index=data.edge_index,
        relabel_nodes=True,
    )

    target_local_idx = int(mapping.item())
    sub_x = data.x[subset].to(device)
    sub_edge_index_dev = sub_edge_index.to(device)

    with torch.no_grad():
        sub_probs = model(sub_x, sub_edge_index_dev).squeeze(-1).detach().cpu()
        target_prob = float(sub_probs[target_local_idx].item())

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=explainer_epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="binary_classification",
            task_level="node",
            return_type="probs",
        ),
    )

    explanation = explainer(
        x=sub_x,
        edge_index=sub_edge_index_dev,
        index=target_local_idx,
    )

    node_mask = (
        explanation.node_mask.detach().cpu()
        if getattr(explanation, "node_mask", None) is not None
        else torch.ones_like(sub_x.cpu())
    )
    edge_mask = (
        explanation.edge_mask.detach().cpu()
        if getattr(explanation, "edge_mask", None) is not None
        else torch.ones(sub_edge_index.size(1))
    )

    feature_names = list(getattr(data, "feature_names", FEATURE_COLUMNS))
    top_features = _extract_top_features(
        node_mask=node_mask,
        target_local_idx=target_local_idx,
        sub_x=sub_x,
        feature_names=feature_names,
        top_k=3,
    )
    top_edges = _extract_top_edges(
        sub_edge_index=sub_edge_index,
        edge_mask=edge_mask,
        subset_nodes=subset,
        top_k=2,
    )

    sk_id_curr = None
    if hasattr(data, "sk_id_curr"):
        sk_id_curr = int(data.sk_id_curr[node_idx].item())

    return NodeExplanation(
        node_idx=int(node_idx),
        sk_id_curr=sk_id_curr,
        default_prob=target_prob,
        true_label=int(data.y[node_idx].item()),
        top_features=top_features,
        top_edges=top_edges,
        subset_nodes=subset.cpu(),
        sub_edge_index=sub_edge_index.cpu(),
        edge_mask=edge_mask,
        node_mask=node_mask,
        sub_node_probs=sub_probs,
    )


def explain_high_risk_nodes(
    model: nn.Module,
    data: Data,
    risk_threshold: float = 0.50,
    max_nodes: int = 5,
    explainer_epochs: int = 200,
    device: Optional[str] = None,
) -> List[NodeExplanation]:
    """Identify high-risk test nodes (P(Default) >= 0.50) and explain them."""
    resolved_device = torch.device(
        device if device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(resolved_device)

    test_indices, test_probs = predict_test_probabilities(
        model=model, data=data, device=resolved_device
    )

    high_risk_mask = test_probs >= risk_threshold
    high_risk_indices = test_indices[high_risk_mask]
    high_risk_probs = test_probs[high_risk_mask]

    if high_risk_indices.numel() == 0:
        logger.warning(
            "No test nodes met P(Default) >= %.2f (max predicted prob=%.4f).",
            risk_threshold,
            float(test_probs.max().item()) if test_probs.numel() > 0 else 0.0,
        )
        return []

    # Rank highest-risk applicants first.
    order = torch.argsort(high_risk_probs, descending=True)[:max_nodes]
    selected_nodes = high_risk_indices[order].tolist()

    logger.info(
        "Found %d high-risk test nodes (P(Default) >= %.2f). Explaining top %d.",
        int(high_risk_indices.numel()),
        risk_threshold,
        len(selected_nodes),
    )

    explanations: List[NodeExplanation] = []
    for node_idx in selected_nodes:
        exp = explain_node(
            model=model,
            data=data,
            node_idx=int(node_idx),
            explainer_epochs=explainer_epochs,
            device=resolved_device,
        )
        explanations.append(exp)
        logger.info(
            "Node %d (SK_ID_CURR=%s) | P(Default)=%.4f | True=%d | "
            "Top 3 Features=%s | Top 2 Edges=%s",
            exp.node_idx,
            exp.sk_id_curr,
            exp.default_prob,
            exp.true_label,
            [(name, round(score, 4)) for name, score, _ in exp.top_features],
            [(u, v, round(score, 4)) for u, v, score in exp.top_edges],
        )

    return explanations
