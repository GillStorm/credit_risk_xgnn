"""NetworkX + Matplotlib visualization of 2-hop credit risk explanation subgraphs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for CLI and server runs.
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

from src.explain import NodeExplanation

logger = logging.getLogger(__name__)


def plot_risk_subgraph(
    explanation: NodeExplanation,
    output_path: str | Path,
    high_risk_threshold: float = 0.50,
    edge_risk_quantile: float = 0.70,
) -> Path:
    """Plot and save the 2-hop risk subgraph, highlighting high-risk edges in red.

    Args:
        explanation: `NodeExplanation` returned by `src.explain.explain_node`.
        output_path: Destination `.png` file path.
        high_risk_threshold: Node probability threshold to color neighbors red/orange.
        edge_risk_quantile: Quantile above which edges are treated as high-risk
            (in addition to the top-2 GNNExplainer edges).

    Returns:
        Path to the saved visualization image.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    subset_list = explanation.subset_nodes.tolist()
    node_prob_map: Dict[int, float] = {
        int(global_id): float(prob)
        for global_id, prob in zip(subset_list, explanation.sub_node_probs.tolist())
    }

    graph = nx.Graph()
    for global_id in subset_list:
        graph.add_node(int(global_id), risk=node_prob_map.get(int(global_id), 0.0))

    # Collapse directed edges into unique undirected edges keeping max ME weight.
    edge_weights: Dict[Tuple[int, int], float] = {}
    src_local = explanation.sub_edge_index[0].tolist()
    dst_local = explanation.sub_edge_index[1].tolist()
    masks = explanation.edge_mask.tolist()

    for u_loc, v_loc, score in zip(src_local, dst_local, masks):
        u_glob = int(subset_list[u_loc])
        v_glob = int(subset_list[v_loc])
        if u_glob == v_glob:
            continue
        key = (min(u_glob, v_glob), max(u_glob, v_glob))
        if key not in edge_weights or score > edge_weights[key]:
            edge_weights[key] = float(score)

    for (u, v), weight in edge_weights.items():
        graph.add_edge(u, v, weight=weight)

    top_edge_keys: Set[Tuple[int, int]] = {
        (min(u, v), max(u, v)) for u, v, _ in explanation.top_edges
    }
    all_weights = list(edge_weights.values())
    weight_cutoff = (
        float(sorted(all_weights)[int(len(all_weights) * edge_risk_quantile)])
        if all_weights
        else 1.0
    )

    fig, ax = plt.subplots(figsize=(11, 8))
    pos = nx.spring_layout(graph, seed=42, k=0.9)

    # Separate nodes into target applicant, high-risk neighbors, and lower-risk neighbors.
    target = explanation.node_idx
    high_risk_neighbors = [
        n
        for n in graph.nodes()
        if n != target and node_prob_map.get(n, 0.0) >= high_risk_threshold
    ]
    low_risk_neighbors = [
        n
        for n in graph.nodes()
        if n != target and node_prob_map.get(n, 0.0) < high_risk_threshold
    ]

    # Classify edges: highlight top-2 / high-importance connections in red.
    high_risk_edges = []
    normal_edges = []
    high_risk_widths = []
    normal_widths = []

    for u, v, data_dict in graph.edges(data=True):
        key = (min(u, v), max(u, v))
        w = float(data_dict.get("weight", 0.0))
        is_high_risk_edge = key in top_edge_keys or (
            w >= weight_cutoff
            and (
                node_prob_map.get(u, 0.0) >= high_risk_threshold
                or node_prob_map.get(v, 0.0) >= high_risk_threshold
            )
        )
        if is_high_risk_edge:
            high_risk_edges.append((u, v))
            high_risk_widths.append(2.0 + 3.5 * w)
        else:
            normal_edges.append((u, v))
            normal_widths.append(0.8 + 1.5 * w)

    if normal_edges:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=normal_edges,
            width=normal_widths,
            edge_color="#94a3b8",
            alpha=0.55,
            ax=ax,
        )
    if high_risk_edges:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=high_risk_edges,
            width=high_risk_widths,
            edge_color="#dc2626",
            alpha=0.90,
            ax=ax,
        )

    if low_risk_neighbors:
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=low_risk_neighbors,
            node_color="#3b82f6",
            node_size=360,
            edgecolors="#1e3a8a",
            linewidths=1.0,
            ax=ax,
        )
    if high_risk_neighbors:
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=high_risk_neighbors,
            node_color="#f97316",
            node_size=440,
            edgecolors="#9a3412",
            linewidths=1.4,
            ax=ax,
        )
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=[target],
        node_color="#dc2626",
        node_size=720,
        edgecolors="#450a0a",
        linewidths=2.2,
        ax=ax,
    )

    labels = {
        n: f"{n}\n({node_prob_map.get(n, 0.0):.2f})"
        for n in graph.nodes()
    }
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=8,
        font_weight="bold",
        font_color="#0f172a",
        ax=ax,
    )

    # Annotate top 3 node features and top 2 edges driving the rejection.
    feat_lines = [
        f"• {name}: mask={score:.3f} (z={val:+.2f})"
        for name, score, val in explanation.top_features
    ]
    edge_lines = [
        f"• ({u} — {v}): ME={score:.3f}"
        for u, v, score in explanation.top_edges
    ]
    summary_text = (
        "Top 3 Risk-Driving Features (MX):\n"
        + ("\n".join(feat_lines) if feat_lines else "• N/A")
        + "\n\nTop 2 Connected Edges (ME):\n"
        + ("\n".join(edge_lines) if edge_lines else "• None")
    )

    ax.text(
        0.0,
        -0.02,
        summary_text,
        transform=ax.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    legend_handles = [
        Line2D(
            [0], [0], marker="o", color="w", label="Target Applicant (Rejected)",
            markerfacecolor="#dc2626", markeredgecolor="#450a0a", markersize=11,
        ),
        Line2D(
            [0], [0], marker="o", color="w", label="High-Risk Neighbor (P>=0.50)",
            markerfacecolor="#f97316", markeredgecolor="#9a3412", markersize=9,
        ),
        Line2D(
            [0], [0], marker="o", color="w", label="Lower-Risk Neighbor (P<0.50)",
            markerfacecolor="#3b82f6", markeredgecolor="#1e3a8a", markersize=9,
        ),
        Line2D(
            [0], [0], color="#dc2626", lw=2.8, label="High-Risk / Top-ME Connection",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, -0.02),
        fontsize=8.5,
        frameon=True,
    )

    sk_label = (
        f" | SK_ID_CURR={explanation.sk_id_curr}"
        if explanation.sk_id_curr is not None
        else ""
    )
    ax.set_title(
        f"2-Hop Credit Risk Explanation Subgraph — Node {target}{sk_label}\n"
        f"Predicted P(Default) = {explanation.default_prob:.3f} | "
        f"True Target = {explanation.true_label}",
        fontsize=11,
        fontweight="bold",
    )
    ax.margins(0.10)
    ax.axis("off")

    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved 2-hop risk subgraph visualization to %s", out_file)
    return out_file


def plot_feature_importance(
    explanations: List[NodeExplanation],
    output_path: str | Path,
) -> Path:
    """Plot and save mean GNNExplainer feature importance (MX) across high-risk nodes."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not explanations:
        raise ValueError("Cannot plot feature importance with an empty explanations list.")

    # Aggregate full node_mask vectors for the target node of each explanation.
    feature_scores: Dict[str, List[float]] = {}
    for exp in explanations:
        target_local = int((exp.subset_nodes == exp.node_idx).nonzero(as_tuple=True)[0][0])
        if exp.node_mask.dim() == 2:
            mask_vec = exp.node_mask[target_local].numpy()
        else:
            mask_vec = exp.node_mask.numpy()

        # Align with feature order from top_features if full names unavailable.
        from src.data_pipeline import FEATURE_COLUMNS
        for idx, name in enumerate(FEATURE_COLUMNS[: len(mask_vec)]):
            feature_scores.setdefault(name, []).append(float(mask_vec[idx]))

    names = list(feature_scores.keys())
    means = np.array([np.mean(feature_scores[n]) for n in names])
    stds = np.array([np.std(feature_scores[n]) for n in names])
    order = np.argsort(means)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    y_pos = np.arange(len(names))
    colors = ["#dc2626" if i >= len(names) - 3 else "#3b82f6" for i in range(len(names))]
    ax.barh(
        y_pos,
        means[order],
        xerr=stds[order],
        color=colors,
        edgecolor="#1e293b",
        alpha=0.88,
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([names[i] for i in order], fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Mean GNNExplainer Feature Mask Score (MX)", fontsize=10)
    ax.set_title(
        f"Global Feature Importance Across {len(explanations)} High-Risk Test Nodes (P >= 0.50)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved feature importance plot to %s", out_file)
    return out_file


def plot_training_curves(
    history: List[Dict[str, float]],
    output_path: str | Path,
) -> Path:
    """Plot Loss, ROC-AUC, PR-AUC, and F1-score curves across training epochs."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    panels = [
        ("Loss", "train_loss", "val_loss", axes[0, 0]),
        ("ROC-AUC", "train_roc_auc", "val_roc_auc", axes[0, 1]),
        ("PR-AUC", "train_pr_auc", "val_pr_auc", axes[1, 0]),
        ("F1-Score", "train_f1", "val_f1", axes[1, 1]),
    ]

    for title, train_key, val_key, ax in panels:
        ax.plot(epochs, [r[train_key] for r in history], marker="o", label="Train")
        ax.plot(epochs, [r[val_key] for r in history], marker="s", label="Validation")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("CreditGAT Training Metrics Across Epochs", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves to %s", out_file)
    return out_file
