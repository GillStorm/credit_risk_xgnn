"""Master execution entry point for Explainable Dynamic Credit Risk Assessment.

Usage:
    python main.py --mode train --epochs 20 --loss focal
    python main.py --mode explain --risk-threshold 0.50 --max-explain 5
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from src.data_pipeline import build_credit_graph, verify_graph_data
from src.explain import explain_high_risk_nodes, load_trained_model
from src.train import run_xgboost_baseline, train_model
from src.visualize import plot_feature_importance, plot_risk_subgraph

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_or_build_graph(
    data_dir: str,
    graph_path: str,
    max_rows: int | None,
    rebuild_graph: bool,
    seed: int,
) -> Data:
    """Load cached PyG Data object if available, otherwise build from CSVs."""
    graph_file = Path(graph_path)
    if graph_file.exists() and not rebuild_graph:
        logger.info("Loading cached PyG graph from %s", graph_file)
        return torch.load(graph_file, map_location="cpu", weights_only=False)

    return build_credit_graph(
        data_dir=data_dir,
        output_path=graph_file,
        max_rows=max_rows,
        seed=seed,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line flags for training and XAI explanation modes."""
    parser = argparse.ArgumentParser(
        description="Explainable Dynamic Credit Risk Assessment using GNNs and XAI"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["build_graph", "benchmark", "train", "explain"],
        help="Execution mode: 'build_graph', 'benchmark' (XGBoost), 'train', or 'explain'.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(PROJECT_ROOT / "data"),
        help="Directory containing application_train.csv and bureau.csv.",
    )
    parser.add_argument(
        "--graph-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "credit_graph.pt"),
        help="Path to save/load the processed PyG Data object.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_model.pt"),
        help="Path to save/load the best trained model checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "plots"),
        help="Directory for saving 2-hop risk subgraph and feature importance plots.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gat",
        choices=["gat", "gcn", "mlp"],
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="focal",
        choices=["focal", "bce"],
        help="Imbalance-aware loss: 'focal' (Focal Loss) or 'bce' (Weighted BCE).",
    )
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=10.0,
        help="Positive class weight for BCEWithLogitsLoss (used when --loss bce).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Mini-batch size for NeighborLoader.",
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        nargs="+",
        default=[15, 10],
        help="Neighbor sampling fanout per hop (default: 15 10).",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Run validation evaluation every N epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for AdamW optimizer.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit on application_train.csv for quick experiments.",
    )
    parser.add_argument(
        "--rebuild-graph",
        action="store_true",
        help="Force rebuilding the PyG graph from raw CSVs even if cached.",
    )
    parser.add_argument(
        "--risk-threshold",
        type=float,
        default=0.50,
        help="Minimum P(Default) threshold for selecting test nodes to explain.",
    )
    parser.add_argument(
        "--max-explain",
        type=int,
        default=5,
        help="Maximum number of high-risk test nodes to explain and plot.",
    )
    parser.add_argument(
        "--explainer-epochs",
        type=int,
        default=200,
        help="Optimization steps for GNNExplainer per target node.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute training or explainability workflow based on `--mode`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    # Resolve paths relative to project root when executed from credit_risk_xgnn/.
    data = load_or_build_graph(
        data_dir=args.data_dir,
        graph_path=args.graph_path,
        max_rows=args.max_rows,
        rebuild_graph=args.rebuild_graph,
        seed=args.seed,
    )

    if args.mode == "build_graph":
        summary = verify_graph_data(data)
        print("\n=== Graph Pipeline Verification ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        return

    if args.mode == "benchmark":
        metrics = run_xgboost_baseline(data=data, seed=args.seed)
        print("\n=== XGBoost Tabular Baseline ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        return

    if args.mode == "train":
        results = train_model(
            data=data,
            model_name=args.model,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            num_neighbors=args.num_neighbors,
            loss_type=args.loss,
            pos_weight=args.pos_weight,
            eval_every=args.eval_every,
            checkpoint_path=args.checkpoint_path,
            plots_dir=args.output_dir,
        )
        metrics = results["test_metrics"]
        logger.info(
            "Training complete. Saved best checkpoint to %s | "
            "Test ROC-AUC=%.4f | Test PR-AUC=%.4f | Test F1=%.4f",
            results["checkpoint_path"],
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["f1"],
        )
        return

    if args.mode == "explain":
        ckpt_path = Path(args.checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at '{ckpt_path}'. "
                "Run `python main.py --mode train` first."
            )

        model = load_trained_model(ckpt_path)
        explanations = explain_high_risk_nodes(
            model=model,
            data=data,
            risk_threshold=args.risk_threshold,
            max_nodes=args.max_explain,
            explainer_epochs=args.explainer_epochs,
        )

        if not explanations:
            logger.warning("No explanations generated.")
            return

        output_dir = Path(args.output_dir)
        feat_png = output_dir / "feature_importance.png"
        plot_feature_importance(explanations, output_path=feat_png)
        print(f"Saved global feature importance plot: {feat_png}")

        for exp in explanations:
            out_png = output_dir / f"risk_subgraph_node_{exp.node_idx}.png"
            plot_risk_subgraph(exp, output_path=out_png)
            print(
                f"\n=== Explanation for Node {exp.node_idx} "
                f"(SK_ID_CURR={exp.sk_id_curr}) ==="
            )
            print(f"P(Default): {exp.default_prob:.4f} | True Label: {exp.true_label}")
            print("Top 3 Features (MX):")
            for feat_name, score, val in exp.top_features:
                print(f"  - {feat_name}: mask={score:.4f}, scaled_val={val:+.3f}")
            print("Top 2 Connected Edges (ME):")
            if exp.top_edges:
                for u, v, score in exp.top_edges:
                    print(f"  - ({u} <-> {v}): mask={score:.4f}")
            else:
                print("  - No connected edges in 2-hop subgraph.")
            print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()
