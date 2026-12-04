"""Mini-batch GNN training pipeline using NeighborLoader and imbalance-aware losses.

Supports Weighted BCE (`BCEWithLogitsLoss(pos_weight=10.0)`) and Focal Loss to
counteract ~90:10 non-default/default class imbalance, and logs Epoch Loss,
ROC-AUC, and PR-AUC.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

from src.models import build_model

logger = logging.getLogger(__name__)
_WARNED_PURE_SAMPLER = False


class FocalLoss(nn.Module):
    """Binary Focal Loss operating directly on pre-sigmoid logits.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: float = 0.90, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean focal loss over a batch of logits and binary targets."""
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma)
        return (focal_weight * bce_loss).mean()


def create_loss_fn(
    loss_type: str = "focal",
    pos_weight: float = 10.0,
    focal_alpha: float = 0.90,
    focal_gamma: float = 2.0,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate either Focal Loss or Weighted BCEWithLogitsLoss."""
    kind = loss_type.lower()
    if kind == "focal":
        return FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    if kind in {"bce", "weighted_bce"}:
        weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    raise ValueError(f"Unsupported loss_type='{loss_type}'. Use 'focal' or 'bce'.")


def compute_binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> Tuple[float, float, float]:
    """Compute ROC-AUC, PR-AUC, and F1-score safely."""
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan"), float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    y_pred = (y_prob >= threshold).astype(np.int64)
    f1 = float(f1_score(y_true.astype(np.int64), y_pred, zero_division=0))
    return roc_auc, pr_auc, f1


class PurePyTorchNeighborLoader:
    """Vectorized pure-PyTorch/NumPy NeighborLoader fallback when C++ backends are absent.

    Mirrors PyG's `NeighborLoader` contract: samples `num_neighbors` incoming
    neighbors per hop and returns `Data` mini-batches with target seed nodes in
    rows `[:batch.batch_size]`.
    """

    def __init__(
        self,
        data: Data,
        input_nodes: torch.Tensor,
        num_neighbors: List[int],
        batch_size: int = 512,
        shuffle: bool = False,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.num_neighbors = num_neighbors
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

        if input_nodes.dtype == torch.bool:
            self.seed_indices = torch.where(input_nodes)[0].cpu().numpy().astype(np.int64)
        else:
            self.seed_indices = input_nodes.long().cpu().numpy().astype(np.int64)

        num_nodes = int(data.num_nodes)
        self.num_nodes = num_nodes
        self._g2l = np.full(num_nodes, -1, dtype=np.int64)

        if data.edge_index.numel() > 0:
            row = data.edge_index[0].cpu()
            col = data.edge_index[1].cpu()
            perm = torch.argsort(col)
            self.row_sorted = row[perm].numpy().astype(np.int64)
            col_sorted = col[perm].numpy().astype(np.int64)
            deg = np.bincount(col_sorted, minlength=num_nodes)
            self.indptr = np.zeros(num_nodes + 1, dtype=np.int64)
            np.cumsum(deg, out=self.indptr[1:])
        else:
            self.indptr = np.zeros(num_nodes + 1, dtype=np.int64)
            self.row_sorted = np.empty(0, dtype=np.int64)

    def __len__(self) -> int:
        n = len(self.seed_indices)
        return (n + self.batch_size - 1) // self.batch_size

    def _sample_batch(self, seeds_arr: np.ndarray) -> Data:
        num_seeds = len(seeds_arr)
        self._g2l[seeds_arr] = np.arange(num_seeds, dtype=np.int64)
        node_chunks: List[np.ndarray] = [seeds_arr]
        cur_count = num_seeds
        frontier = seeds_arr
        edge_src_chunks: List[np.ndarray] = []
        edge_dst_chunks: List[np.ndarray] = []
        num_hop1 = num_seeds

        try:
            for hop_idx, fanout in enumerate(self.num_neighbors):
                if len(frontier) == 0:
                    break

                starts = self.indptr[frontier]
                ends = self.indptr[frontier + 1]
                degs = ends - starts
                nonzero = degs > 0
                if not np.any(nonzero):
                    break

                f_nz = frontier[nonzero]
                s_nz = starts[nonzero]
                d_nz = degs[nonzero]
                dst_loc_nz = self._g2l[f_nz]

                small = d_nz <= fanout if fanout >= 0 else np.ones_like(d_nz, dtype=bool)
                s_list: List[np.ndarray] = []
                d_list: List[np.ndarray] = []

                if np.any(small):
                    s_sm = s_nz[small]
                    d_sm = d_nz[small]
                    dst_sm = dst_loc_nz[small]
                    tot = int(d_sm.sum())
                    offsets = np.arange(tot, dtype=np.int64)
                    cum = np.zeros(len(d_sm), dtype=np.int64)
                    if len(d_sm) > 1:
                        np.cumsum(d_sm[:-1], out=cum[1:])
                    idx = offsets - np.repeat(cum - s_sm, d_sm)
                    s_list.append(self.row_sorted[idx])
                    d_list.append(np.repeat(dst_sm, d_sm))

                if not np.all(small):
                    large = ~small
                    for s_i, d_i, dl_i in zip(s_nz[large], d_nz[large], dst_loc_nz[large]):
                        chosen = self.rng.choice(d_i, size=fanout, replace=False) + s_i
                        s_list.append(self.row_sorted[chosen])
                        d_list.append(np.full(fanout, dl_i, dtype=np.int64))

                hop_src_glob = s_list[0] if len(s_list) == 1 else np.concatenate(s_list)
                hop_dst_loc = d_list[0] if len(d_list) == 1 else np.concatenate(d_list)

                unseen = self._g2l[hop_src_glob] == -1
                if np.any(unseen):
                    new_nodes = np.unique(hop_src_glob[unseen])
                    self._g2l[new_nodes] = np.arange(
                        cur_count, cur_count + len(new_nodes), dtype=np.int64
                    )
                    cur_count += len(new_nodes)
                    node_chunks.append(new_nodes)
                    frontier = new_nodes
                else:
                    frontier = np.empty(0, dtype=np.int64)

                if hop_idx == 0:
                    num_hop1 = cur_count

                edge_src_chunks.append(self._g2l[hop_src_glob])
                edge_dst_chunks.append(hop_dst_loc)

            n_id = node_chunks[0] if len(node_chunks) == 1 else np.concatenate(node_chunks)
        finally:
            # Always clear active entries so buffer stays clean across partial iterations.
            for chunk in node_chunks:
                self._g2l[chunk] = -1

        if edge_src_chunks:
            src_all = (
                edge_src_chunks[0]
                if len(edge_src_chunks) == 1
                else np.concatenate(edge_src_chunks)
            )
            dst_all = (
                edge_dst_chunks[0]
                if len(edge_dst_chunks) == 1
                else np.concatenate(edge_dst_chunks)
            )
            sub_edge_index = torch.from_numpy(np.vstack([src_all, dst_all]))
        else:
            sub_edge_index = torch.empty((2, 0), dtype=torch.long)

        n_id_t = torch.from_numpy(n_id)
        batch = Data(
            x=self.data.x[n_id_t],
            edge_index=sub_edge_index,
            y=self.data.y[n_id_t],
        )
        batch.batch_size = num_seeds
        batch.num_hop1 = num_hop1
        batch.n_id = n_id_t
        return batch

    def __iter__(self) -> Iterator[Data]:
        if self.shuffle:
            ordered = self.rng.permutation(self.seed_indices)
        else:
            ordered = self.seed_indices

        for start in range(0, len(ordered), self.batch_size):
            yield self._sample_batch(ordered[start : start + self.batch_size])


def _has_pyg_sampler_backend() -> bool:
    return (
        importlib.util.find_spec("pyg_lib") is not None
        or importlib.util.find_spec("torch_sparse") is not None
    )


def create_neighbor_loader(
    data: Data,
    mask: torch.Tensor,
    num_neighbors: List[int] | None = None,
    batch_size: int = 512,
    shuffle: bool = False,
) -> Union[NeighborLoader, PurePyTorchNeighborLoader]:
    """Create a NeighborLoader (with pure-PyTorch fallback if C++ backends are absent)."""
    global _WARNED_PURE_SAMPLER
    if num_neighbors is None:
        num_neighbors = [15, 10]

    if _has_pyg_sampler_backend():
        return NeighborLoader(
            data,
            num_neighbors=num_neighbors,
            batch_size=batch_size,
            input_nodes=mask,
            shuffle=shuffle,
        )

    if not _WARNED_PURE_SAMPLER:
        logger.warning(
            "Neither 'pyg-lib' nor 'torch-sparse' is installed; using pure-PyTorch "
            "NeighborLoader fallback (num_neighbors=%s).",
            num_neighbors,
        )
        _WARNED_PURE_SAMPLER = True

    return PurePyTorchNeighborLoader(
        data=data,
        input_nodes=mask,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def _forward_batch_logits(model: nn.Module, batch: Data) -> torch.Tensor:
    """Compute logits for the `batch.batch_size` seed nodes using fast bipartite pruning."""
    batch_size = int(batch.batch_size)
    if hasattr(model, "forward_batch"):
        num_hop1 = getattr(batch, "num_hop1", None)
        if num_hop1 is None and hasattr(batch, "num_sampled_nodes"):
            sampled = batch.num_sampled_nodes
            if len(sampled) >= 2:
                num_hop1 = int(sampled[0]) + int(sampled[1])
        return model.forward_batch(
            batch.x,
            batch.edge_index,
            num_seed_nodes=batch_size,
            num_hop1_nodes=num_hop1,
            return_logits=True,
        ).squeeze(-1)

    return model(batch.x, batch.edge_index, return_logits=True)[:batch_size].squeeze(-1)


def train_one_epoch(
    model: nn.Module,
    loader: Union[NeighborLoader, PurePyTorchNeighborLoader],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "Train",
) -> Tuple[float, float, float, float]:
    """Run one training epoch and return (mean_loss, roc_auc, pr_auc, f1)."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = _forward_batch_logits(model, batch)
        targets = batch.y[: batch.batch_size].float()

        loss = criterion(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        batch_count = int(batch.batch_size)
        total_loss += float(loss.item()) * batch_count
        total_examples += batch_count

        with torch.no_grad():
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.detach().cpu().numpy())

    mean_loss = total_loss / max(1, total_examples)
    y_true = np.concatenate(all_targets) if all_targets else np.array([])
    y_prob = np.concatenate(all_probs) if all_probs else np.array([])
    roc_auc, pr_auc, f1 = compute_binary_metrics(y_true, y_prob)
    return mean_loss, roc_auc, pr_auc, f1


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Union[NeighborLoader, PurePyTorchNeighborLoader],
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    """Evaluate model on a validation/test NeighborLoader."""
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for batch in loader:
        batch = batch.to(device)
        logits = _forward_batch_logits(model, batch)
        targets = batch.y[: batch.batch_size].float()

        loss = criterion(logits, targets)
        batch_count = int(batch.batch_size)
        total_loss += float(loss.item()) * batch_count
        total_examples += batch_count

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.cpu().numpy())

    mean_loss = total_loss / max(1, total_examples)
    y_true = np.concatenate(all_targets) if all_targets else np.array([])
    y_prob = np.concatenate(all_probs) if all_probs else np.array([])
    roc_auc, pr_auc, f1 = compute_binary_metrics(y_true, y_prob)
    return mean_loss, roc_auc, pr_auc, f1


@torch.no_grad()
def evaluate_full_graph(
    model: nn.Module,
    data: Data,
    mask: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    """Fast single-pass exact evaluation over the full graph."""
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    logits = model(x, edge_index, return_logits=True).squeeze(-1)
    mask_dev = mask.to(device)
    masked_logits = logits[mask_dev]
    targets = data.y[mask].to(device).float()
    loss = float(criterion(masked_logits, targets).item())
    probs = torch.sigmoid(masked_logits).cpu().numpy()
    y_true = targets.cpu().numpy()
    roc_auc, pr_auc, f1 = compute_binary_metrics(y_true, probs)
    return loss, roc_auc, pr_auc, f1


def _evaluate_split(
    model: nn.Module,
    data: Data,
    mask: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
    num_neighbors: List[int],
    batch_size: int,
) -> Tuple[float, float, float, float]:
    """Use fast full-graph evaluation when memory permits, falling back to NeighborLoader."""
    try:
        return evaluate_full_graph(model, data, mask, criterion, device)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        logger.warning("Full-graph eval OOM; falling back to NeighborLoader evaluation.")
        loader = create_neighbor_loader(
            data, mask, num_neighbors=num_neighbors, batch_size=batch_size, shuffle=False
        )
        return evaluate(model, loader, criterion, device)


def run_xgboost_baseline(data: Data, seed: int = 42) -> Dict[str, float]:
    """Train a tabular XGBoost baseline on node features alone."""
    from xgboost import XGBClassifier

    x_train = data.x[data.train_mask].cpu().numpy()
    y_train = data.y[data.train_mask].cpu().numpy().astype(np.int64)
    x_val = data.x[data.val_mask].cpu().numpy()
    y_val = data.y[data.val_mask].cpu().numpy().astype(np.int64)
    x_test = data.x[data.test_mask].cpu().numpy()
    y_test = data.y[data.test_mask].cpu().numpy().astype(np.int64)

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=seed,
        n_jobs=-1,
        early_stopping_rounds=20,
    )
    clf.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)

    val_probs = clf.predict_proba(x_val)[:, 1]
    test_probs = clf.predict_proba(x_test)[:, 1]
    val_roc, val_pr, val_f1 = compute_binary_metrics(y_val, val_probs)
    test_roc, test_pr, test_f1 = compute_binary_metrics(y_test, test_probs)

    logger.info(
        "XGBoost Tabular Baseline | Val ROC-AUC: %.4f | Val PR-AUC: %.4f | "
        "Test ROC-AUC: %.4f | Test PR-AUC: %.4f | Test F1: %.4f",
        val_roc,
        val_pr,
        test_roc,
        test_pr,
        test_f1,
    )
    return {
        "val_roc_auc": val_roc,
        "val_pr_auc": val_pr,
        "val_f1": val_f1,
        "test_roc_auc": test_roc,
        "test_pr_auc": test_pr,
        "test_f1": test_f1,
    }


def train_model(
    data: Data,
    model_name: str = "gat",
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    num_neighbors: Optional[List[int]] = None,
    loss_type: str = "focal",
    pos_weight: float = 10.0,
    hidden_dim: int = 32,
    heads: int = 4,
    dropout: float = 0.3,
    eval_every: int = 1,
    checkpoint_path: str | Path = "checkpoints/best_model.pt",
    plots_dir: str | Path = "plots",
    device: Optional[str] = None,
) -> Dict[str, object]:
    """End-to-end training & evaluation loop with checkpoint persistence."""
    if num_neighbors is None:
        num_neighbors = [15, 10]

    resolved_device = torch.device(
        device if device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    in_features = int(data.num_node_features)

    model = build_model(
        model_name=model_name,
        in_features=in_features,
        hidden_dim=hidden_dim,
        heads=heads,
        dropout=dropout,
    ).to(resolved_device)

    criterion = create_loss_fn(
        loss_type=loss_type,
        pos_weight=pos_weight,
        device=resolved_device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    train_loader = create_neighbor_loader(
        data, data.train_mask, num_neighbors=num_neighbors, batch_size=batch_size, shuffle=True
    )

    best_val_pr_auc = -1.0
    history: List[Dict[str, float]] = []
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting training: model=%s, device=%s, epochs=%d, batch_size=%d, "
        "num_neighbors=%s, loss=%s",
        model_name,
        resolved_device,
        epochs,
        batch_size,
        num_neighbors,
        loss_type,
    )

    for epoch in range(1, epochs + 1):
        train_loss, train_roc, train_pr, train_f1 = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            resolved_device,
            desc=f"Epoch {epoch:02d}/{epochs:02d}",
        )

        should_eval = (epoch % max(1, eval_every) == 0) or (epoch == epochs)
        if should_eval:
            val_loss, val_roc, val_pr, val_f1 = _evaluate_split(
                model,
                data,
                data.val_mask,
                criterion,
                resolved_device,
                num_neighbors=num_neighbors,
                batch_size=batch_size,
            )
            logger.info(
                "Epoch %02d/%02d | Train Loss: %.4f | ROC-AUC: %.4f | PR-AUC: %.4f | F1: %.4f | "
                "Val Loss: %.4f | ROC-AUC: %.4f | PR-AUC: %.4f | F1: %.4f",
                epoch,
                epochs,
                train_loss,
                train_roc,
                train_pr,
                train_f1,
                val_loss,
                val_roc,
                val_pr,
                val_f1,
            )
            score_for_ckpt = val_pr if not np.isnan(val_pr) else -val_loss
            if score_for_ckpt > best_val_pr_auc:
                best_val_pr_auc = score_for_ckpt
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": model_name,
                        "in_features": in_features,
                        "hidden_dim": hidden_dim,
                        "heads": heads,
                        "dropout": dropout,
                        "epoch": epoch,
                        "val_roc_auc": val_roc,
                        "val_pr_auc": val_pr,
                        "val_f1": val_f1,
                    },
                    ckpt_path,
                )
        else:
            val_loss = val_roc = val_pr = val_f1 = float("nan")
            logger.info(
                "Epoch %02d/%02d | Train Loss: %.4f | ROC-AUC: %.4f | PR-AUC: %.4f | F1: %.4f",
                epoch,
                epochs,
                train_loss,
                train_roc,
                train_pr,
                train_f1,
            )

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_roc_auc": train_roc,
                "train_pr_auc": train_pr,
                "train_f1": train_f1,
                "val_loss": val_loss,
                "val_roc_auc": val_roc,
                "val_pr_auc": val_pr,
                "val_f1": val_f1,
            }
        )

    # Load best checkpoint and evaluate on the held-out test split.
    best_ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_roc, test_pr, test_f1 = _evaluate_split(
        model,
        data,
        data.test_mask,
        criterion,
        resolved_device,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
    )
    logger.info(
        "Best Checkpoint (Epoch %d) Test Results | Loss: %.4f | ROC-AUC: %.4f | PR-AUC: %.4f | F1: %.4f",
        best_ckpt["epoch"],
        test_loss,
        test_roc,
        test_pr,
        test_f1,
    )

    plots_path = Path(plots_dir)
    plots_path.mkdir(parents=True, exist_ok=True)
    history_file = plots_path / "training_history.json"
    with history_file.open("w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    from src.visualize import plot_training_curves
    plot_training_curves(history, plots_path / "training_curves.png")

    return {
        "model": model,
        "history": history,
        "checkpoint_path": str(ckpt_path),
        "test_metrics": {
            "loss": test_loss,
            "roc_auc": test_roc,
            "pr_auc": test_pr,
            "f1": test_f1,
        },
    }
