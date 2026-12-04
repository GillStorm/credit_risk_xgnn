"""Data ingestion, preprocessing, and PyTorch Geometric graph construction.

Builds an undirected applicant interaction graph from Kaggle's Home Credit
Default Risk dataset (`application_train.csv` and `bureau.csv`), producing a
`torch_geometric.data.Data(x=x, edge_index=edge_index, y=y)` object.
"""

from __future__ import annotations

import logging
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: List[str] = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]
ID_COLUMN: str = "SK_ID_CURR"
TARGET_COLUMN: str = "TARGET"
BUREAU_ID_COLUMN: str = "SK_ID_BUREAU"


def resolve_csv_path(data_dir: Path, filename: str) -> Path:
    """Resolve a CSV or zipped CSV path inside `data_dir` or parent directories."""
    resolved_dir = data_dir.resolve()
    project_root = Path(__file__).resolve().parent.parent

    search_dirs = [
        resolved_dir,
        project_root / "data",
        resolved_dir.parent,
        resolved_dir.parent.parent,
        project_root,
        project_root.parent,
    ]

    seen: set[Path] = set()
    for directory in search_dirs:
        if directory in seen:
            continue
        seen.add(directory)
        for candidate_name in (filename, f"{filename}.zip"):
            path = directory / candidate_name
            if path.exists():
                return path

    raise FileNotFoundError(
        f"Could not locate '{filename}' (or '{filename}.zip') in '{resolved_dir}' "
        "or its parent directories. Please place the Kaggle CSV files in data/."
    )


def build_bureau_edges(
    bureau_df: pd.DataFrame,
    id_to_idx: Dict[int, int],
    max_group_size: int = 50,
) -> torch.Tensor:
    """Construct undirected COO edges for applicants sharing `SK_ID_BUREAU`.

    Args:
        bureau_df: DataFrame containing `SK_ID_CURR` and `SK_ID_BUREAU`.
        id_to_idx: Mapping from `SK_ID_CURR` to contiguous node index [0, N-1].
        max_group_size: Upper bound on clique expansion per bureau ID to avoid
            quadratic blowup on anomalous records.

    Returns:
        Undirected, deduplicated `edge_index` tensor of shape `[2, E]`.
    """
    filtered = bureau_df[[ID_COLUMN, BUREAU_ID_COLUMN]].dropna().copy()
    filtered["node_idx"] = filtered[ID_COLUMN].map(id_to_idx)
    filtered = filtered.dropna(subset=["node_idx"])
    filtered["node_idx"] = filtered["node_idx"].astype(np.int64)
    filtered = filtered.drop_duplicates(subset=[BUREAU_ID_COLUMN, "node_idx"])

    # Keep only SK_ID_BUREAU records linked to at least two distinct applicants.
    group_counts = filtered.groupby(BUREAU_ID_COLUMN)["node_idx"].transform("count")
    shared = filtered[group_counts >= 2]

    if shared.empty:
        return torch.empty((2, 0), dtype=torch.long)

    src_nodes: List[int] = []
    dst_nodes: List[int] = []

    for _, group in shared.groupby(BUREAU_ID_COLUMN, sort=False):
        nodes = group["node_idx"].to_numpy()
        if len(nodes) > max_group_size:
            nodes = nodes[:max_group_size]
        for u, v in combinations(nodes.tolist(), 2):
            if u != v:
                src_nodes.append(u)
                dst_nodes.append(v)

    if not src_nodes:
        return torch.empty((2, 0), dtype=torch.long)

    edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
    edge_index = to_undirected(edge_index)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = coalesce(edge_index)
    return edge_index


def build_similarity_fallback_edges(
    features: np.ndarray,
    k: int = 5,
) -> torch.Tensor:
    """Build sparse undirected k-NN edges when raw `bureau.csv` has 0 shared IDs.

    In the unmodified Kaggle Home Credit dataset, `SK_ID_BUREAU` is unique per
    credit line (0 shared records across distinct `SK_ID_CURR` rows). This
    fallback constructs an undirected k-NN graph over standardized features so
    message passing, NeighborLoader, and GNNExplainer remain functional.
    """
    num_nodes = features.shape[0]
    effective_k = min(k, max(0, num_nodes - 1))
    if effective_k == 0:
        return torch.empty((2, 0), dtype=torch.long)

    nn = NearestNeighbors(n_neighbors=effective_k + 1, metric="euclidean", n_jobs=-1)
    nn.fit(features)
    _, indices = nn.kneighbors(features)

    # Exclude self (column 0) and build undirected COO edges.
    src = np.repeat(np.arange(num_nodes, dtype=np.int64), effective_k)
    dst = indices[:, 1:].reshape(-1).astype(np.int64)

    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    return edge_index


def create_stratified_masks(
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create stratified boolean train/val/test node masks."""
    num_nodes = len(y)
    indices = np.arange(num_nodes)
    y_int = y.astype(np.int64)

    # Handle edge cases on tiny synthetic subsets where a class has < 2 samples.
    unique, counts = np.unique(y_int, return_counts=True)
    stratify_full = y_int if (len(unique) > 1 and np.all(counts >= 4)) else None

    train_idx, temp_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=stratify_full,
    )

    val_fraction_of_temp = val_ratio / (1.0 - train_ratio)
    y_temp = y_int[temp_idx]
    u_temp, c_temp = np.unique(y_temp, return_counts=True)
    stratify_temp = y_temp if (len(u_temp) > 1 and np.all(c_temp >= 2)) else None

    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_fraction_of_temp,
        random_state=seed,
        stratify=stratify_temp,
    )

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    return train_mask, val_mask, test_mask


def build_credit_graph(
    data_dir: str | Path = "data",
    output_path: Optional[str | Path] = "data/credit_graph.pt",
    max_rows: Optional[int] = None,
    allow_similarity_fallback: bool = True,
    fallback_k: int = 5,
    seed: int = 42,
) -> Data:
    """Load Kaggle CSVs, preprocess features, build graph, and save PyG Data.

    Args:
        data_dir: Directory containing `application_train.csv` and `bureau.csv`.
        output_path: File path to save the generated `Data` object (or None).
        max_rows: Optional row cap on `application_train` for rapid prototyping.
        allow_similarity_fallback: If True and 0 shared `SK_ID_BUREAU` edges
            are found, fall back to a k-NN feature similarity graph.
        fallback_k: Number of neighbors for k-NN fallback graph.
        seed: Random seed for stratified data splits.

    Returns:
        PyTorch Geometric `Data(x=x, edge_index=edge_index, y=y)` object with
        `train_mask`, `val_mask`, `test_mask`, and `feature_names` attached.
    """
    data_dir_path = Path(data_dir)
    app_path = resolve_csv_path(data_dir_path, "application_train.csv")
    bureau_path = resolve_csv_path(data_dir_path, "bureau.csv")

    logger.info("Loading application_train from %s", app_path)
    app_cols = [ID_COLUMN, TARGET_COLUMN] + FEATURE_COLUMNS
    app_df = pd.read_csv(app_path, usecols=app_cols, nrows=max_rows)
    app_df = app_df.dropna(subset=[ID_COLUMN, TARGET_COLUMN]).reset_index(drop=True)

    # Map SK_ID_CURR -> contiguous [0, N-1] node indices.
    sk_ids = app_df[ID_COLUMN].astype(np.int64).to_numpy()
    id_to_idx: Dict[int, int] = {int(sk_id): idx for idx, sk_id in enumerate(sk_ids)}

    # Preprocess node features: Median Imputation -> StandardScaler.
    raw_features = app_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    imputer = SimpleImputer(strategy="median")
    imputed_features = imputer.fit_transform(raw_features)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(imputed_features).astype(np.float32)

    x = torch.from_numpy(scaled_features)
    y_np = app_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    y = torch.from_numpy(y_np)

    # Build edges from shared SK_ID_BUREAU records.
    logger.info("Loading bureau records from %s", bureau_path)
    bureau_df = pd.read_csv(bureau_path, usecols=[ID_COLUMN, BUREAU_ID_COLUMN])
    edge_index = build_bureau_edges(bureau_df, id_to_idx)

    if edge_index.size(1) == 0:
        logger.warning(
            "Found 0 shared SK_ID_BUREAU edges across distinct SK_ID_CURR nodes."
        )
        if allow_similarity_fallback:
            logger.warning(
                "Constructing undirected k-NN similarity fallback graph (k=%d).",
                fallback_k,
            )
            edge_index = build_similarity_fallback_edges(scaled_features, k=fallback_k)

    train_mask, val_mask, test_mask = create_stratified_masks(y_np, seed=seed)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data.sk_id_curr = torch.from_numpy(sk_ids)
    data.feature_names = FEATURE_COLUMNS

    logger.info(
        "Constructed PyG Data: num_nodes=%d, num_edges=%d, num_features=%d, "
        "default_rate=%.2f%%",
        data.num_nodes,
        data.num_edges,
        data.num_node_features,
        100.0 * float(y.mean().item()),
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, out)
        logger.info("Saved processed graph to %s", out)

    return data


def verify_graph_data(data: Data) -> Dict[str, object]:
    """Verify node features X, labels Y, and edge_index E integrity and memory."""
    x_nan = int(torch.isnan(data.x).sum().item())
    x_inf = int(torch.isinf(data.x).sum().item())
    y_nan = int(torch.isnan(data.y).sum().item())

    mem_bytes = (
        data.x.element_size() * data.x.nelement()
        + data.y.element_size() * data.y.nelement()
        + data.edge_index.element_size() * data.edge_index.nelement()
    )
    summary = {
        "x_shape": tuple(data.x.shape),
        "x_dtype": str(data.x.dtype),
        "x_nan_count": x_nan,
        "x_inf_count": x_inf,
        "y_shape": tuple(data.y.shape),
        "y_dtype": str(data.y.dtype),
        "y_nan_count": y_nan,
        "default_rate": float(data.y.mean().item()),
        "edge_index_shape": tuple(data.edge_index.shape),
        "edge_index_dtype": str(data.edge_index.dtype),
        "tensor_memory_mb": round(mem_bytes / (1024 * 1024), 2),
    }
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    project_root = Path(__file__).resolve().parent.parent
    graph = build_credit_graph(
        data_dir=project_root / "data",
        output_path=project_root / "data" / "credit_graph.pt",
    )
    print("Graph Verification:", verify_graph_data(graph))
