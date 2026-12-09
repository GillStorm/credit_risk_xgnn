# Explainable Dynamic Credit Risk Assessment using GNNs and XAI

End-to-end PyTorch Geometric (PyG) pipeline for **credit default risk prediction** and **explainable AI (XAI)** on the Kaggle Home Credit Default Risk dataset (`application_train.csv` & `bureau.csv`).

---

## Project Architecture

```text
credit_risk_xgnn/
├── api.py                      # FastAPI backend (GET /api/evaluate/{sk_id}, POST /api/predict-custom)
├── data/                       # Kaggle CSVs / processed PyG graph
├── frontend/                   # Next.js + TypeScript + Tailwind FinTech XAI UI
│   └── src/
│       ├── app/                # Page entry & global Revolut Dark Mode theme
│       ├── components/         # SignInView, BorrowerSimulatorView, DashboardLayout, GraphCanvas, RiskGaugeCard, AdverseActionModal
│       └── data/               # Applicant queue & simulator fallback data
├── plots/                      # Training curves, feature importance & 2-hop subgraphs
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py        # Preprocessing, graph construction & verification
│   ├── models.py               # CreditMLP, CreditGCN, and 2-Layer CreditGAT
│   ├── train.py                # NeighborLoader, Focal/BCE Loss, XGBoost baseline
│   ├── explain.py              # PyG GNNExplainer (MX & ME masks)
│   └── visualize.py            # NetworkX risk subgraphs & metric plots
├── paper.tex                   # IEEE Conference Paper manuscript
├── requirements.txt
└── main.py                     # CLI entry point
```

### Key Components
- **Graph Construction (`src/data_pipeline.py`)**:
  - Median imputation + `StandardScaler` on 8 core applicant features: `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`.
  - Maps `SK_ID_CURR` to contiguous node indices `[0, N-1]` and connects applicants sharing `SK_ID_BUREAU` records (with automatic `k=5` similarity graph fallback when raw `bureau.csv` has 0 shared bureau IDs).
- **Model (`src/models.py`)**:
  - `CreditGAT`: `GATConv(in_features, 32, heads=4, dropout=0.3)` + `ELU` → `GATConv(128, 1, heads=1, concat=False)` + Sigmoid `P(Default) ∈ [0, 1]`.
  - Includes `CreditMLP` and `CreditGCN` baselines, plus bipartite `forward_batch` pruning for fast mini-batch training.
- **Training (`src/train.py`)**:
  - `NeighborLoader(num_neighbors=[15, 10], batch_size=512)` with a vectorized pure-PyTorch/NumPy fallback when `pyg-lib`/`torch-sparse` are absent.
  - `FocalLoss(alpha=0.90, gamma=2.0)` or `BCEWithLogitsLoss(pos_weight=10.0)` for 90:10 class imbalance.
  - Logs Loss, ROC-AUC, PR-AUC, and F1-score, and exports `plots/training_curves.png` and `plots/training_history.json`.
- **Explainability (`src/explain.py` & `src/visualize.py`)**:
  - Runs PyG `GNNExplainer` on 2-hop subgraphs of high-risk test applicants (`P(Default) >= 0.50`).
  - Extracts top 3 risk-driving node features (`MX`) and top 2 connected edges (`ME`), and plots 2-hop risk subgraphs + global feature importance into `plots/`.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place Kaggle Data
Download `application_train.csv` and `bureau.csv` (or `.csv.zip`) from Kaggle's Home Credit Default Risk competition and place them in `data/`.

### 3. Run Pipeline
```bash
# Step 1: Build & verify PyG Data object (X, Y, E)
python main.py --mode build_graph

# Step 2: Run tabular XGBoost baseline
python main.py --mode benchmark

# Step 3: Train 2-Layer CreditGAT with Focal Loss
python main.py --mode train --epochs 15 --loss focal

# Step 4: Generate GNNExplainer subgraphs & feature importance plots
python main.py --mode explain --risk-threshold 0.50 --max-explain 5
```

### 4. Launch Full-Stack Web Platform (FastAPI + Next.js)
```bash
# Terminal 1 — FastAPI Inference Backend (from credit_risk_xgnn/)
uvicorn api:app --host 0.0.0.0 --port 8000

# Terminal 2 — Next.js FinTech XAI Frontend (from credit_risk_xgnn/frontend/)
npm install
npm run dev
```
Open `http://localhost:3000` to access the **Borrower Portal** (live loan simulator with co-signer contagion testing) and the **Underwriter Audit Console** (`SK_ID_100002`, `SK_ID_260993`, `SK_ID_378939`).

---

## Observed Results (Full 307,511-Node Graph)

- **Graph**: `X=(307511, 8)`, `Y=(307511,)` (`8.07%` default rate), `E=(2, 2090564)` (`42.46 MB`).
- **XGBoost Tabular Baseline**: `Test ROC-AUC = 0.7402`, `Test PR-AUC = 0.2288`, `Test F1 = 0.0154`.
- **CreditGAT (Focal Loss, 15 epochs)**: `Val ROC-AUC = 0.7236`, `Val PR-AUC = 0.2030`, `Val F1 = 0.2597` (peak `Val ROC-AUC = 0.7238` at Epoch 14).
