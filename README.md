# MT-GNN: Multi-Task Graph Neural Network for Drug Property Prediction

**CMEP Project — National University of Computer and Emerging Sciences**  
Ibrahim Zahid · Hassan Abdullah · Muhammad Hamza · Hassan Subhani

---

## Overview

This repository implements a **Multi-Task Graph Neural Network (MT-GNN)** that simultaneously predicts three molecular properties:

| Property | Dataset | Task |
|---|---|---|
| Aqueous Solubility (logS) | ESOL (1,128 molecules) | Regression |
| Cytotoxicity (NR-AR assay) | Tox21 (7,831 compounds) | Classification |
| Membrane Permeability | BBBP (2,039 molecules) | Classification |

The MT-GNN is compared against three independently-trained single-task GIN baselines.

---

## Project Structure

```
mt-gnn/
├── config.py              # All hyperparameters and settings
├── main.py                # End-to-end pipeline runner
├── requirements.txt       # Dependencies
├── data/
│   ├── dataset.py         # Data loading, featurization, PyG graph building
│   └── eda.py             # Exploratory data analysis + plots
├── models/
│   ├── gin_single.py      # Single-task GIN baseline
│   └── gin_multi.py       # Multi-task GNN (MT-GNN)
├── train/
│   ├── train_single.py    # Single-task training loop
│   └── train_multi.py     # Multi-task training loop
├── evaluate/
│   └── metrics.py         # Metrics, ROC/PR curves, results table
├── results/               # Auto-generated: CSV table, JSON, plots
└── checkpoints/           # Auto-generated: saved model weights
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/mt-gnn.git
cd mt-gnn

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Log into W&B for training dashboards
wandb login
# Then set USE_WANDB = True in config.py
```

---

## Running

```bash
# Run the full pipeline (EDA → baselines → MT-GNN → evaluation)
python main.py
```

This will:
1. Download and featurize all three MoleculeNet datasets
2. Run EDA and save plots to `results/plots/`
3. Train single-task GNN baselines (3 seeds each)
4. Train the MT-GNN (3 seeds)
5. Evaluate on test sets and produce:
   - `results/results_table.csv` — main comparison table
   - `results/all_results.json` — raw metrics per task
   - `results/plots/` — ROC curves, PR curves, learning curves, EDA plots

**Expected runtime on RTX 5070 (12GB): ~2–3 hours total**

---

## Key Configuration (config.py)

| Parameter | Value | Notes |
|---|---|---|
| `SEEDS` | [42, 123, 7] | 3 seeds for statistical robustness |
| `EPOCHS` | 100 | With early stopping (patience=20) |
| `BATCH_SIZE` | 256 | Tuned for RTX 5070 12GB VRAM |
| `HIDDEN_DIM` | 256 | GIN hidden dimension |
| `NUM_GIN_LAYERS` | 4 | Following Xu et al. (2019) |
| `LEARNING_RATE` | 1e-3 | Adam + cosine annealing |

---

## Architecture

```
SMILES string
     ↓
Molecular Graph (RDKit)
     ↓
4-layer GIN Encoder (shared)     ← Xu et al., ICLR 2019
     ↓
Global Mean Pooling
  [256-dim molecular embedding]
     ↙           ↓            ↘
Head: Sol    Head: Tox    Head: Perm
(MSE loss)  (BCE+weight) (BCE+weight)
```

---

## References

1. Leeson & Springthorpe (2007). *Nature Reviews Drug Discovery*
2. Gilmer et al. (2017). Neural message passing. *ICML*
3. Amidon et al. (1995). BCS classification. *Pharmaceutical Research*
4. Wu et al. (2018). MoleculeNet. *Chemical Science*
5. Xu et al. (2019). How powerful are GNNs? *ICLR*
6. Sosnin et al. (2019). MTL survey in chemoinformatics. *Molecular Informatics*
7. Kendall et al. (2018). Uncertainty loss weighting. *CVPR*
8. Wishart et al. (2018). DrugBank 5.0. *Nucleic Acids Research*
