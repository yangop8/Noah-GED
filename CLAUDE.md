# CLAUDE.md

## Project Overview

Noah-GED is a PyTorch implementation of the paper **"Noah: Neural-optimized A* Search Algorithm for Graph Edit Distance Computation"** (ICDE 2021). It combines A* search with Graph Neural Networks (GNNs) to compute approximate Graph Edit Distance (GED) — a classical graph similarity metric. The approach uses Graph Path Networks (GPN) to learn the estimated cost function h(.) for A* search, and supports elastic beam sizes for search space reduction.

**Authors:** Lei Yang, Lei Zou (Peking University)

## Repository Structure

```
Noah-GED/
├── src/                  # Core source code
│   ├── main.py           # Entry point for training/evaluation
│   ├── parser.py         # CLI argument definitions
│   ├── gpn.py            # GPN model + GPNTrainer (main neural network)
│   ├── layers.py         # Custom PyTorch modules (Attention, Matching, TensorNetwork)
│   ├── utils.py          # Data loading, graph processing, metrics
│   ├── ged.py            # A* search algorithms (standalone GED computation)
│   ├── ged_remote.py     # Flask-compatible GED computation wrapper
│   ├── refine.py         # ReGNN alternative model architecture
│   └── fine_tune.py      # Fine-tuning wrapper for downstream tasks
├── util/                 # Utility/preprocessing scripts
│   ├── ged_gen.py        # Pre-compute GED ground truth (parallel processing)
│   ├── sample_beam.py    # Generate elastic beam sizes
│   ├── start_gen.py      # Generate optimal start nodes for A*
│   ├── partition.py      # Partition datasets by class
│   ├── plot.py           # Graph visualization (PNG output)
│   └── syn_gen.py        # Synthetic graph dataset generation
├── simple.py             # Flask web backend (upload graphs, query GED)
├── 2692.gexf, 2693.gexf  # Sample graph data files
├── README.md             # Project documentation
└── LICENSE               # MIT License
```

## Tech Stack

- **Language:** Python 3
- **ML Framework:** PyTorch 1.3.1 with CUDA support
- **Graph Neural Networks:** PyTorch Geometric 1.3.2 (GCNConv, GINConv)
- **Graph Processing:** NetworkX 2.3
- **Optimization:** Munkres (Hungarian algorithm for bipartite matching)
- **Web Backend:** Flask with flask-cors
- **Parallel Processing:** pp (Parallel Python) for GED ground truth generation
- **Data Formats:** GEXF and GXL graph files, parsed via NetworkX / xml.etree.ElementTree

## Key Commands

### Training

```bash
# Generate pre-training GEDs (ground truth):
python util/ged_gen.py

# Train a GPN model (run from project root):
python src/main.py --dataset ./AIDS700nef/ --epochs 5 --gnn-operator gcn

# Fine-tuning with elastic beam size:
python util/sample_beam.py
python src/main.py --beamsize --dataset ./AIDS700nef/
```

### GED Computation

```bash
# Run Noah A* search on two graphs:
python src/ged.py GRAPH_1 GRAPH_2 Noah BEAMSIZE GEN_FLAG
```

### Web Interface

```bash
# Start Flask backend (port 5000):
python simple.py
```

**Endpoints:**
- `GET /hello` — health check
- `POST /upload` — upload GEXF graph files, returns base64-encoded graph images
- `POST /query` — compute GED between uploaded graphs (JSON body with `alg`, `method`, optional `function`, `beamsize`)

### Utilities

```bash
python util/start_gen.py    # Generate optimal start nodes
python util/syn_gen.py      # Generate synthetic graph datasets
python util/partition.py    # Partition dataset by class
python util/plot.py         # Visualize graphs
```

## Dependencies

```
munkres==1.1.4
networkx==2.3
numpy==1.13.3
pandas==0.23.4
scikit-learn==0.20.0
pp==1.6.4.4
pytorch==1.3.1
torch-cluster==1.4.5
torch-geometric==1.3.2
torch-scatter==1.4.0
torch-sparse==0.4.3
torchvision==0.2.1
tqdm==4.40.2
flask
flask-cors
```

There is no `requirements.txt` or `setup.py`. Dependencies must be installed manually. PyTorch Geometric and its extensions (torch-cluster, torch-scatter, torch-sparse) require version-specific installation matching the PyTorch and CUDA versions.

## Architecture & Key Concepts

### GPN Model (`src/gpn.py`)

The Graph Path Network is the core neural model:

1. **Three-layer GNN encoder** (GCNConv or GINConv selectable via `--gnn-operator`)
   - Layer sizes: 128 → 64 → 32 (configurable via `--filters-1/2/3`)
   - Each layer: Convolution → ReLU → Dropout
2. **Attention module** — produces graph-level embeddings from node embeddings
3. **Matching module** — gathers cross-graph information between graph pairs
4. **Tensor Network module** — computes similarity vectors from paired embeddings
5. **Fully connected layers** — predict final similarity score

The `GPNTrainer` class wraps training, data loading, and evaluation.

### A* Search (`src/ged.py`)

Implements multiple A* variants:
- **A*-Beamsearch** — standard A* with beam width constraint
- **A*-Pathlength** — A* with path-length-based pruning
- **Lower bounds:** Hungarian algorithm, bipartite matching (VJ), anchor-aware bounds
- **Noah integration** — uses GPN predictions as the heuristic h(.) function

### Custom Layers (`src/layers.py`)

- `AttentionModule` — weighted mean pooling with learnable attention weights
- `MatchingModule` — cross-graph information aggregation
- `TenorNetworkModule` — bilinear tensor interaction for similarity scoring (note: class is named `TenorNetworkModule`, not `TensorNetworkModule`)

### Data Pipeline (`src/utils.py`)

- Loads graphs from GEXF/GXL files via NetworkX
- One-hot encodes node labels using a global label dictionary (persisted via pickle)
- Converts graphs to PyTorch Geometric format (edge_index tensors)
- Augments graphs with a "super node" connected to all other nodes
- Ground-truth GEDs loaded from tab-separated text files

## Training Configuration (CLI Arguments)

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `./AIDS700nef/` | Dataset directory |
| `--epochs` | 5 | Training epochs |
| `--filters-1` | 128 | 1st GNN layer size |
| `--filters-2` | 64 | 2nd GNN layer size |
| `--filters-3` | 32 | 3rd GNN layer size |
| `--tensor-neurons` | 8 | Tensor network neurons |
| `--bottle-neck-neurons` | 4 | Bottleneck layer neurons |
| `--batch-size` | 128 | Graph pairs per batch |
| `--bins` | 16 | Histogram bins (SimGNN mode) |
| `--dropout` | 0.5 | Dropout probability |
| `--learning-rate` | 0.001 | Adam learning rate |
| `--weight-decay` | 5e-4 | Adam weight decay |
| `--gnn-operator` | `gcn` | GNN operator (`gcn` or `gin`) |
| `--histogram` | False | Enable SimGNN histogram mode |
| `--combinatorial` | False | Switch evaluation mode |
| `--beamsize` | False | Enable elastic beam size training |

## Datasets

Supported datasets (stored as GEXF or GXL graph files):
- **AIDS700nef** — molecular graphs with node labels (from SimGNN)
- **IMDB** — movie collaboration graphs without node labels (from SimGNN)
- **GREC** — symbol recognition graphs (from IAM Graph Database)
- **Synthetic** — generated via NetworkX (`util/syn_gen.py`)

Dataset directory structure expected: `{dataset}/train/` and `{dataset}/test/` containing graph files. Ground-truth GED files are tab-separated text stored alongside the dataset.

## Code Conventions

- **No automated tests or CI** — this is an academic research codebase
- **No linting or formatting tools** configured
- **Docstrings** present on all classes and most methods (parameter descriptions in `:param:` format)
- **GPU assumed** — code uses `.cuda()` calls throughout; will fail without CUDA-capable GPU
- **Global state** — label dictionaries are loaded/saved via pickle files; paths are often hardcoded
- **Commented-out code** — `main.py` uses commented blocks to toggle between training, scoring, and fine-tuning modes
- **Import paths** assume `src/` is on `sys.path` (run scripts from appropriate directory or ensure `src/` is in PYTHONPATH)

## Important Caveats

1. **CUDA required** — The code uses `.cuda()` directly (not `.to(device)`) and will crash on CPU-only systems without modification.
2. **Hardcoded paths** — Many file paths (dataset directories, pickle files, GED files) are hardcoded and need manual adjustment for different environments.
3. **No dependency lockfile** — PyTorch Geometric ecosystem requires careful version matching between PyTorch, CUDA, and the torch-geometric extensions.
4. **Entry point toggling** — `src/main.py` uses commented/uncommented code blocks to switch between training (`trainer.fit()`), evaluation (`trainer.score()`), and fine-tuning. Modify the file directly to change behavior.
5. **Python path dependencies** — Source files in `src/` import each other without package prefixes (e.g., `from utils import ...`), so the working directory or PYTHONPATH must include `src/`.
