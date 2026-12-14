# GraphSense: Multi-Echelon Supply Chain Disruption Management

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10 | 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.3+-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.3+">
  <img src="https://img.shields.io/badge/PyG-2.5+-3C2179?style=flat" alt="PyG 2.5+">
  <img src="https://img.shields.io/badge/XGBoost-2.1+-1B998B?style=flat" alt="XGBoost">
  <img src="https://img.shields.io/badge/Tests-57%20Passed-success?style=flat" alt="Tests 57 Passed">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat" alt="License: MIT">
</p>

**GraphSense** is an end-to-end framework combining **Spatio-Temporal Graph Neural Networks (GNNs)** and **Large Language Models (LLMs)** for multi-echelon supply chain disruption forecasting, propagation path tracking, and automated explainable root-cause attribution.

By fusing discrete-event physical network dynamics (lead times, inventory safety stocks, spot market price shocks, and capacity deficits) with unstructured multimodal news intelligence, GraphSense predicts both persistent disruption states and early-stage disruption onset.

**Scope:** all data is synthetic, and the language models are small ones that run locally. Current results and open problems are in [STATUS.md](STATUS.md).

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Quickstart & Installation](#quickstart--installation)
- [Data Pipeline & Simulation](#data-pipeline--simulation)
- [Dataset Loading & Causal Embargoing](#dataset-loading--causal-embargoing)
- [Results](#results)
- [Baseline Benchmark Results](#baseline-benchmark-results)
- [Reproducing Everything](#reproducing-everything)
- [Comprehensive Data Dictionary](#comprehensive-data-dictionary)
- [Verification & Unit Tests](#verification--unit-tests)
- [License & Citation](#license--citation)

---

## Key Capabilities

1. **Multi-Echelon Physical Topology**
   - Explicit directed acyclic graph (DAG) modeling 5 real-world tiers:
     $$\text{Raw Materials (RM)} \longrightarrow \text{Component Suppliers (CS)} \longrightarrow \text{Manufacturers (MF)} \longrightarrow \text{Distribution Centers (DC)} \longrightarrow \text{Retailers (RT)}$$
   - Captures single-source vulnerabilities, multi-source supplier dependency fractions ($\sum w_i = 1.0$), and multimodal freight transit modes (sea, air, rail, road).

2. **Physically Grounded Disruption Simulation**
   - Endogenous inventory depletion dynamics with order transit lag delays.
   - Spot market cost surges during regional bottlenecks.
   - Ground-truth edge attribution tracking ($\text{contribution} = w_{ij} \times [1 - \text{fill\_rate}_i]$) for quantitative Explainable AI (XAI) validation.

3. **Leakage-Free Spatio-Temporal Protocol**
   - Strict chronological train/validation/test splits (60% / 20% / 20%).
   - Automatic 7-day lookahead boundary embargoing ($[t_{\text{boundary}} - H, t_{\text{boundary}} - 1]$) guaranteeing zero label leakage.
   - Forward-fill temporal imputation using training split medians with full reversibility.

4. **Dual Forecasting Formulation**
   - **Disruption State ($y_{\text{disrupt}}$)**: Predicts whether facility fill rate falls below 80% across the next 7 days.
   - **Onset Emergence ($y_{\text{onset}}$)**: Evaluated *strictly on currently-healthy nodes* ($\text{disrupted\_now} = 0$), measuring early-warning shock emergence rather than trivial persistence.

---

## System Architecture

```mermaid
flowchart TD
    subgraph DataEngine["1. Data Engine & Physical Simulation"]
        Sim["Multi-Echelon Simulator\n(140 Nodes, 5 Echelons, Transit Lags)"] --> RawData["Static Nodes, Edges, Time-series, Shocks"]
        NewsEngine["Synthetic News Stream\n(Credibility, Polarity, Entities)"] --> RawData
    end

    subgraph FeaturePipeline["2. Feature Engineering & Causal Preprocessing"]
        RawData --> Embargo["Temporal Split & Boundary Embargo\n(Purge H=7 Lookahead Overlap)"]
        Embargo --> FeatNode["Node Features (64D)\n- Static Attributes (16D)\n- Causal Lags (t-1, t-3, t-7)\n- Rolling 7-day μ, σ, Δ"]
        FeatNode --> FeatGraph["Neighbor Graph Features (112D)\n- 1-Hop In/Out Aggregates\n- Weighted Supplier Means\n- 2-Hop Upstream Aggregates"]
    end

    subgraph ModelingEngine["3. Predictive & Explanatory Models"]
        FeatGraph --> MLBaselines["Tabular Baselines\n- Balanced Logistic Regression\n- Scale-Pos XGBoost"]
        FeatGraph --> SpatioTemporalGNN["Spatio-Temporal GNN\n(GATv2 / Spatio-Temporal GraphConv)"]
        SpatioTemporalGNN --> Preds["Dual Target Predictions\n• y_disrupt (General Risk)\n• y_onset (Early Shock Warning)"]
    end

    subgraph XAI_LLM["4. Explanation & Decision Support"]
        Preds --> EdgeAttribution["GNN Edge Attribution vs.\nGround-Truth Shortfall Deficits"]
        EdgeAttribution --> LLM["LLM Synthesis\n(Cross-examines News & Edge Paths)"]
        LLM --> ActionableReport["Root-Cause Briefing &\nMitigation Directives"]
    end
```

---

## Repository Structure

```
Graphsense/
├── configs/
│   └── default.json               # Simulation and experiment hyperparameters
├── data/                          # Multi-seed synthetic supply chain datasets
│   ├── seed_42/                   # Tensors, CSV tables, meta schemas
│   ├── seed_43/
│   └── seed_44/
├── data_large_v1/, data_large_v2/ # 1,095 days, 150 events, seeds 42-46 (generated, git-ignored)
├── generate_synthetic_supply_chain.py      # Simulator v1
├── generate_synthetic_supply_chain_v2.py   # Simulator v2 (noisier observations; --version v1 matches v1)
├── scripts/
│   ├── make_data.sh               # Shell pipeline to generate multi-seed datasets
│   └── explore.py                 # Network topology and shock exploratory analysis
├── src/graphsense/                # Core GraphSense library
│   ├── __init__.py
│   ├── baselines.py               # Prevalence, Persistence, Logistic, and XGBoost models
│   ├── data.py                    # PyG Data loader, split embargoing, imputation
│   ├── eval.py                    # PR-AUC, ROC-AUC, Recall@P80, per-tier metrics
│   ├── features.py                # Causal lag generator & 2-hop topological neighbor aggregator
│   ├── run_baselines.py           # Week 2 baselines
│   ├── run_week3.py               # Feature ablations, onset decomposition
│   ├── models.py, train_gnn.py, run_week4.py    # MLP and GCN, with graph controls
│   ├── models_w5.py, explain.py   # GATv2, temporal GAT, explainers
│   ├── run_week5_corrected.py     # Corrected Week 5 evaluation (use instead of run_week5.py)
│   ├── llm.py, news_extraction.py # Local LLM client, news classification
│   ├── memo.py                    # Root-cause memos and the evidence checker
│   ├── run_week7.py, closed_loop.py             # Stress tests, feedback loop
│   ├── demo.py, paper_figures.py  # Offline demo page, paper figures
│   ├── stats.py                   # Wilcoxon test and block bootstrap
│   └── utils.py                   # Reproducibility seeds and path helpers
├── tests/                         # Pytest suite (57 tests)
├── results/                       # Benchmark outputs and figures
│   ├── demo.html                  # Offline demo (open in a browser)
│   ├── week*_summary.md           # One summary per stage
│   ├── baselines.csv              # Aggregated metrics across seeds 42, 43, 44
│   ├── baselines.md               # Publication-ready Markdown baseline tables
│   └── figures/                   # High-resolution network & performance visualizations
├── audit/                         # Audit verification and diagnostic test suite
├── pyproject.toml                 # Package configuration
└── requirements.txt               # Pinned dependencies
```

---

## Quickstart & Installation

### 1. Prerequisites
- Python **3.10** or **3.11**
- macOS, Linux, or WSL2

### 2. Setup Environment
```bash
# Clone the repository
git clone https://github.com/shiva2609/GraphSense.git
cd GraphSense

# Create and activate virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Install GraphSense in editable mode
pip install -e .
```

---

## Data Pipeline & Simulation

GraphSense includes a multi-echelon discrete-event simulator (`generate_synthetic_supply_chain.py`) modeling 140 industrial facilities across 5 echelons with haversine transit distances, transportation modes, and stochastic exogenous shocks.

To generate the standard datasets for seeds `42`, `43`, and `44`:

```bash
bash scripts/make_data.sh
```

Outputs generated in `data/seed_<ID>/`:
* `nodes.csv`: Static facility attributes (capacity, resilience, financial health, coordinates).
* `edges.csv`: Directed supplier $\to$ buyer dependency links with contract types.
* `node_timeseries.csv`: 365 daily steps of observed signals (inventory, fill rate, lead time ratio).
* `events.csv`: Exogenous shock records (hurricanes, port strikes, cyberattacks).
* `news.csv`: Multimodal unstructured news text with credibility and sentiment labels.
* `edge_attribution.csv`: Ground-truth edge transmission shortfall contributions.
* `graph_tensors.npz`: Compact tensor matrices ready for PyTorch Geometric.

---

## Dataset Loading & Causal Embargoing

GraphSense enforces strict causal discipline. Target labels look ahead $H = 7$ days. When loading data, boundary days are quarantined to prevent train-test contamination:

```python
from graphsense.data import load_dataset, get_snapshot

# Load seed 42 with automatic boundary leakage purging
data = load_dataset("data/seed_42", purge_boundary_leakage=True)

print(data)
# Data(
#   x=[140, 16],               # Static facility features
#   edge_index=[2, 249],       # Directed supplier-to-buyer edges
#   edge_attr=[249, 8],        # Edge attributes (transit mode, distance, dependency)
#   x_dyn=[365, 140, 6],       # Daily observable time-series
#   y_disrupt=[365, 140],      # Forward 7-day disruption target
#   y_onset=[365, 140]         # Forward 7-day onset target
# )

# Extract single time-step snapshot for message passing
snapshot_t = get_snapshot(data, t=120)
print(snapshot_t.x.shape)      # [140, 22] (16 static + 6 dynamic features)
```

---

## Results

Predicting a **new** disruption within 7 days on `data_large_v2`: 5 simulated networks, 1,095 days and 150 events each. Guessing scores 0.089. Details, confidence intervals and limits are in [STATUS.md](STATUS.md).

| Model | Test PR-AUC |
|---|---:|
| XGBoost (node_neighbour_v2) | 0.2147 ± 0.0517 |
| GATv2 (L=2) | 0.1955 ± 0.0673 |
| GCN (upstream, L=2) | 0.1864 ± 0.0589 |
| TemporalGAT (K=7) | 0.1779 ± 0.0591 |
| TemporalGAT (K=14) | 0.1773 ± 0.0662 |
| XGBoost (node_only) | 0.1742 ± 0.0658 |
| MLP | 0.1549 ± 0.0686 |

- **Supplier information helps.** It adds 0.041 to XGBoost, and the graph models beat an MLP with the same inputs.
- **The graph models do not beat XGBoost** with supplier features.
- **Attention is a poor explanation here.** Ranking suppliers by unusual readings, or by share of supply, finds the true cause better than attention does.
- **Local LLMs classify news well**: 74% to 86% of 58 reworded headlines fully correct. Adding news gives a gain of about 0.01.
- **LLM root-cause memos are not reliable yet.** At best 81% pass the automatic evidence check, and they name the true supplier less often than a random pick would.
- **Retraining on alert outcomes did not help**, and hurt slightly when the type of shock changed.

Summaries: [Week 5](results/week5c_summary.md), [news](results/week6_news_summary.md), [memos](results/week6_memo_summary.md), [stress tests](results/week7_stress_summary.md), [closed loop](results/week7_closed_loop_summary.md). To see example alerts, open `results/demo.html` in a browser.

---

## Baseline Benchmark Results

These are the Week 2 results on the small v1 dataset (365 days, 30 events). Evaluated across test sets for seeds **42, 43, and 44** with chronological splits and embargoing:

### Primary Test Performance Summary

| Target | Model | Feature Set | PR-AUC (Primary) ↑ | ROC-AUC ↑ | F1 Score ↑ | Recall @ P80 ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Disruption State** (`y_disrupt`) | **XGBoost** | `node_only` | **0.9012 ± 0.0656** | **0.9439 ± 0.0258** | 0.8319 ± 0.0843 | **0.8241 ± 0.1142** |
| Disruption State (`y_disrupt`) | XGBoost | `node_neighbour` | 0.8972 ± 0.0721 | 0.9428 ± 0.0270 | 0.8326 ± 0.0861 | 0.8194 ± 0.1261 |
| Disruption State (`y_disrupt`) | Logistic Regression | `node_neighbour` | 0.8846 ± 0.0800 | 0.9276 ± 0.0374 | 0.8101 ± 0.0955 | 0.8011 ± 0.1292 |
| Disruption State (`y_disrupt`) | Prevalence Baseline | `node_neighbour` | 0.2235 ± 0.0785 | 0.5000 ± 0.0000 | 0.3607 ± 0.1092 | 0.0000 ± 0.0000 |
| Disruption State (`y_disrupt`) | *Oracle Persistence (Ref)* | `reference` | 0.8282 ± 0.0823 | 0.9028 ± 0.0477 | 0.8823 ± 0.0577 | 0.8124 ± 0.0967 |
| **Onset Emergence** (`y_onset`) | **XGBoost** | `node_neighbour` | **0.2157 ± 0.0545** | **0.7111 ± 0.0596** | **0.1555 ± 0.0931** | **0.0560 ± 0.0769** |
| Onset Emergence (`y_onset`) | Logistic Regression | `node_neighbour` | 0.1076 ± 0.0803 | 0.6435 ± 0.0739 | 0.1134 ± 0.1129 | 0.0023 ± 0.0027 |
| Onset Emergence (`y_onset`) | Prevalence Baseline | `node_neighbour` | 0.0494 ± 0.0321 | 0.5000 ± 0.0000 | 0.0930 ± 0.0574 | 0.0000 ± 0.0000 |

> Predicting an ongoing disruption is easy here because the simulator's on-time delivery, utilisation and spot price signals almost reveal it. Predicting a new onset is the real task, and these test splits hold only 3 to 7 events each. Use the larger dataset above for conclusions.

### Reproducing Baselines
```bash
python -m graphsense.run_baselines
```

---

## Comprehensive Data Dictionary

<details>
<summary><b>Click to expand full schema specifications</b></summary>

### 1. `nodes.csv` (Static Facility Attributes)
* `node_id`: Unique integer identifier ($0 \dots N-1$).
* `name`: Facility code name prefixed by tier (`RM_xxx`, `CS_xxx`, `MF_xxx`, `DC_xxx`, `RT_xxx`).
* `echelon`: Supply chain tier index ($0$: Raw Material, $1$: Component Supplier, $2$: Manufacturer, $3$: Distribution Center, $4$: Retailer).
* `capacity`: Daily processing throughput capacity (units/day).
* `resilience`: Internal shock absorption coefficient in $[0, 1]$.
* `financial_health`: Balance sheet stability rating in $[0, 1]$ governing bankruptcy resistance.
* `base_reliability`: Nominal order fulfillment reliability in $[0, 1]$.
* `criticality`: Downstream buyer dependency importance score in $[0, 1]$.
* `port_dependent`: Binary indicator ($1$ if dependent on maritime harbor routes).

### 2. `edges.csv` (Supplier $\to$ Buyer Physical Links)
* `edge_id`: Unique directed edge identifier.
* `src`: Upstream supplier node ID.
* `dst`: Downstream buyer node ID.
* `distance_km`: Haversine physical transit distance in kilometers.
* `transport_mode`: Freight transit mode (`road`, `rail`, `sea`, `air`).
* `lead_time_days`: Physical shipping transit duration in days.
* `dependency_weight`: Normalized share of buyer's inbound volume sourced via this edge ($\sum w = 1.0$).
* `is_single_source`: Binary flag ($1$ if buyer has no alternative supplier).

### 3. `node_timeseries.csv` (Daily Observations)
* `day`: Simulation day index ($0 \dots T-1$).
* `inventory_days`: Current safety stock in days of forward production cover.
* `utilization`: Operational capacity utilization fraction in $[0, 1]$.
* `on_time_delivery`: Observed historical delivery punctuality in $[0, 1]$.
* `lead_time_ratio`: Observed transit time divided by contracted baseline.
* `output_fill_rate`: Fraction of demanded output successfully produced and shipped ($< 0.80$ defines disruption).
* `y_disrupt_next_7d`: Target indicator for disruption occurrence in $[t+1, t+7]$.
* `y_onset_next_7d`: Target indicator for new disruption emergence in $[t+1, t+7]$ given $\text{healthy at } t$.

### 4. `edge_attribution.csv` (Ground-Truth Explanations)
* `day`: Day shortfall crossed the physical transit edge.
* `edge_id`: Edge carrying the deficit.
* `contribution`: Weighted shortfall: $w_{ij} \times (1 - \text{fill\_rate}_i)$.
* `dst_node`: Buyer affected by the upstream shortfall.

</details>

---

## Verification & Unit Tests

GraphSense includes an automated test suite verifying graph acyclicity, degree bounds, split independence, temporal causality, and feature shapes:

```bash
# Run pytest verification suite
pytest tests/ -v
```

---

## Reproducing Everything

Weeks 6 and 7b need [Ollama](https://ollama.com) running locally with `qwen2.5:3b` and `llama3.2:3b`. Nothing is sent to an outside service. Run in this order; times are from a 10-core laptop, often with other jobs running.

| Command | Output | Time |
|---|---|---:|
| `bash scripts/make_data.sh` | `data/` | 1 min |
| `python -m graphsense.run_baselines` | `results/baselines.*` | 1 min |
| `python -m graphsense.run_week3` | Large datasets, `results/week3_*` | 30+ min |
| `python -m graphsense.run_week4` | `results/week4_*` | 25+ min |
| `python -m graphsense.run_week5_corrected` | `results/week5c_*`, evidence packs | 60 min |
| `python -m graphsense.news_extraction` | `results/week6_news_*` | 5 min |
| `python -m graphsense.memo` | `results/week6_memo*` | 90 min |
| `python -m graphsense.run_week7` | `results/week7_stress*` | 8 min |
| `python -m graphsense.closed_loop` | `results/week7_closed_loop*` | 5 min |
| `python -m graphsense.paper_figures` | `results/figures/paper_*` | seconds |
| `python -m graphsense.demo` | `results/demo.html` | seconds |

---

## License & Citation

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

If you use GraphSense in your research, please cite:

```bibtex
@article{graphsense2026,
  title={GraphSense: Multi-Echelon Supply Chain Disruption Management via Spatio-Temporal GNNs and LLMs},
  author={Shiva Kumar, V Kaustubha},
  journal={arXiv preprint},
  year={2026}
}
```
