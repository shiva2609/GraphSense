# GraphSense: Multi-Echelon Supply Chain Disruption Management

GraphSense is a hybrid Graph Neural Network (GNN) and Large Language Model (LLM) framework designed for smart supply chain disruption management. The GNN module models topological multi-echelon network dependencies to forecast disruption spread across upstream suppliers and downstream buyers, while the LLM module processes multimodal unstructured news text to explain propagation pathways and validate GNN predictions.

---

## 1. Environment Setup

GraphSense requires **Python 3.10+**. Follow these steps to initialize your local virtual environment:

```bash
# 1. Create a Python 3.10+ virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Upgrade pip and install pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Install GraphSense in editable development mode
pip install -e .
```

*Optional Experiment Tracking*: Uncomment `mlflow==2.15.1` in `requirements.txt` if you wish to track runs.

---

## 2. Synthetic Data Generation

GraphSense uses a multi-echelon physical simulation (`generate_synthetic_supply_chain.py`) modeling lead-time transit lags, inventory buffering, spot-market substitutions, and ground-truth edge attribution.

To generate the datasets for seeds `42`, `43`, and `44` using default arguments:

```bash
bash scripts/make_data.sh
```

Outputs are written to:
- `data/seed_42/`
- `data/seed_43/`
- `data/seed_44/`

Each directory contains:
- `nodes.csv`: Static facility attributes.
- `edges.csv`: Directed supplier-to-customer relationships.
- `node_timeseries.csv`: Daily observable signals and prediction targets.
- `events.csv`: Ground-truth exogenous disruption shocks.
- `news.csv`: Synthetic news articles with credibility and sentiment labels.
- `edge_attribution.csv`: Ground-truth edge transmission contributions for XAI evaluation.
- `graph_tensors.npz`: Compressed PyTorch-ready tensor arrays.
- `meta.json`: Feature schemas, shapes, and split codes.
- `config.json`: Complete simulation arguments for exact reproducibility.

---

## 3. Dataset Loading & Temporal Splitting

Load preprocessed PyTorch Geometric `Data` objects via `src/graphsense/data.py`:

```python
from graphsense.data import load_dataset, get_snapshot

# Load seed 42 with strict temporal boundary embargoing (zero label leakage)
data = load_dataset("data/seed_42", purge_boundary_leakage=True)

print(data)
# Data(x=[140, 16], edge_index=[2, 249], edge_attr=[249, 8],
#      x_dyn=[365, 140, 6], y_disrupt=[365, 140], y_onset=[365, 140], ...)

# Extract single time-step snapshot graph for GNN message passing
snapshot_t = get_snapshot(data, t=100)
print(snapshot_t.x.shape)  # [140, 22] (16 static + 6 dynamic features)
```

### Missingness Handling
Dynamic observable features contain ~2% missing entries (NaNs). `src/graphsense/data.py` treats NaNs via:
1. **Missingness Mask**: Preserves an exact boolean mask `x_dyn_missing` (`True` where NaN occurred).
2. **Forward-Fill**: Propagates the most recent observation forward across time per node and feature.
3. **Training Median Imputation**: Any initial NaNs (e.g., at $t=0$) are imputed using medians calculated solely from the training split to prevent validation/test leakage.
4. **Reversible**: Call `revert_imputation(data.x_dyn, data.x_dyn_missing)` to recover the raw un-imputed tensor.

### Temporal Splits & Boundary Leakage Purging
Because targets look forward over a horizon of $H = 7$ days ($[t+1, t+H]$):
- Training days near the boundary ($t \in [t_{\text{val\_start}} - H, t_{\text{val\_start}} - 1]$) have labels computed from validation set days.
- Validation days near the boundary ($t \in [t_{\text{test\_start}} - H, t_{\text{test\_start}} - 1]$) have labels computed from test set days.
- When `purge_boundary_leakage=True` (default), these 7 days prior to each split boundary are explicitly embargoed, guaranteeing strictly non-overlapping, leak-free evaluation.

---

## 4. Running Verification Tests

Run the full test suite with `pytest`:

```bash
pytest tests/test_data.py -v
```

Tests verify:
1. **DAG & Tier Hierarchy**: Confirms the network is acyclic, directed supplier $\to$ customer, with edges exclusively between adjacent echelons ($k \to k+1$, exactly 0 skip edges).
2. **Buyer Dependency Weights**: Confirms all inbound weights sum to $1.0 \pm 10^{-5}$ per customer.
3. **No Isolated Nodes**: Confirms every node has degree $> 0$ (all raw materials have out-degree $> 0$, all retailers have in-degree $> 0$).
4. **Leak-Free Temporal Splits**: Confirms disjoint splits, temporal monotonicity, and zero label leakage across boundaries.
5. **Tensor Shape Integrity**: Validates consistency between `graph_tensors.npz` and `meta.json`.
6. **Imputation Reversibility**: Validates exact recovery of raw NaN states.

---

## 5. Exploratory Analysis & Visualizations

To reproduce the exploratory analysis and generate paper figures:

```bash
python scripts/explore.py --data_dir data/seed_42 --out_dir results/figures
```

Generated figures in `results/figures/`:
- `network_by_tier.png`: Multi-echelon graph arranged by tier (RM $\to$ CS $\to$ MF $\to$ DC $\to$ RT) highlighting single-sourced bottleneck connections.
- `degree_distribution.png`: In-degree, out-degree, and customer in-degree by echelon.
- `single_source_share.png`: Vulnerability breakdown of single-sourced buyers across tiers.
- `node_timeseries_event.png`: Observed signals (fill rate, inventory, lead time, utilization) during an epicenter shock.
- `disruption_propagation.png`: Multi-tier disruption cascade over time paired with ground-truth edge attribution contributions.

---

## 6. Non-GNN Baselines & Evaluation Harness (Week 2)

Week 2 establishes standard tabular baselines and a reusable evaluation harness before training any GNN:

### Feature Sets
1. **`node_only` (64 features)**:
   - 16 static facility attributes.
   - 6 observable dynamic features at day $t$ (`inventory_days`, `utilization`, `on_time_delivery`, `lead_time_ratio`, `spot_price_index`, `news_risk_score`).
   - Causal lags at $t-1, t-3, t-7$ (18 features, clamped to day 0 with zero future leakage).
   - Rolling 7-day mean and std (12 features).
   - 7-day change ($x_t - x_{t-7}$, 6 features).
   - Missingness indicators at day $t$ (6 features).
2. **`node_neighbour` (112 features)**:
   - All 64 `node_only` features.
   - Direct upstream supplier mean, max, and min (18 features).
   - Dependency-weighted direct upstream supplier mean (6 features).
   - Direct downstream customer mean, max, and min (18 features).
   - 2-hop upstream supplier mean (6 features).

### Models Evaluated
- **Prevalence Baseline**: Predicts constant training class prevalence.
- **Oracle Persistence**: Empirical benchmark predicting current disrupted status (reference only, uses simulator ground truth).
- **Logistic Regression**: Class-balanced, standardized features, tuned $C$ and threshold on validation set.
- **XGBoost**: `scale_pos_weight` from class ratio, early stopping on validation set, tuned hyperparameters and threshold on validation set.

### Running the Baselines & Benchmark
```bash
python -m graphsense.run_baselines
```
Outputs:
- `results/baselines.csv`: Machine-readable metrics aggregated across seeds 42, 43, 44.
- `results/baselines.md`: Formatted publication markdown table with per-tier PR-AUC breakdown.
- `results/figures/baseline_pr_curves.png`: Precision-Recall curves on test set for both targets.

---

## 7. Comprehensive Data Dictionary

### `nodes.csv` (Static Facility Attributes)
- `node_id`: Unique integer identifier for each facility ($0 \dots N-1$).
- `name`: Facility code name prefixed by echelon (`RM_xxx`, `CS_xxx`, `MF_xxx`, `DC_xxx`, `RT_xxx`).
- `echelon`: Supply chain tier index ($0$: raw material, $1$: component supplier, $2$: manufacturer, $3$: distribution center, $4$: retailer).
- `node_type`: String name corresponding to the supply chain echelon.
- `country`: Operating country where the facility is located.
- `region`: Geographic world region of the facility (`Asia`, `Europe`, `N.America`, `S.America`).
- `lat`: Facility latitude in degrees ($-85^\circ$ to $+85^\circ$).
- `lon`: Facility longitude in degrees.
- `capacity`: Maximum daily production/processing throughput (units/day, lognormal distribution).
- `target_inventory_days`: Target buffer inventory level in days of forward production cover.
- `resilience`: Resilience parameter in $[0, 1]$ governing shock dampening capability.
- `financial_health`: Balance sheet stability rating in $[0, 1]$ governing bankruptcy resistance.
- `base_reliability`: Baseline probability in $[0, 1]$ of fulfilling orders on-time without operational delay.
- `base_utilization`: Baseline nominal operating capacity utilization rate in $[0.60, 0.85]$.
- `port_dependent`: Binary indicator ($1$ if facility depends on ocean freight shipping routes, $0$ otherwise).
- `in_degree`: Total count of upstream suppliers delivering to this facility.
- `out_degree`: Total count of downstream customer facilities supplied by this facility.
- `criticality`: Normalized downstream customer dependency criticality score in $[0, 1]$.

### `edges.csv` (Directed Supplier $\to$ Customer Links)
- `edge_id`: Unique integer identifier for the directed physical edge.
- `src`: Source facility node identifier (supplier, upstream tier $k-1$).
- `dst`: Destination facility node identifier (customer/buyer, downstream tier $k$).
- `distance_km`: Great-circle haversine physical transit distance in kilometers.
- `transport_mode`: Logistical transport method (`road`, `rail`, `sea`, `air`).
- `lead_time_days`: Physical shipment transit duration in days.
- `lag_days`: Discrete simulation propagation delay in days based on scaled lead time.
- `dependency_weight`: Fraction of buyer's total inbound input volume sourced from this supplier ($\sum = 1.0$ per buyer).
- `is_single_source`: Binary flag ($1$ if buyer relies solely on this supplier, $0$ if multi-sourced).
- `contract_type`: Commercial procurement arrangement (`long_term`, `framework`, `spot`).

### `node_timeseries.csv` (Daily Observations & Labels)
- `day`: Simulation calendar day index ($0 \dots T-1$).
- `node_id`: Target facility node identifier.
- `inventory_days`: Current available inventory stock in days of forward production cover.
- `utilization`: Observed operating capacity utilization fraction in $[0, 1]$.
- `on_time_delivery`: Observed historical order delivery punctuality rate in $[0, 1]$.
- `lead_time_ratio`: Ratio of current effective shipment lead time to nominal contracted lead time ($\ge 0.5$).
- `spot_price_index`: Relative price index of input purchases on the open spot market.
- `news_risk_score`: Trailing 7-day weighted negative sentiment and entity mention risk signal.
- `output_fill_rate`: Fraction of demanded output successfully produced and shipped in $[0, 1]$.
- `disrupted_now`: Binary indicator ($1$ if `output_fill_rate` $< 0.80$ on this day, $0$ otherwise).
- `y_disrupt_next_7d`: Binary target ($1$ if node experiences `output_fill_rate` $< 0.80$ at any point in days $t+1 \dots t+7$, $0$ otherwise).
- `y_onset_next_7d`: Binary target ($1$ if node is not currently disrupted but experiences disruption in days $t+1 \dots t+7$, $0$ otherwise).
- `y_severity_next_7d`: Continuous target measuring maximum capacity loss ($1 - \min \text{fill rate}$) over days $t+1 \dots t+7$.
- `label_valid`: Binary validity flag ($1$ if 7-day lookahead window lies within simulation timeframe, $0$ for final 7 days).
- `split`: Temporal split assignment string (`train`, `val`, `test`).

### `events.csv` (Exogenous Disruption Shocks)
- `event_id`: Unique integer identifier for the disruption event.
- `event_type`: Categorical disruption class (`natural_disaster`, `port_congestion`, `labor_strike`, `geopolitical`, `cyberattack`, `supplier_bankruptcy`).
- `epicenter_node`: Facility node identifier at the origin of the disruption shock.
- `epicenter_name`: Facility name at the epicenter.
- `country`: Operating country where the epicenter shock originates.
- `start_day`: Simulation day when the disruption begins.
- `duration_days`: Duration of the disruption shock in days.
- `severity`: Magnitude of initial capacity loss fraction at the epicenter in $[0, 1]$.
- `radius_km`: Geographic impact radius in km for regional disruptions ($0$ for node-level events).
- `n_affected`: Number of supply chain facilities within direct geographic or institutional scope.
- `affected_nodes`: Semicolon-delimited string of facility node IDs directly impacted by the shock.

### `news.csv` (Synthetic News for LLM Module)
- `news_id`: Unique integer identifier for the synthetic news article.
- `day`: Simulation day when the article was published.
- `date`: Calendar date of article publication (ISO-8601 `YYYY-MM-DD`).
- `headline`: Generated article headline text describing supply chain developments.
- `body`: Short narrative paragraph detailing operational status.
- `node_id`: Primary supply chain facility mentioned in the article.
- `entity`: Name of the referenced facility.
- `country`: Operating country referenced in the article.
- `phase`: Narrative lifecycle phase (`warning`, `onset`, `recovery`, `rumor`, `noise`).
- `event_type`: Associated disruption type, or `none` for noise articles.
- `event_id`: Identifier of linked event in `events.csv`, or $-1$ for rumors/noise.
- `is_true_event`: Ground-truth boolean flag (`True` if reporting an actual disruption, `False` if rumor or noise).
- `sentiment`: Synthetic sentiment polarity score in $[-1.0, 1.0]$.
- `source_reliability`: Synthetic publisher credibility score in $[0.0, 1.0]$.

### `edge_attribution.csv` (Ground-Truth Explanation Annotations)
- `day`: Simulation day when shortfall was transmitted downstream.
- `edge_id`: Directed edge identifier responsible for transmitting input deficit downstream.
- `contribution`: Weighted contribution of supplier shortfall to buyer deficit: $\text{dependency\_weight} \times (1 - \text{supplier\_fill\_rate})$.
- `dst_node`: Customer/buyer facility receiving the input shortfall.
- `dst_disrupted`: Binary status ($1$ if buyer's own output fill rate fell below 0.80 on this day, $0$ otherwise).

### `graph_tensors.npz` (Array Features)
- `x_static`: Static node feature array $[N, 16]$.
- `edge_index`: Graph connectivity coordinate array $[2, E]$.
- `edge_attr`: Static edge attribute array $[E, 8]$.
- `x_dyn`: Dynamic node feature array $[T, N, 6]$.
- `y_disrupt`: Forward 7-day binary disruption label array $[T, N]$.
- `y_onset`: Forward 7-day binary disruption onset label array $[T, N]$.
- `y_severity`: Forward 7-day continuous severity loss label array $[T, N]$.
- `disrupted_now`: Current day binary disruption status array $[T, N]$.
- `label_valid`: Simulation horizon validity boolean mask array $[T]$.
- `split`: Temporal split assignment code array $[T]$ ($0$: train, $1$: val, $2$: test).
- `edge_gt_contribution`: Ground-truth transmission attribution matrix $[T, E]$ for GNN explanation evaluation.

### Static Features (16 columns in `x_static`)
- `is_raw_material`: One-hot binary indicator for echelon 0 (raw material producer).
- `is_component_supplier`: One-hot binary indicator for echelon 1 (tier-1 component supplier).
- `is_manufacturer`: One-hot binary indicator for echelon 2 (final assembly manufacturer).
- `is_distribution_center`: One-hot binary indicator for echelon 3 (distribution center).
- `is_retailer`: One-hot binary indicator for echelon 4 (point-of-sale retailer).
- `lat_norm`: Latitude normalized to $[-1, 1]$ via $\text{lat} / 90$.
- `lon_norm`: Longitude normalized to $[-1, 1]$ via $\text{lon} / 180$.
- `log_capacity_z`: Standardized z-score of logarithmic facility capacity.
- `target_inv_days_norm`: Normalized target buffer inventory days ($\text{days} / 30$).
- `resilience`: Resilience parameter in $[0, 1]$ measuring internal shock dampening.
- `financial_health`: Balance sheet health in $[0, 1]$ governing bankruptcy resistance.
- `base_reliability`: Baseline fulfillment reliability fraction in $[0, 1]$.
- `in_degree_norm`: In-degree normalized by maximum network in-degree.
- `out_degree_norm`: Out-degree normalized by maximum network out-degree.
- `criticality`: Downstream dependency criticality score in $[0, 1]$.
- `port_dependent`: Binary indicator ($1$ if node connects to sea maritime shipping, $0$ otherwise).

### Edge Features (8 columns in `edge_attr`)
- `distance_norm`: Haversine physical transit distance divided by $10{,}000\text{ km}$.
- `lead_time_norm`: Expected shipment lead time divided by $30\text{ days}$.
- `dependency_weight`: Customer dependency fraction on this supplier ($\sum = 1.0$ per customer).
- `is_single_source`: Binary indicator ($1$ if supplier is customer's sole supplier, $0$ otherwise).
- `mode_road`: Binary one-hot indicator for road freight transit.
- `mode_rail`: Binary one-hot indicator for railway freight transit.
- `mode_sea`: Binary one-hot indicator for ocean cargo maritime shipping.
- `mode_air`: Binary one-hot indicator for air cargo transport.

### Dynamic Features (6 columns in `x_dyn`)
- `inventory_days`: Daily inventory buffer remaining in days of forward production cover.
- `utilization`: Daily facility operating capacity utilization rate in $[0, 1]$.
- `on_time_delivery`: Daily percentage of customer shipments delivered on schedule in $[0, 1]$.
- `lead_time_ratio`: Daily observed lead time divided by nominal contracted lead time ($\ge 0.5$).
- `spot_price_index`: Daily exponential moving average of raw material spot market pricing.
- `news_risk_score`: Daily trailing 7-day rolling score combining news volume, negative sentiment, and source reliability.

