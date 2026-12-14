# GraphSense Week 4 — First Graph Neural Networks Summary

**Benchmark:** `data_large_v2` (5 data seeds 42–46 × 3 train seeds for neural models), target `y_onset_next_7d` (healthy node-days only). Neural models receive `node_only` (64 features) only.
**Frozen MLP (VAL-tuned):** `{'hidden_dim': 64, 'num_layers': 1, 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 0.0001, 'loss_type': 'bce'}`
**Frozen GCN (VAL-tuned):** `{'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 0.0001, 'direction': 'upstream', 'loss_type': 'bce'}`

## 1. Main Test Comparison (`y_onset_next_7d`, Mean ± Std)
| Model | PR-AUC | ROC-AUC | Recall@P80 | Exog PR-AUC | Prop PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prevalence | **0.0886 ± 0.0287** | 0.5000 | 0.0000 | 0.0219 | 0.0302 | 0.0814 |
| XGBoost (node_only) | **0.1749 ± 0.0565** | 0.6553 | 0.0093 | 0.0214 | 0.1217 | 0.2374 |
| XGBoost (node_neighbour_v2) | **0.2119 ± 0.0572** | 0.6647 | 0.0023 | 0.0214 | 0.2048 | 0.2369 |
| MLP | **0.1576 ± 0.0643** | 0.6411 | 0.0015 | 0.0178 | 0.1037 | 0.2599 |
| GCN (upstream, L=2) | **0.1891 ± 0.0622** | 0.6504 | 0.0024 | 0.0175 | 0.1762 | 0.2488 |
| GCN (edge-shuffled) | **0.1534 ± 0.0623** | 0.6314 | 0.0018 | 0.0172 | 0.1030 | 0.2642 |
| GCN (reversed) | **0.1476 ± 0.0605** | 0.6288 | 0.0005 | 0.0176 | 0.0940 | 0.2574 |

## 2. Per-Tier Test PR-AUC
| Model | Raw Material | Component | Manufacturer | Dist Center | Retailer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prevalence | 0.0557 | 0.0808 | 0.1009 | 0.1290 | 0.1440 |
| XGBoost (node_only) | 0.0892 | 0.2038 | 0.1916 | 0.1662 | 0.1873 |
| XGBoost (node_neighbour_v2) | 0.0908 | 0.2231 | 0.2077 | 0.2439 | 0.2560 |
| MLP | 0.0723 | 0.1680 | 0.1689 | 0.1847 | 0.1835 |
| GCN (upstream, L=2) | 0.0696 | 0.1733 | 0.1916 | 0.2579 | 0.2446 |
| GCN (edge-shuffled) | 0.0706 | 0.1643 | 0.1585 | 0.1836 | 0.1776 |
| GCN (reversed) | 0.0724 | 0.1522 | 0.1672 | 0.1699 | 0.1761 |

## 3. Paired Statistical Comparisons vs `XGBoost (node_neighbour_v2)`
| Comparison | Mean Model | Mean Ref | Paired Diff | Wilcoxon p | 14d Block Boot 95% CI | Sig? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prevalence vs XGBoost (node_neighbour_v2) | 0.0886 | 0.2119 | -0.1233 ± 0.0399 | 0.0625 | [-0.1556, -0.0855] | YES |
| XGBoost (node_only) vs XGBoost (node_neighbour_v2) | 0.1749 | 0.2119 | -0.0369 ± 0.0407 | 0.1250 | [-0.0472, -0.0045] | YES |
| MLP vs XGBoost (node_neighbour_v2) | 0.1576 | 0.2119 | -0.0542 ± 0.0362 | 0.0625 | [-0.0763, -0.0241] | YES |
| GCN (upstream, L=2) vs XGBoost (node_neighbour_v2) | 0.1891 | 0.2119 | -0.0228 ± 0.0111 | 0.0625 | [-0.0525, -0.0054] | YES |
| GCN (edge-shuffled) vs XGBoost (node_neighbour_v2) | 0.1534 | 0.2119 | -0.0584 ± 0.0312 | 0.0625 | [-0.0862, -0.0286] | YES |
| GCN (reversed) vs XGBoost (node_neighbour_v2) | 0.1476 | 0.2119 | -0.0643 ± 0.0345 | 0.0625 | [-0.0839, -0.0286] | YES |

## 4. Depth & Direction Analysis
### Depth (`L = 1..4`)
| L | Overall PR-AUC | Propagated PR-AUC | Exogenous PR-AUC |
| :---: | :---: | :---: | :---: |
| 1 | 0.1873 | 0.1658 | 0.0174 |
| 2 | 0.1928 | 0.1853 | 0.0181 |
| 3 | 0.1866 | 0.1767 | 0.0175 |
| 4 | 0.1866 | 0.1706 | 0.0181 |

### Direction
| Direction | Overall PR-AUC | Propagated PR-AUC | Exogenous PR-AUC |
| :--- | :---: | :---: | :---: |
| `bidirectional` | 0.1747 | 0.1482 | 0.0183 |
| `downstream` | 0.1502 | 0.0850 | 0.0204 |
| `upstream` | 0.1914 | 0.1769 | 0.0179 |

## 5. Key Conclusions
- **Does message passing help?** GCN (upstream, L=2) achieves **0.1891** vs MLP **0.1576** (gain `+0.0315`) and vs XGBoost `node_neighbour_v2` **0.2119** (diff `-0.0228`).
- **Where does it help?** On propagated onsets, GCN (upstream, L=2) reaches **0.1762** vs MLP **0.1037** and XGBoost `node_neighbour_v2` **0.2048**.
- **Are gains robust to controls?** Edge-shuffling drops GCN from **0.1891** to **0.1534** (toward MLP), and reversing edges gives **0.1476**.
- **Frozen config for Week 5:** `{'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 0.0001, 'direction': 'upstream', 'loss_type': 'bce'}` (single-task `y_onset_next_7d`, `node_only` standardised on train).