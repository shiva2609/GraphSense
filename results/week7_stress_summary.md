# Week 7a: stress tests

Trained on clean `data_large_v2`, 5 data seeds (neural models: 3 training seeds each). Nothing is retrained unless marked native.

## Damaged telemetry (test PR-AUC, mean over seeds)

| Test | XGBoost (node_only) | XGBoost (node_neighbour_v2) | MLP | GCN (upstream, L=2) |
|---|---:|---:|---:|---:|
| clean | 0.1749 | 0.2119 | 0.1552 | 0.1886 |
| noise 0.5 SD | 0.1368 (-22%) | 0.1720 (-19%) | 0.1447 (-7%) | 0.1735 (-8%) |
| noise 1 SD | 0.1254 (-28%) | 0.1476 (-30%) | 0.1307 (-16%) | 0.1497 (-21%) |
| missing 20% | 0.1723 (-2%) | 0.2099 (-1%) | 0.1520 (-2%) | 0.1786 (-5%) |
| missing 50% | 0.1633 (-7%) | 0.1988 (-6%) | 0.1483 (-5%) | 0.1667 (-12%) |
| dead sites 20% | 0.1568 (-10%) | 0.1807 (-15%) | 0.1420 (-9%) | 0.1697 (-10%) |
| delay 3 days | 0.1414 (-19%) | 0.1752 (-17%) | 0.1397 (-10%) | 0.1739 (-8%) |
| delay 7 days | 0.1302 (-26%) | 0.1567 (-26%) | 0.1349 (-13%) | 0.1670 (-11%) |

## Unfamiliar shocks (same network, different events)

| World | Onset prevalence | Model | PR-AUC | ROC-AUC |
|---|---:|---|---:|---:|
| severe_macro | 0.182 | XGBoost (node_only) | 0.3125 | 0.6605 |
| severe_macro | 0.182 | XGBoost (node_neighbour_v2) | 0.3696 | 0.6784 |
| severe_macro | 0.182 | MLP | 0.2878 | 0.6540 |
| severe_macro | 0.182 | GCN (upstream, L=2) | 0.3446 | 0.6707 |
| severe_macro | 0.182 | native XGBoost (node_neighbour_v2) | 0.3584 | 0.6720 |
| node_only_shocks | 0.022 | XGBoost (node_only) | 0.1341 | 0.6354 |
| node_only_shocks | 0.022 | XGBoost (node_neighbour_v2) | 0.1459 | 0.6304 |
| node_only_shocks | 0.022 | MLP | 0.0884 | 0.6390 |
| node_only_shocks | 0.022 | GCN (upstream, L=2) | 0.0983 | 0.6424 |
| node_only_shocks | 0.022 | native XGBoost (node_neighbour_v2) | 0.1927 | 0.6402 |
