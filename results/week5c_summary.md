# Week 5 (corrected)

`data_large_v2`, 5 data seeds x 3 training seeds, target `y_onset_next_7d`. Replaces the conclusions in `week5_summary.md`; that file is kept for the record.

GATv2 config chosen on validation (seed 42): `{'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.1, 'lr': 0.001}`

## Models (test PR-AUC)

| Model | Mean | SD over data seeds |
|---|---:|---:|
| XGBoost (node_neighbour_v2) | 0.2147 | 0.0517 |
| GATv2 (L=2) | 0.1955 | 0.0673 |
| GCN (upstream, L=2) | 0.1864 | 0.0589 |
| TemporalGAT (K=7) | 0.1779 | 0.0591 |
| TemporalGAT (K=14) | 0.1773 | 0.0662 |
| XGBoost (node_only) | 0.1742 | 0.0658 |
| MLP | 0.1549 | 0.0686 |

## Paired comparisons

Difference and 95% CI are for the 3-run ensemble, averaged over data seeds (14-day blocks). With 5 seeds the smallest possible two-sided Wilcoxon p is 0.0625. CIs are not corrected for multiple comparisons.

| A | B | A - B | 95% CI | Seeds favouring A | Wilcoxon p |
|---|---|---:|---|---:|---:|
| GCN (upstream, L=2) | MLP | +0.0343 | [+0.0171, +0.0559] | 4/5 | 0.1250 |
| GATv2 (L=2) | MLP | +0.0453 | [+0.0261, +0.0674] | 5/5 | 0.0625 |
| GATv2 (L=2) | GCN (upstream, L=2) | +0.0111 | [-0.0008, +0.0203] | 4/5 | 0.1875 |
| TemporalGAT (K=7) | GCN (upstream, L=2) | -0.0114 | [-0.0233, +0.0022] | 0/5 | 0.0625 |
| TemporalGAT (K=14) | GCN (upstream, L=2) | -0.0110 | [-0.0252, +0.0026] | 1/5 | 0.1875 |
| GCN (upstream, L=2) | XGBoost (node_neighbour_v2) | -0.0227 | [-0.0454, +0.0004] | 0/5 | 0.0625 |
| GATv2 (L=2) | XGBoost (node_neighbour_v2) | -0.0116 | [-0.0324, +0.0093] | 1/5 | 0.1875 |
| TemporalGAT (K=7) | XGBoost (node_neighbour_v2) | -0.0341 | [-0.0567, -0.0084] | 0/5 | 0.0625 |
| XGBoost (node_neighbour_v2) | XGBoost (node_only) | +0.0405 | [+0.0208, +0.0612] | 5/5 | 0.0625 |
| GCN (upstream, L=2) | XGBoost (node_only) | +0.0178 | [-0.0099, +0.0504] | 3/5 | 1.0000 |

## Explainers

Node-days per explainer: 304. CIs resample whole nodes. 'Change' is the absolute change in predicted probability after deleting the top 3 edges; 'gain' is that minus deleting random edges.

| Explainer | AUROC vs true edges | 95% CI | vs dependency weight (95% CI) | Precision@1 | Change | Gain over random (95% CI) |
|---|---:|---|---|---:|---:|---|
| nearest_anomaly | 0.797 | [0.771, 0.822] | +0.054 [+0.012, +0.096] | 0.770 | 0.120 | +0.020 [+0.006, +0.033] |
| dep_weight | 0.743 | [0.709, 0.779] | +0.000 [+0.000, +0.000] | 0.628 | 0.113 | +0.013 [+0.001, +0.026] |
| occlusion | 0.656 | [0.614, 0.698] | -0.087 [-0.132, -0.042] | 0.711 | 0.150 | +0.050 [+0.032, +0.068] |
| attn_rollout | 0.616 | [0.573, 0.657] | -0.127 [-0.170, -0.087] | 0.569 | 0.120 | +0.020 [+0.007, +0.034] |
| gradient | 0.606 | [0.568, 0.644] | -0.137 [-0.187, -0.087] | 0.618 | 0.142 | +0.042 [+0.021, +0.065] |
| attn_last | 0.574 | [0.534, 0.616] | -0.169 [-0.213, -0.126] | 0.533 | 0.118 | +0.018 [+0.005, +0.031] |
| gnnexplainer | 0.558 | [0.526, 0.593] | -0.185 [-0.233, -0.137] | 0.447 | 0.119 | +0.019 [+0.006, +0.033] |
| random | 0.500 | [0.500, 0.500] | -0.243 [-0.279, -0.209] | 0.439 | 0.100 | +0.000 [+0.000, +0.000] |

Attention-rollout stability between independently initialised models (Spearman within node): 0.767 (range 0.562 to 0.861).
