# GraphSense Week 5 Summary

**Target:** `y_onset_next_7d`, `data_large_v2`, 5 seeds × 3 train seeds

## 1. Main Test PR-AUC Results

| Model | PR-AUC (mean ± std) | Exog PR-AUC | Prop PR-AUC |
| :--- | :---: | :---: | :---: |
| MLP | **0.1549 ± 0.0636** | 0.0181 | 0.1570 |
| GCN (upstream, L=2) | **0.1864 ± 0.0557** | 0.0176 | 0.2039 |
| GATv2 (L=2) | **0.1857 ± 0.0518** | 0.0182 | 0.2007 |
| TemporalGAT (K=7) | **0.1802 ± 0.0617** | 0.0174 | 0.1956 |
| TemporalGAT (K=14) | **0.1765 ± 0.0583** | 0.0178 | 0.1905 |
| XGBoost (node_only) | **0.1742 ± 0.0658** | 0.0241 | 0.1760 |
| XGBoost (node_neighbour_v2) | **0.2147 ± 0.0517** | 0.0233 | 0.2346 |

## 2b. Single-Source vs Multi-Source GT Faithfulness (AUROC)

| Explainer | Single-Source AUROC | Multi-Source AUROC |
| :--- | :---: | :---: |
| attn_last | 0.644 | 0.530 |
| attn_mean | 0.823 | 0.591 |
| attn_rollout | 0.822 | 0.598 |
| gnnexplainer | 0.576 | 0.539 |
| gradient | 0.491 | 0.755 |
| dep_weight | 0.817 | 0.657 |
| random | 0.752 | 0.421 |
| nearest_anomaly | 0.696 | 0.695 |

### Why an explainer can be faithful to the model while unfaithful to the simulator (and vice versa)
- **Faithful to model, unfaithful to simulator:** The GNN may rely on spurious correlations or node-local features/shortcuts (e.g., an edge with high static `dependency_weight` or a correlated neighbour) rather than the true causal edge; removing that edge drops the model's probability (high comprehensiveness), yet it is not the simulator's true propagation edge (low GT AUROC).
- **Unfaithful to model, faithful to simulator:** A heuristic like `nearest_anomaly` or `dep_weight` may align well with the simulator's ground truth even if the trained GNN did not actually use that edge in its internal computation.


## 2. Faithfulness vs Ground Truth (Test Split)

| Explainer | AUROC | Prec@1 | Prec@3 | Prec@5 | Rank Corr |
| :--- | :---: | :---: | :---: | :---: | :---: |
| attn_last | 0.553 | 0.210 | 0.257 | 0.238 | 0.049 |
| attn_mean | 0.638 | 0.350 | 0.290 | 0.232 | 0.091 |
| attn_rollout | 0.643 | 0.350 | 0.297 | 0.236 | 0.109 |
| gnnexplainer | 0.546 | 0.220 | 0.257 | 0.222 | -0.030 |
| gradient | 0.702 | 0.470 | 0.373 | 0.250 | -0.049 |
| dep_weight | 0.689 | 0.460 | 0.333 | 0.242 | 0.244 |
| random | 0.487 | 0.280 | 0.243 | 0.184 | 0.053 |
| nearest_anomaly | 0.695 | 0.410 | 0.330 | 0.250 | 0.149 |

## 3. Comprehensiveness@3 vs Model

| Explainer | Comp@3 | Comp@3 (random) | Suff@3 |
| :--- | :---: | :---: | :---: |
| attn_last | -0.006 | 0.001 | 0.584 |
| attn_rollout | -0.005 | 0.001 | 0.585 |
| gnnexplainer | 0.003 | -0.003 | 0.593 |
| gradient | 0.001 | -0.003 | 0.591 |
| dep_weight | 0.004 | -0.003 | 0.594 |
| random | -0.004 | -0.003 | 0.586 |

## 4. Sanity Checks

- **model_randomisation_seed_a**: {'check': 'model_randomisation_seed_a', 'rank_corr_vs_random_model': 0.37628458498023715, 'n_edges': 45, 'rank_corr_across_seeds': nan}
- **model_randomisation_seed_b**: {'check': 'model_randomisation_seed_b', 'rank_corr_vs_random_model': 0.6415019762845848, 'n_edges': 45, 'rank_corr_across_seeds': nan}
- **cross_seed_stability**: {'check': 'cross_seed_stability', 'rank_corr_vs_random_model': nan, 'n_edges': 45, 'rank_corr_across_seeds': 0.9727272727272728}
- **edge_shuffle_control_vs_normal**: {'check': 'edge_shuffle_control_vs_normal', 'rank_corr_vs_random_model': nan, 'n_edges': 113, 'rank_corr_across_seeds': 0.04212474085749919}

## 5. Key Questions

**(a) Does GATv2/TemporalGAT improve on GCN and tabular?**
GATv2 PR-AUC=0.1857 ± 0.0518 vs GCN=0.1864 vs MLP=0.1549. TemporalGAT(K=7)=0.1802 ± 0.0617.

**(b) Which explainer best recovers true propagation edges?**
Best: **gradient** (see faithfulness table). Non-model baselines: dep_weight, random.

**(c) Is attention a faithful explanation?**
Attention AUROC vs GT: 0.611 (>0.5 = better than random). See comprehensiveness table for faithfulness to model. **Honest note:** if AUROC ≈ 0.5, attention is NOT a faithful explanation here — a legitimate Responsible-AI finding.

**(d) How stable are explanations across seeds?**
Cross-seed rank correlation: 0.973 (1=perfectly stable, 0=random).

**(e) Which model + explainer for Week 6 LLM?**
Recommended: **GATv2 (L=2)** + **gradient** — highest GT AUROC, attention natively available. Payload schema: `results/payloads/payload_schema.json`. Examples: `payload_examples.jsonl`.
