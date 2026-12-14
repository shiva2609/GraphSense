# GraphSense: Non-GNN Baseline Performance (Test Set)

> **Evaluation Note**: Target `y_onset_next_7d` is evaluated **strictly on currently-not-disrupted node-days** (`disrupted_now == 0`), capturing operational shock emergence rather than persistent failure states.

| Target | Model | Feature Set | PR-AUC (Primary) | ROC-AUC | F1 Score | Precision | Recall | Recall @ P80 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `y_disrupt_next_7d` | Logistic Regression | `node_neighbour` | **0.8846 ± 0.0800** | 0.9276 ± 0.0374 | 0.8101 ± 0.0955 | 0.8236 ± 0.1083 | 0.8009 ± 0.1036 | 0.8011 ± 0.1292 |
| `y_disrupt_next_7d` | Prevalence | `node_neighbour` | **0.2235 ± 0.0785** | 0.5000 ± 0.0000 | 0.3607 ± 0.1092 | 0.2235 ± 0.0785 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| `y_disrupt_next_7d` | **XGBoost** | `node_neighbour` | **0.8972 ± 0.0721** | 0.9428 ± 0.0270 | 0.8326 ± 0.0861 | 0.8829 ± 0.0451 | 0.7913 ± 0.1236 | 0.8194 ± 0.1261 |
| `y_disrupt_next_7d` | Logistic Regression | `node_only` | **0.8850 ± 0.0772** | 0.9275 ± 0.0363 | 0.8141 ± 0.0963 | 0.8432 ± 0.0878 | 0.7874 ± 0.1044 | 0.7943 ± 0.1342 |
| `y_disrupt_next_7d` | Prevalence | `node_only` | **0.2235 ± 0.0785** | 0.5000 ± 0.0000 | 0.3607 ± 0.1092 | 0.2235 ± 0.0785 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| `y_disrupt_next_7d` | **XGBoost** | `node_only` | **0.9012 ± 0.0656** | 0.9439 ± 0.0258 | 0.8319 ± 0.0843 | 0.8876 ± 0.0580 | 0.7865 ± 0.1169 | 0.8241 ± 0.1142 |
| `y_disrupt_next_7d` | *Oracle Persistence (Reference Only) (Ref)* | `reference` | **0.8282 ± 0.0823** | 0.9028 ± 0.0477 | 0.8823 ± 0.0577 | 0.9699 ± 0.0093 | 0.8124 ± 0.0967 | 0.8124 ± 0.0967 |
| `y_onset_next_7d` | Logistic Regression | `node_neighbour` | **0.1076 ± 0.0803** | 0.6435 ± 0.0739 | 0.1134 ± 0.1129 | 0.1146 ± 0.1234 | 0.2345 ± 0.2438 | 0.0023 ± 0.0027 |
| `y_onset_next_7d` | Prevalence | `node_neighbour` | **0.0494 ± 0.0321** | 0.5000 ± 0.0000 | 0.0930 ± 0.0574 | 0.0494 ± 0.0321 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| `y_onset_next_7d` | **XGBoost** | `node_neighbour` | **0.2157 ± 0.0545** | 0.7111 ± 0.0596 | 0.1555 ± 0.0931 | 0.1415 ± 0.0791 | 0.4055 ± 0.2919 | 0.0560 ± 0.0769 |
| `y_onset_next_7d` | Logistic Regression | `node_only` | **0.0995 ± 0.0825** | 0.6408 ± 0.0575 | 0.1330 ± 0.1133 | 0.1175 ± 0.1096 | 0.2095 ± 0.1601 | 0.0017 ± 0.0017 |
| `y_onset_next_7d` | Prevalence | `node_only` | **0.0494 ± 0.0321** | 0.5000 ± 0.0000 | 0.0930 ± 0.0574 | 0.0494 ± 0.0321 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| `y_onset_next_7d` | **XGBoost** | `node_only` | **0.1932 ± 0.0764** | 0.6887 ± 0.0457 | 0.2176 ± 0.1396 | 0.1955 ± 0.1654 | 0.3400 ± 0.1732 | 0.0388 ± 0.0454 |
| `y_onset_next_7d` | *Oracle Persistence (Reference Only) (Ref)* | `reference` | **0.0494 ± 0.0321** | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

### Per-Tier PR-AUC Breakdown (Mean ± Std across Seeds 42, 43, 44)

| Target | Model | Feature Set | Raw Material (RM) | Component Supplier (CS) | Manufacturer (MF) | Distribution Center (DC) | Retailer (RT) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `y_disrupt_next_7d` | Logistic Regression | `node_neighbour` | 0.8864 ± 0.0855 | 0.8983 ± 0.0741 | 0.8975 ± 0.0747 | 0.9007 ± 0.0055 | 0.7178 ± 0.2892 |
| `y_disrupt_next_7d` | Prevalence | `node_neighbour` | 0.1923 ± 0.0935 | 0.2507 ± 0.1170 | 0.2689 ± 0.1261 | 0.2152 ± 0.0485 | 0.1752 ± 0.1108 |
| `y_disrupt_next_7d` | XGBoost | `node_neighbour` | 0.8803 ± 0.0840 | 0.9166 ± 0.0628 | 0.9197 ± 0.0506 | 0.9227 ± 0.0057 | 0.7189 ± 0.3000 |
| `y_disrupt_next_7d` | Logistic Regression | `node_only` | 0.8892 ± 0.0833 | 0.8965 ± 0.0762 | 0.9003 ± 0.0659 | 0.8995 ± 0.0062 | 0.7190 ± 0.2870 |
| `y_disrupt_next_7d` | Prevalence | `node_only` | 0.1923 ± 0.0935 | 0.2507 ± 0.1170 | 0.2689 ± 0.1261 | 0.2152 ± 0.0485 | 0.1752 ± 0.1108 |
| `y_disrupt_next_7d` | XGBoost | `node_only` | 0.8874 ± 0.0771 | 0.9180 ± 0.0631 | 0.9255 ± 0.0449 | 0.9187 ± 0.0032 | 0.7574 ± 0.2466 |
| `y_disrupt_next_7d` | Oracle Persistence (Reference Only) | `reference` | 0.8406 ± 0.0572 | 0.8321 ± 0.1120 | 0.8253 ± 0.0700 | 0.8392 ± 0.0351 | 0.7661 ± 0.0891 |
| `y_onset_next_7d` | Logistic Regression | `node_neighbour` | 0.0642 ± 0.0572 | 0.0823 ± 0.0878 | 0.1651 ± 0.1080 | 0.1206 ± 0.0927 | 0.1535 ± 0.2041 |
| `y_onset_next_7d` | Prevalence | `node_neighbour` | 0.0403 ± 0.0305 | 0.0461 ± 0.0328 | 0.0669 ± 0.0267 | 0.0486 ± 0.0225 | 0.0558 ± 0.0516 |
| `y_onset_next_7d` | XGBoost | `node_neighbour` | 0.1167 ± 0.1168 | 0.2304 ± 0.0523 | 0.2907 ± 0.1184 | 0.3553 ± 0.1653 | 0.1773 ± 0.0800 |
| `y_onset_next_7d` | Logistic Regression | `node_only` | 0.0989 ± 0.1066 | 0.0852 ± 0.0770 | 0.1489 ± 0.0995 | 0.1304 ± 0.1076 | 0.1195 ± 0.1477 |
| `y_onset_next_7d` | Prevalence | `node_only` | 0.0403 ± 0.0305 | 0.0461 ± 0.0328 | 0.0669 ± 0.0267 | 0.0486 ± 0.0225 | 0.0558 ± 0.0516 |
| `y_onset_next_7d` | XGBoost | `node_only` | 0.1184 ± 0.1204 | 0.2175 ± 0.0920 | 0.2819 ± 0.1279 | 0.2534 ± 0.1052 | 0.1378 ± 0.0849 |
| `y_onset_next_7d` | Oracle Persistence (Reference Only) | `reference` | 0.0403 ± 0.0305 | 0.0461 ± 0.0328 | 0.0669 ± 0.0267 | 0.0486 ± 0.0225 | 0.0558 ± 0.0516 |
