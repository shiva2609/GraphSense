# GraphSense Week 3 — Evidence Gathering Summary (5 Seeds, 1095 Days)

> **Note:** All results below are computed on 5 seeds (42–46) with `n_days=1095`, `n_events=150`, strictly causal 7-day boundary embargo, and `disrupted_now == 0` masking for `y_onset_next_7d`. The degenerate Oracle Persistence row is excluded from onset tables.

## 1. Dataset Statistics & 7-Day Embargo
| Version | Split | Kept Days | Embargoed Days | Events | Healthy Node-Days | Onset Positives | Prevalence | Exog | Prop | Both | Unexpl |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` | `train` | 650.0 | 7.0 | 89.4 | 62161 | 5090 | 0.0825 | 1532 | 1430 | 1927 | 200 |
| `v1` | `val` | 212.0 | 7.0 | 30.2 | 19474 | 1639 | 0.0867 | 428 | 527 | 632 | 53 |
| `v1` | `test` | 212.0 | 0.0 | 30.0 | 18067 | 1551 | 0.0886 | 362 | 488 | 643 | 57 |
| `v2` | `train` | 650.0 | 7.0 | 89.4 | 62161 | 5090 | 0.0825 | 1532 | 1430 | 1927 | 200 |
| `v2` | `val` | 212.0 | 7.0 | 30.2 | 19474 | 1639 | 0.0867 | 428 | 527 | 632 | 53 |
| `v2` | `test` | 212.0 | 0.0 | 30.0 | 18067 | 1551 | 0.0886 | 362 | 488 | 643 | 57 |

## 2. Onset Prediction Results (`y_onset_next_7d`, Mean ± Std over 5 Seeds)
| Version | Model | Feature Set | Ablation | PR-AUC | ROC-AUC | F1 | Recall@P80 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v1` | Prevalence | `node_only` | `none` | **0.0886 ± 0.0287** | 0.5000 ± 0.0000 | 0.1618 | 0.0000 |
| `v1` | Logistic Regression | `node_only` | `none` | **0.1476 ± 0.0577** | 0.6241 ± 0.0411 | 0.2052 | 0.0009 |
| `v1` | XGBoost | `node_only` | `none` | **0.1894 ± 0.0784** | 0.6514 ± 0.0438 | 0.1999 | 0.0217 |
| `v1` | XGBoost | `node_only` | `drop_leaky` | **0.1869 ± 0.0797** | 0.6599 ± 0.0507 | 0.2111 | 0.0212 |
| `v1` | XGBoost | `node_only` | `drop_static_params` | **0.1859 ± 0.0764** | 0.6584 ± 0.0485 | 0.1987 | 0.0118 |
| `v1` | XGBoost | `node_only` | `drop_news` | **0.1740 ± 0.0797** | 0.6135 ± 0.0549 | 0.2058 | 0.0218 |
| `v1` | Prevalence | `node_neighbour` | `none` | **0.0886 ± 0.0287** | 0.5000 ± 0.0000 | 0.1618 | 0.0000 |
| `v1` | Logistic Regression | `node_neighbour` | `none` | **0.1820 ± 0.0563** | 0.6384 ± 0.0572 | 0.2492 | 0.0018 |
| `v1` | XGBoost | `node_neighbour` | `none` | **0.2691 ± 0.0826** | 0.6918 ± 0.0453 | 0.3047 | 0.0259 |
| `v1` | XGBoost | `node_neighbour` | `drop_leaky` | **0.2146 ± 0.0671** | 0.6739 ± 0.0440 | 0.2448 | 0.0092 |
| `v1` | XGBoost | `node_neighbour` | `drop_static_params` | **0.2680 ± 0.0848** | 0.6929 ± 0.0452 | 0.3087 | 0.0254 |
| `v1` | XGBoost | `node_neighbour` | `drop_news` | **0.2552 ± 0.0789** | 0.6461 ± 0.0616 | 0.3094 | 0.0285 |
| `v1` | Prevalence | `node_neighbour_v2` | `none` | **0.0886 ± 0.0287** | 0.5000 ± 0.0000 | 0.1618 | 0.0000 |
| `v1` | Logistic Regression | `node_neighbour_v2` | `none` | **0.1856 ± 0.0573** | 0.6391 ± 0.0547 | 0.2492 | 0.0016 |
| `v1` | XGBoost | `node_neighbour_v2` | `none` | **0.2636 ± 0.0804** | 0.6915 ± 0.0503 | 0.3040 | 0.0244 |
| `v1` | XGBoost | `node_neighbour_v2` | `drop_leaky` | **0.2139 ± 0.0628** | 0.6691 ± 0.0429 | 0.2580 | 0.0125 |
| `v1` | XGBoost | `node_neighbour_v2` | `drop_static_params` | **0.2655 ± 0.0787** | 0.6862 ± 0.0466 | 0.3065 | 0.0224 |
| `v1` | XGBoost | `node_neighbour_v2` | `drop_news` | **0.2583 ± 0.0794** | 0.6461 ± 0.0684 | 0.3037 | 0.0303 |
| `v2` | Prevalence | `node_only` | `none` | **0.0886 ± 0.0287** | 0.5000 ± 0.0000 | 0.1618 | 0.0000 |
| `v2` | Logistic Regression | `node_only` | `none` | **0.1365 ± 0.0553** | 0.6152 ± 0.0448 | 0.1937 | 0.0001 |
| `v2` | XGBoost | `node_only` | `none` | **0.1764 ± 0.0569** | 0.6493 ± 0.0290 | 0.2263 | 0.0110 |
| `v2` | XGBoost | `node_only` | `drop_leaky` | **0.1657 ± 0.0660** | 0.6466 ± 0.0361 | 0.2040 | 0.0103 |
| `v2` | XGBoost | `node_only` | `drop_static_params` | **0.1778 ± 0.0691** | 0.6463 ± 0.0358 | 0.2220 | 0.0133 |
| `v2` | XGBoost | `node_only` | `drop_news` | **0.1529 ± 0.0724** | 0.5965 ± 0.0533 | 0.1808 | 0.0174 |
| `v2` | Prevalence | `node_neighbour` | `none` | **0.0886 ± 0.0287** | 0.5000 ± 0.0000 | 0.1618 | 0.0000 |
| `v2` | Logistic Regression | `node_neighbour` | `none` | **0.1563 ± 0.0517** | 0.6239 ± 0.0551 | 0.2187 | 0.0004 |
| `v2` | XGBoost | `node_neighbour` | `none` | **0.2156 ± 0.0648** | 0.6640 ± 0.0344 | 0.2643 | 0.0104 |
| `v2` | XGBoost | `node_neighbour` | `drop_leaky` | **0.1772 ± 0.0437** | 0.6456 ± 0.0360 | 0.2303 | 0.0076 |
| `v2` | XGBoost | `node_neighbour` | `drop_static_params` | **0.2104 ± 0.0491** | 0.6713 ± 0.0377 | 0.2718 | 0.0031 |
| `v2` | XGBoost | `node_neighbour` | `drop_news` | **0.1990 ± 0.0575** | 0.6249 ± 0.0458 | 0.2331 | 0.0099 |
| `v2` | Prevalence | `node_neighbour_v2` | `none` | **0.0886 ± 0.0287** | 0.5000 ± 0.0000 | 0.1618 | 0.0000 |
| `v2` | Logistic Regression | `node_neighbour_v2` | `none` | **0.1571 ± 0.0516** | 0.6233 ± 0.0570 | 0.2183 | 0.0003 |
| `v2` | XGBoost | `node_neighbour_v2` | `none` | **0.2198 ± 0.0667** | 0.6646 ± 0.0349 | 0.2622 | 0.0130 |
| `v2` | XGBoost | `node_neighbour_v2` | `drop_leaky` | **0.1904 ± 0.0696** | 0.6579 ± 0.0417 | 0.2332 | 0.0068 |
| `v2` | XGBoost | `node_neighbour_v2` | `drop_static_params` | **0.2121 ± 0.0500** | 0.6645 ± 0.0350 | 0.2547 | 0.0032 |
| `v2` | XGBoost | `node_neighbour_v2` | `drop_news` | **0.2048 ± 0.0654** | 0.6234 ± 0.0534 | 0.2430 | 0.0153 |

## 3. Onset Decomposition (XGBoost PR-AUC by Cause)
| Version | Feature Set | Ablation | Overall | Exogenous | Propagated | Both | Unexplained |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1` | `node_only` | `none` | 0.1894 | 0.0252 ± 0.0158 | 0.1369 ± 0.0721 | 0.1132 | 0.0023 |
| `v1` | `node_only` | `drop_leaky` | 0.1869 | 0.0237 ± 0.0133 | 0.1459 ± 0.0841 | 0.1038 | 0.0029 |
| `v1` | `node_only` | `drop_static_params` | 0.1859 | 0.0242 ± 0.0144 | 0.1369 ± 0.0639 | 0.1064 | 0.0024 |
| `v1` | `node_only` | `drop_news` | 0.1740 | 0.0211 ± 0.0114 | 0.1474 ± 0.0745 | 0.0891 | 0.0029 |
| `v1` | `node_neighbour` | `none` | 0.2691 | 0.0224 ± 0.0084 | 0.3217 ± 0.0908 | 0.1199 | 0.0025 |
| `v1` | `node_neighbour` | `drop_leaky` | 0.2146 | 0.0238 ± 0.0132 | 0.1965 ± 0.0711 | 0.1089 | 0.0026 |
| `v1` | `node_neighbour` | `drop_static_params` | 0.2680 | 0.0231 ± 0.0090 | 0.3142 ± 0.0927 | 0.1217 | 0.0024 |
| `v1` | `node_neighbour` | `drop_news` | 0.2552 | 0.0191 ± 0.0061 | 0.3287 ± 0.0844 | 0.1065 | 0.0026 |
| `v1` | `node_neighbour_v2` | `none` | 0.2636 | 0.0220 ± 0.0073 | 0.3086 ± 0.0888 | 0.1199 | 0.0024 |
| `v1` | `node_neighbour_v2` | `drop_leaky` | 0.2139 | 0.0213 ± 0.0076 | 0.2074 ± 0.0763 | 0.1037 | 0.0026 |
| `v1` | `node_neighbour_v2` | `drop_static_params` | 0.2655 | 0.0217 ± 0.0078 | 0.3155 ± 0.0909 | 0.1172 | 0.0024 |
| `v1` | `node_neighbour_v2` | `drop_news` | 0.2583 | 0.0194 ± 0.0066 | 0.3305 ± 0.0688 | 0.1087 | 0.0026 |
| `v2` | `node_only` | `none` | 0.1764 | 0.0249 ± 0.0183 | 0.1255 ± 0.0415 | 0.0974 | 0.0026 |
| `v2` | `node_only` | `drop_leaky` | 0.1657 | 0.0208 ± 0.0082 | 0.1151 ± 0.0527 | 0.0943 | 0.0025 |
| `v2` | `node_only` | `drop_static_params` | 0.1778 | 0.0245 ± 0.0181 | 0.1236 ± 0.0565 | 0.1025 | 0.0027 |
| `v2` | `node_only` | `drop_news` | 0.1529 | 0.0167 ± 0.0050 | 0.1298 ± 0.0603 | 0.0791 | 0.0036 |
| `v2` | `node_neighbour` | `none` | 0.2156 | 0.0205 ± 0.0082 | 0.2139 ± 0.0762 | 0.1001 | 0.0025 |
| `v2` | `node_neighbour` | `drop_leaky` | 0.1772 | 0.0227 ± 0.0102 | 0.1417 ± 0.0380 | 0.0890 | 0.0027 |
| `v2` | `node_neighbour` | `drop_static_params` | 0.2104 | 0.0210 ± 0.0084 | 0.2017 ± 0.0677 | 0.0982 | 0.0027 |
| `v2` | `node_neighbour` | `drop_news` | 0.1990 | 0.0169 ± 0.0045 | 0.2268 ± 0.0607 | 0.0831 | 0.0029 |
| `v2` | `node_neighbour_v2` | `none` | 0.2198 | 0.0203 ± 0.0074 | 0.2231 ± 0.0676 | 0.1037 | 0.0025 |
| `v2` | `node_neighbour_v2` | `drop_leaky` | 0.1904 | 0.0213 ± 0.0090 | 0.1628 ± 0.0729 | 0.0930 | 0.0024 |
| `v2` | `node_neighbour_v2` | `drop_static_params` | 0.2121 | 0.0218 ± 0.0101 | 0.2068 ± 0.0706 | 0.0964 | 0.0027 |
| `v2` | `node_neighbour_v2` | `drop_news` | 0.2048 | 0.0168 ± 0.0046 | 0.2365 ± 0.0686 | 0.0852 | 0.0029 |

## 4. Paired Differences, Wilcoxon Signed-Rank & 14-Day Block Bootstrap 95% CIs
| Comparison | Subset | Mean A | Mean B | Paired Diff (Mean ± Std) | Wilcoxon p | 14d Block Boot 95% CI | Sig? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 | none: node_neighbour vs node_only | `overall` | 0.2691 | 0.1894 | +0.0797 ± 0.0386 | 0.0625 | [+0.0555, +0.1037] | YES |
| v1 | none: node_neighbour_v2 vs node_only | `overall` | 0.2636 | 0.1894 | +0.0742 ± 0.0418 | 0.0625 | [+0.0388, +0.0828] | YES |
| v1 | none: node_neighbour_v2 vs node_neighbour | `overall` | 0.2636 | 0.2691 | -0.0055 ± 0.0095 | 0.3125 | [-0.0349, -0.0056] | YES |
| v1 | none (propagated): node_neighbour vs node_only | `propagated` | 0.3217 | 0.1369 | +0.1848 ± 0.0980 | 0.0625 | [+0.1065, +0.2013] | YES |
| v1 | none (propagated): node_neighbour_v2 vs node_only | `propagated` | 0.3086 | 0.1369 | +0.1717 ± 0.1085 | 0.0625 | [+0.0800, +0.1687] | YES |
| v1 | drop_leaky: node_neighbour vs node_only | `overall` | 0.2146 | 0.1869 | +0.0277 ± 0.0286 | 0.0625 | [+0.0264, +0.0794] | YES |
| v1 | drop_leaky: node_neighbour_v2 vs node_only | `overall` | 0.2139 | 0.1869 | +0.0270 ± 0.0393 | 0.0625 | [+0.0049, +0.0715] | YES |
| v1 | drop_leaky: node_neighbour_v2 vs node_neighbour | `overall` | 0.2139 | 0.2146 | -0.0007 ± 0.0158 | 1.0000 | [-0.0363, +0.0021] | no |
| v1 | drop_leaky (propagated): node_neighbour vs node_only | `propagated` | 0.1965 | 0.1459 | +0.0506 ± 0.0620 | 0.0625 | [+0.0277, +0.0963] | YES |
| v1 | drop_leaky (propagated): node_neighbour_v2 vs node_only | `propagated` | 0.2074 | 0.1459 | +0.0615 ± 0.0805 | 0.0625 | [-0.0103, +0.0715] | no |
| v1 | node_only: drop_leaky vs none | `overall` | 0.1869 | 0.1894 | -0.0025 ± 0.0115 | 0.8125 | [-0.0389, -0.0090] | YES |
| v1 | node_only: drop_static_params vs none | `overall` | 0.1859 | 0.1894 | -0.0034 ± 0.0066 | 0.3125 | [-0.0241, +0.0146] | no |
| v1 | node_only: drop_news vs none | `overall` | 0.1740 | 0.1894 | -0.0154 ± 0.0100 | 0.0625 | [-0.0139, +0.0163] | no |
| v1 | node_only (exogenous): drop_news vs none | `exogenous` | 0.0211 | 0.0252 | -0.0041 ± 0.0053 | 0.1250 | [-0.0038, +0.0007] | no |
| v1 | node_neighbour: drop_leaky vs none | `overall` | 0.2146 | 0.2691 | -0.0545 ± 0.0290 | 0.0625 | [-0.0828, -0.0166] | YES |
| v1 | node_neighbour: drop_static_params vs none | `overall` | 0.2680 | 0.2691 | -0.0011 ± 0.0053 | 0.6250 | [-0.0054, +0.0053] | no |
| v1 | node_neighbour: drop_news vs none | `overall` | 0.2552 | 0.2691 | -0.0138 ± 0.0170 | 0.1250 | [-0.0289, -0.0024] | YES |
| v1 | node_neighbour (exogenous): drop_news vs none | `exogenous` | 0.0191 | 0.0224 | -0.0034 ± 0.0039 | 0.1250 | [-0.0050, -0.0003] | YES |
| v1 | node_neighbour_v2: drop_leaky vs none | `overall` | 0.2139 | 0.2636 | -0.0497 ± 0.0315 | 0.0625 | [-0.0838, -0.0080] | YES |
| v1 | node_neighbour_v2: drop_static_params vs none | `overall` | 0.2655 | 0.2636 | +0.0019 ± 0.0111 | 0.6250 | [+0.0017, +0.0270] | YES |
| v1 | node_neighbour_v2: drop_news vs none | `overall` | 0.2583 | 0.2636 | -0.0053 ± 0.0164 | 0.6250 | [+0.0115, +0.0546] | YES |
| v1 | node_neighbour_v2 (exogenous): drop_news vs none | `exogenous` | 0.0194 | 0.0220 | -0.0026 ± 0.0023 | 0.1250 | [-0.0043, -0.0007] | YES |
| v2 | none: node_neighbour vs node_only | `overall` | 0.2156 | 0.1764 | +0.0391 ± 0.0256 | 0.0625 | [+0.0278, +0.0776] | YES |
| v2 | none: node_neighbour_v2 vs node_only | `overall` | 0.2198 | 0.1764 | +0.0434 ± 0.0259 | 0.0625 | [+0.0269, +0.0863] | YES |
| v2 | none: node_neighbour_v2 vs node_neighbour | `overall` | 0.2198 | 0.2156 | +0.0043 ± 0.0071 | 0.3125 | [-0.0055, +0.0125] | no |
| v2 | none (propagated): node_neighbour vs node_only | `propagated` | 0.2139 | 0.1255 | +0.0884 ± 0.0680 | 0.0625 | [+0.0475, +0.1262] | YES |
| v2 | none (propagated): node_neighbour_v2 vs node_only | `propagated` | 0.2231 | 0.1255 | +0.0976 ± 0.0599 | 0.0625 | [+0.0449, +0.1380] | YES |
| v2 | drop_leaky: node_neighbour vs node_only | `overall` | 0.1772 | 0.1657 | +0.0115 ± 0.0315 | 0.4375 | [-0.0165, +0.0522] | no |
| v2 | drop_leaky: node_neighbour_v2 vs node_only | `overall` | 0.1904 | 0.1657 | +0.0247 ± 0.0234 | 0.1250 | [+0.0078, +0.0897] | YES |
| v2 | drop_leaky: node_neighbour_v2 vs node_neighbour | `overall` | 0.1904 | 0.1772 | +0.0132 ± 0.0287 | 0.4375 | [+0.0096, +0.0580] | YES |
| v2 | drop_leaky (propagated): node_neighbour vs node_only | `propagated` | 0.1417 | 0.1151 | +0.0266 ± 0.0430 | 0.1875 | [-0.0311, +0.0417] | no |
| v2 | drop_leaky (propagated): node_neighbour_v2 vs node_only | `propagated` | 0.1628 | 0.1151 | +0.0477 ± 0.0555 | 0.1250 | [-0.0018, +0.0986] | no |
| v2 | node_only: drop_leaky vs none | `overall` | 0.1657 | 0.1764 | -0.0107 ± 0.0130 | 0.1875 | [-0.0387, -0.0095] | YES |
| v2 | node_only: drop_static_params vs none | `overall` | 0.1778 | 0.1764 | +0.0014 ± 0.0148 | 0.8125 | [-0.0061, +0.0288] | no |
| v2 | node_only: drop_news vs none | `overall` | 0.1529 | 0.1764 | -0.0235 ± 0.0207 | 0.1250 | [-0.0293, +0.0051] | no |
| v2 | node_only (exogenous): drop_news vs none | `exogenous` | 0.0167 | 0.0249 | -0.0082 ± 0.0151 | 0.1250 | [-0.0043, -0.0006] | YES |
| v2 | node_neighbour: drop_leaky vs none | `overall` | 0.1772 | 0.2156 | -0.0384 ± 0.0240 | 0.0625 | [-0.0926, -0.0305] | YES |
| v2 | node_neighbour: drop_static_params vs none | `overall` | 0.2104 | 0.2156 | -0.0052 ± 0.0193 | 0.6250 | [-0.0651, -0.0058] | YES |
| v2 | node_neighbour: drop_news vs none | `overall` | 0.1990 | 0.2156 | -0.0166 ± 0.0107 | 0.0625 | [-0.0746, -0.0165] | YES |
| v2 | node_neighbour (exogenous): drop_news vs none | `exogenous` | 0.0169 | 0.0205 | -0.0036 ± 0.0049 | 0.1250 | [-0.0069, -0.0001] | YES |
| v2 | node_neighbour_v2: drop_leaky vs none | `overall` | 0.1904 | 0.2198 | -0.0295 ± 0.0156 | 0.0625 | [-0.0541, -0.0147] | YES |
| v2 | node_neighbour_v2: drop_static_params vs none | `overall` | 0.2121 | 0.2198 | -0.0077 ± 0.0200 | 0.6250 | [-0.0598, -0.0098] | YES |
| v2 | node_neighbour_v2: drop_news vs none | `overall` | 0.2048 | 0.2198 | -0.0150 ± 0.0123 | 0.0625 | [-0.0488, +0.0047] | no |
| v2 | node_neighbour_v2 (exogenous): drop_news vs none | `exogenous` | 0.0168 | 0.0203 | -0.0035 ± 0.0045 | 0.1250 | [-0.0091, -0.0005] | YES |
| v2 vs v1 | node_only (none) | `overall` | 0.1764 | 0.1894 | -0.0130 ± 0.0230 | 0.3125 | [-0.0161, +0.0131] | no |
| v2 vs v1 | node_neighbour (none) | `overall` | 0.2156 | 0.2691 | -0.0535 ± 0.0236 | 0.0625 | [-0.0488, -0.0056] | YES |
| v2 vs v1 | node_neighbour_v2 (none) | `overall` | 0.2198 | 0.2636 | -0.0438 ± 0.0191 | 0.0625 | [-0.0323, +0.0238] | no |

_Note: With n=5 seeds, the minimum possible two-sided Wilcoxon p-value is 0.0625._

## 5. Key Conclusions (Questions a–e)
- **(a) v1 vs v2 & `drop_leaky`:** On `node_neighbour_v2`, v1 achieves PR-AUC 0.2636 (`drop_leaky`: 0.2139), while v2 achieves 0.2198 (`drop_leaky`: 0.1904).
- **(b) Neighbour features on propagated onsets (v2):** `node_neighbour_v2` vs `node_only` gives paired diff +0.0976 (95% CI [+0.0449, +0.1380], Wilcoxon p=0.0625).
- **(c) News contribution on exogenous onsets (v2):** `drop_news` vs `none` gives paired diff -0.0035 (95% CI [-0.0091, -0.0005]).
- **(d) Event counts & statistical power:** Test splits average 30.0 events and 1551 onset positives over 212 kept days (after 7-day embargo), providing substantially more power than the 365-day / ~5-event Week 2 test sets.
- **(e) Recommended primary benchmark for GNN weeks:** `data_large_v2` (5 seeds, 1095 days) with `y_onset_next_7d` on healthy node-days, evaluated against `node_neighbour_v2` (and `drop_leaky` ablation for leakage-free realism).