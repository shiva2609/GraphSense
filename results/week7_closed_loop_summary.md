# Week 7b: minimal closed loop

## 1. Outcomes retrain the model

XGBoost `node_neighbour_v2`, retrained every 30 days. Scored from the first retraining onward. Differences are against `refit`, which has the same starting data but no feedback. The last two columns average PR-AUC within each 30-day window. They were added after seeing the first results, to check that mixing scores from different refits was not hiding a gain.

| World | Policy | PR-AUC | Difference vs refit | 95% CI | Seeds better | Within-window PR-AUC | Seeds better |
|---|---|---:|---:|---|---:|---:|---:|
| unchanged | static | 0.2067 | -0.0197 | [-0.0350, -0.0067] | 2/5 | 0.2605 | 3/5 |
| unchanged | refit | 0.2264 | | | | 0.2782 | |
| unchanged | feedback | 0.2275 | +0.0011 | [-0.0020, +0.0055] | 2/5 | 0.2787 | 3/5 |
| unchanged | full | 0.2255 | -0.0010 | [-0.0072, +0.0051] | 4/5 | 0.2821 | 4/5 |
| severe_macro | static | 0.3574 | -0.0120 | [-0.0366, +0.0063] | 2/5 | 0.4426 | 2/5 |
| severe_macro | refit | 0.3694 | | | | 0.4584 | |
| severe_macro | feedback | 0.3605 | -0.0088 | [-0.0173, -0.0020] | 2/5 | 0.4460 | 2/5 |
| severe_macro | full | 0.3495 | -0.0198 | [-0.0352, -0.0081] | 0/5 | 0.4257 | 1/5 |

## 2. Model risk decides what the LLM reads

Reading 20% of articles, highest-risk first. Useful means a warning or onset article about a real event. Averages over 5 seeds (about 297 articles each).

| | Share useful |
|---|---:|
| Random order | 27.3% |
| Highest risk first | 33.7% (better in 5/5 seeds) |

Reading 20% this way finds 24.7% of the useful articles.

## 3. Analyst corrections improve the prompt

| Model | Headlines | Before | After | Fixed | Broken |
|---|---:|---:|---:|---:|---:|
| `qwen2.5:3b` | 58 | 74.1% | 84.5% | 12 | 6 |
| `llama3.2:3b` | 58 | 86.2% | 91.4% | 7 | 4 |

Feedback here is simulated: reviewers are assumed to record outcomes correctly. No real users were involved.
