# Week 6a: LLM news extraction

Models run locally through Ollama at temperature 0: `qwen2.5:3b` (357c53fb659c), `llama3.2:3b` (a80c4f17acd5).

Entity linking (exact match, seed 42, 1546 articles): 100.0%.

| Method | Test set | Texts | Event type | Phase | Both correct | Phase macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| rules | templates | 28 | 100.0% | 100.0% | 100.0% | 1.000 |
| rules | paraphrases | 58 | 19.0% | 17.2% | 17.2% | 0.060 |
| qwen2.5:3b | templates | 28 | 96.4% | 96.4% | 92.9% | 0.966 |
| qwen2.5:3b | paraphrases | 58 | 89.7% | 82.8% | 74.1% | 0.832 |
| llama3.2:3b | templates | 28 | 96.4% | 96.4% | 92.9% | 0.966 |
| llama3.2:3b | paraphrases | 58 | 93.1% | 93.1% | 86.2% | 0.931 |

The simulator has only 28 distinct news texts, and the keyword rules were written from them, so the template rows say little. The paraphrases were written alongside this code; they are a robustness check, not an independent benchmark.

## Does text-derived news help onset prediction?

XGBoost, `node_neighbour_v2`, `data_large_v2`, 5 seeds, one fixed config. Differences are against the same model with no news.

| News input | PR-AUC | SD | Difference | 95% CI | Seeds better | Wilcoxon p |
|---|---:|---:|---:|---|---:|---:|
| simulator risk score | 0.2119 | 0.0572 | +0.0112 | [-0.0040, +0.0288] | 3/5 | 0.4375 |
| text: llama3.2:3b | 0.2108 | 0.0561 | +0.0101 | [+0.0032, +0.0177] | 5/5 | 0.0625 |
| text: qwen2.5:3b | 0.2102 | 0.0564 | +0.0095 | [+0.0036, +0.0161] | 4/5 | 0.1250 |
| text: rules | 0.2085 | 0.0618 | +0.0078 | [+0.0024, +0.0145] | 4/5 | 0.1875 |
| no news | 0.2007 | 0.0586 | | | | |

The simulator's risk score is computed from its hidden sentiment and reliability values; the text variants use only the article text.
