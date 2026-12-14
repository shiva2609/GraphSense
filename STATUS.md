# GraphSense status

14 December 2026. Branch `main`, last commit `b6671c3` (9 November 2026). **Everything after Week 2 is uncommitted and there is no git remote, so this laptop holds the only copy.**

## Summary

- Every planned stage (Weeks 1–8) now has code, tests and results. 57 tests pass.
- The task is hard. The best model reaches PR-AUC 0.215 for predicting a new disruption within 7 days, against 0.089 for guessing.
- **The network helps.** Supplier features add 0.041 to XGBoost. Graph models beat the same network without links by 0.034 to 0.045.
- **Graph models do not beat XGBoost.** XGBoost with supplier features has the highest mean. GATv2 is 0.012 lower, which is within the noise.
- **The model's explanations are worse than simple rules** at finding the links that caused a disruption. Looking for unusual readings at nearby suppliers scores 0.80; the best model-based method scores 0.66.
- Small local LLMs read news well. Their written explanations are not good enough yet: 81% pass the automatic evidence check at best, and the supplier they blame is right less often than a random pick.
- Retraining on alert outcomes did not help. It hurt slightly when the type of shock changed.
- All data is synthetic.

### Claims

| Claim | Evidence | Verdict |
|---|---|---|
| Supplier features help predict onsets | +0.041, 95% CI [+0.021, +0.061], 5/5 seeds | Supported |
| Graph models beat an MLP with the same inputs | GCN +0.034 [+0.017, +0.056], 4/5 seeds; GATv2 +0.045 [+0.026, +0.067], 5/5 | Supported |
| The real links matter, not just having links | GCN beats a shuffled graph by 0.039 [+0.025, +0.056] | Supported |
| News text helps | +0.008 to +0.010, CIs exclude 0, 4–5 of 5 seeds | Small effect |
| GCN loses less than XGBoost when data is late or noisy | At 7 days' delay, GCN 0.167 and XGBoost 0.157; GCN ahead in 4/5 seeds | Weak; no CI |
| GATv2 beats GCN | +0.011 [−0.001, +0.020] | Not shown |
| Temporal attention helps | −0.011 against GCN | Not supported |
| GNN beats XGBoost | −0.012 to −0.034 | Not supported |
| Attention explains the cause | 0.616 against 0.743 for dependency weight | Refuted here |
| F1 above 0.90 | Ongoing disruptions: XGBoost reaches 0.91 on large v1, 0.87 on the noisier v2, 0.83 on small v1. New onsets: 0.31 at best | Only for the easy target, on the easiest data, and not with a GNN |
| LLM memos find the cause | Right on 5 or 6 of 11 alerts (45–55%). Picking a direct supplier at random gives 85%, a fixed template 73% | Not supported |
| Analyst corrections improve news reading | 74% to 84% (qwen), 86% to 91% (llama) on 58 headlines | Weak; small set |
| Outcome feedback improves the model | +0.001 unchanged world; −0.009 [−0.017, −0.002] after a shift | Not supported |

With 5 seeds, the Wilcoxon test cannot go below p = 0.0625, so no comparison reaches p < 0.05. The confidence intervals are not corrected for multiple comparisons.

**Is the data big enough?** The large test splits hold 23, 27, 40, 36 and 26 events (about 241 onset episodes each). That is enough for effects of about 0.03. It is not enough to separate GATv2 from GCN or XGBoost. The small dataset has only 3 to 7 test events per seed and should not carry any conclusion.

## Checklist

DONE-VERIFIED means re-run or directly inspected during this audit.

| Item | Status | Evidence |
|---|---|---|
| **Week 1** generator, loader, EDA, README, tests | DONE-VERIFIED | Seeds 42–44 regenerate identically. `test_data.py`: 18 tests |
| **Week 2** features (64/112), baselines, eval | DONE-VERIFIED | Re-run in 53 s; `baselines.md` and the per-seed CSV are byte-identical |
| **Audit** scripts and report | DONE-VERIFIED | All scripts re-run. Report errors listed in its Corrections section |
| Audit: shuffles, 20 per seed (E1/E3) | DONE-VERIFIED | Means match; the minima in the report were wrong |
| Audit: mutation tests | PARTIAL | 4 of 5 re-injected and caught. The fifth (unmasked onset) was not re-run |
| Audit: A4 on all events | PARTIAL | All 30 events, but seed 42 only |
| Audit: `event_id` in attributions | DONE-VERIFIED | No other output changed. Tags outlive their events (see Risks) |
| Audit: onset leakage diagnostics | DONE-VERIFIED | `task5` output identical |
| Audit: D1, D4, C1, C2, A8 | DONE-VERIFIED | `task6` output identical |
| **Week 3** v2 generator, large datasets | DONE-VERIFIED | `--version v1` matches the old generator. Seeds 42, 46 (v2) and 46 (v1) regenerate identically; the others were not regenerated |
| Week 3 ablations and onset split | PARTIAL | v2: all 120 model runs and 60 split rows match. v1 was not compared with the stored results |
| Week 3 statistics | PARTIAL | 11 of 47 intervals do not contain their own estimate. Method replaced in later stages; the Week 3 table was not recomputed |
| **Week 4** MLP, GCN, controls, depth, direction | DONE-VERIFIED | All 75 main and 35 depth/direction runs match to 1e-16. The validation search was not repeated |
| **Week 5** original run | DIVERGED | Models reproduce, but several conclusions were wrong. Use `week5c_*` |
| Week 5 corrected | DONE-VERIFIED | `results/week5c_summary.md` |
| Week 5 payload schema, 20 examples | DIVERGED | Valid, but "contributions" were only feature sizes. Replaced by 60 evidence packs |
| **Week 6** LLM news extraction | DONE-VERIFIED | `results/week6_news_summary.md` |
| Week 6 grounded memos | PARTIAL | 54 of 60 alerts scored, no human rating. `results/week6_memo_summary.md` |
| **Week 7** stress tests | DONE-VERIFIED | `results/week7_stress_summary.md` |
| Week 7 minimal closed loop | DONE-VERIFIED | `results/week7_closed_loop_summary.md`. Feedback is simulated |
| **Week 8** demo | DIVERGED | Static page `results/demo.html` with stored outputs, not a live app |
| Week 8 README, results table, figures | DONE-VERIFIED | `README.md`, `results/figures/paper_*` |

### Reproducibility

| Command | Outcome |
|---|---|
| `run_baselines` | Identical |
| `run_week3` | Passed the 20-minute limit on a busy machine, so the full script was stopped. All v2 runs were re-run separately: identical |
| `run_week4` | Every stored result re-run from the frozen settings: identical |
| `run_week5` | Crashed at the statistics step (`TypeError`, now fixed). Seeds 42 and 46 with one training seed: identical. The full script was not re-run |

## Numbers

Data: 140 facilities, 248–257 links.

| Dataset | Days | Events | Test events | Onset rate, train / val / test |
|---|---:|---:|---|---|
| Small, `data/` (v1, seeds 42–44) | 365 | 30 | 4 / 3 / 7 | 3.9% / 4.8% / 4.9% |
| Large, `data_large_v2/` (seeds 42–46) | 1,095 | 150 | 23 / 27 / 40 / 36 / 26 | 8.3% / 8.7% / 8.9% |

Test PR-AUC for onset within 7 days, large v2, mean ± SD over 5 seeds:

| Model | PR-AUC |
|---|---:|
| XGBoost (node_neighbour_v2) | 0.2147 ± 0.0517 |
| GATv2 (L=2) | 0.1955 ± 0.0673 |
| GCN (upstream, L=2) | 0.1864 ± 0.0589 |
| TemporalGAT (K=7) | 0.1779 ± 0.0591 |
| TemporalGAT (K=14) | 0.1773 ± 0.0662 |
| XGBoost (node_only) | 0.1742 ± 0.0658 |
| MLP | 0.1549 ± 0.0686 |
| Guessing (onset rate) | 0.0886 ± 0.0287 |

XGBoost and GCN values differ slightly between weeks (0.212 to 0.220 and 0.186 to 0.189) because each stage used its own training settings. Quote the table above.

Already-disrupted target, small v1, 3 seeds: XGBoost 0.901 ± 0.066 (own features), 0.897 ± 0.072 (with suppliers).

## What was fixed

- **Edge removal:** the Week 5 test never removed links, it only zeroed one attribute. With real removal, deleting the 3 links the single-link test ranks highest moves the score by 0.150, against 0.100 for random links.
- **Confidence intervals** now match the difference being reported.
- **Attention stability** compared models with the same starting weights. With independent starts it is 0.77, not 0.97. The new figure is also measured within each facility, so the two are not the same measurement.
- **True-cause labels** used days before the alert. They now use the days leading to the predicted onset.
- **GATv2** had never been tuned. It now is, on validation data.

## Risks

1. **No backup.** Commit and push before anything else.
2. **The test data has been used repeatedly** in Weeks 3–8, and the corrections were made after seeing Week 5 test results. Confirm the main claims on new seeds.
3. **Synthetic only.** News has 28 distinct wordings. Nothing shows this transfers to real data.
4. **The simulator leaks current state.** On-time delivery, utilisation and spot price nearly reveal an ongoing disruption. Use the onset target for claims.
5. **Direct shocks are close to unpredictable** (PR-AUC about 0.02). The skill is mostly in shocks that spread through suppliers.
6. **The reworded headlines were written with the code**, not by an independent person.
7. **Memo causes were scored on only 11 alerts.** Most alerts were false alarms. The run was stopped early, so 54 of 60 alerts are scored.
8. **Event tags outlive events.** In large v2, 15.5% of tagged rows are more than 30 days past the event. The corrected evaluation ignores the tags; the original Week 5 one did not.
9. **Temporal GAT was not tuned**, so its result may understate it.
