# Remaining plan, Semester 1

Remaining weeks available: **3 (assumed; the number was never given).** With 2 weeks, drop Week B and keep its first task. With 4, spend the extra week on real news text.

Weeks 6–8 of the original plan now have working code and results, so this covers only what is unverified or missing. See [STATUS.md](STATUS.md).

## Week A: protect and confirm

**Goal:** a safe repository, and headline claims that hold on data nobody has looked at.

| Task | Deliverable |
|---|---|
| Commit in reviewable pieces and push to a private remote | Clean `git status` |
| Generate seeds 47–56 (v2, 1,095 days, 150 events) | `data_large_v2/seed_47` to `seed_56` |
| Write down the claims and tests first, then run XGBoost, MLP, GCN and GATv2 once with frozen settings | `results/confirm_*` |
| Recompute the Week 3 intervals with the stratified method | `results/week3_stats_corrected.csv` |
| Re-run the fifth mutation, and A4 on seeds 43 and 44 | Two lines in `audit/REPORT.md` |

**Proof:** the claims file is committed before the results. With 10 new seeds, Wilcoxon can go below 0.05.
**Cut if late:** the last two rows.

## Week B: close the evidence gaps

**Goal:** test the language-model parts with people, and the main open modelling question.

| Task | Deliverable |
|---|---|
| Two people rate 30 memos for correctness and usefulness, without seeing the method | `results/memo_ratings.csv`, with agreement |
| Someone else writes or collects 100 headlines and labels them | Independent news test set |
| Finish the last 6 alerts (`python -m graphsense.memo`), then score causes on at least 60 true onsets | Updated memo table |
| Put simple evidence first (unusual supplier readings, share of supply), since both beat the model's own explanations | Memo comparison, old against new evidence |
| Tune temporal GAT on validation data; give GATv2 the supplier features XGBoost gets | One table |

**Proof:** raters agree well enough to report (kappa above 0.6), and tuning never reads the test split.
**Cut if late:** the last row.

## Week C: package

**Goal:** a submission someone else can check.

| Task | Deliverable |
|---|---|
| Write the report around what is supported: the network helps, XGBoost is a strong baseline, attention is a poor explanation | Draft report |
| Update the older project PDF in `results/`, which predates these results | New PDF |
| Run the README from a fresh clone | Pass/fail log |
| Rehearse the demo: one true alert, one false alarm, one memo that fails the check | 5-minute script |

**Proof:** a fresh clone reproduces the main table.
**Cut if late:** the PDF refresh.

## Semester 2

- Real data and a supplier knowledge graph
- A temporal model with F1 above 0.90. The best onset F1 so far is 0.31, so agree a realistic target with your supervisor
- Ranked mitigation actions (memos suggest actions, but nothing scores them)
- A closed loop with real users, and a feedback method that beats plain retraining
- Public benchmark, paper and patent

## Prompt for Week A

```
You are working in the GraphSense repo. Read STATUS.md and PLAN_REMAINING.md first.

Goal: confirm the headline claims on unseen seeds. Do not change any model setting.

1. Show me a commit plan for the uncommitted work, split into reviewable commits. Wait for my OK
   before committing. Do not push until I give you a remote.
2. Write CONFIRM_PLAN.md before generating any data. List the claims, the metric (test PR-AUC,
   y_onset_next_7d, healthy node-days), the paired tests (Wilcoxon over 10 seeds with Holm
   correction, stratified 14-day block bootstrap) and what counts as confirmed. Claims:
   supplier features help XGBoost; GCN beats MLP; GATv2 beats MLP; GATv2 differs from
   XGBoost node_neighbour_v2. Commit it after my OK.
3. Generate seeds 47-56 with generate_synthetic_supply_chain_v2.py --version v2 --n_days 1095
   --n_events 150. Check the DAG, weights and event counts, but no model scores.
4. Run XGBoost (node_only, node_neighbour_v2), MLP, GCN and GATv2 once, 3 training seeds each,
   using the settings in run_week5.py and results/week5c_gat_config.json.
   Write results/confirm_results.csv and results/confirm_summary.md.
5. Recompute the Week 3 intervals with stats.stratified_block_bootstrap_ci into
   results/week3_stats_corrected.csv. Do not overwrite existing results.
6. Run pytest, then update STATUS.md. Report any claim that fails as plainly as one that holds.
```
