# Week 6b: grounded root-cause memos

54 of 60 alerts from 5 data seeds (one per facility per seed). 11 led to an onset with inbound shortfalls, so the true direct suppliers are known; only those are scored for the cause.

| Method | Model | Passes all checks | Wrong citation | Cause not in citation | Invented facility | Unsupported number | First cause is a true direct supplier | Median seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| template | - | 100% | 0% | 0% | 0% | 0% | 73% | 0.0 |
| grounded | qwen2.5:3b | 39% | 0% | 61% | 0% | 2% | 55% | 12.2 |
| repaired | qwen2.5:3b | 43% | 0% | 57% | 0% | 2% | 55% | 19.8 |
| no_evidence | qwen2.5:3b | 0% | 100% | 100% | 0% | 0% | 0% | 10.9 |
| grounded | llama3.2:3b | 74% | 0% | 22% | 2% | 0% | 45% | 10.2 |
| repaired | llama3.2:3b | 81% | 0% | 17% | 2% | 0% | 45% | 11.0 |
| no_evidence | llama3.2:3b | 0% | 100% | 100% | 0% | 4% | 0% | 9.3 |

Naming a direct supplier at random would be right 85% of the time, so a method below that adds nothing for finding the cause. Methods score lower partly because they may name a supplier two steps away.

`no_evidence` fails the citation checks by design, since it has no ids to cite. It shows what the model says unaided: it named no true supplier.

Order sensitivity: share of alerts where the first cause stays the same when the supplier links are listed in reverse.

- `qwen2.5:3b`: 70% of 20
- `llama3.2:3b`: 55% of 20

The checks cover ids, facilities and numbers. They do not verify that the prose interprets the evidence correctly; that needs human rating, which has not been done.
