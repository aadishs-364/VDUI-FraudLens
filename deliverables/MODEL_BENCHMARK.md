# Final model: XGBoost with recipient amount history

Schema `paysim-history-v2`, 26 inputs: transaction type, amount, simulated hour, 20 account-activity counts and recency values, and 3 recipient amount ratios. Each historical input uses only hours strictly earlier than the scoring hour. No balances, raw account IDs, same-hour events or fraud flags are inputs.

Test period: 818,514 rows, 4,570 fraud. Training 1,568,265 rows; validation 383,630 rows.

| Cutoff | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.4029 (validation-selected) | 70.62% | 35.30% | 47.07% | 1,613 | 671 | 2,957 | 813,273 |
| 0.5000 | 76.28% | 31.95% | 45.03% | 1,460 | 454 | 3,110 | 813,490 |

Average precision 47.57%; ROC-AUC 93.44%. Accuracy at the default cutoff 99.56%; all-legitimate baseline 99.44%.

Average precision of earlier models on the same test period: class-weighted Random Forest 17.41%; XGBoost with three inputs 37.77%; XGBoost with account activity 45.16%.

Source: `cloud/cache/history_benchmark.json` and `cloud/cache/experiments.json`.
