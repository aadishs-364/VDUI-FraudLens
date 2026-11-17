# Historical verification — 16 November 2026

This record describes the archived balance-based release. See the README and current automated tests for the balance-free models.

## Automated checks

With the committed cloud artifacts and Python 3.12:

```bash
VDUI_SOURCE=cloud/source VDUI_CACHE=cloud/cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
```

**25 passed** in the final backend run. Two existing framework warnings remain: Starlette's HTTPX test-client deprecation and a duplicate GET/HEAD health operation ID in generated OpenAPI. Neither is a failed check.

Coverage includes full-data and complete held-out totals; type/time filters and CSV exports; empty selections; threshold boundaries and monotonicity; chronological train/validation/test boundaries; unchanged test membership and experiment metrics across all four models; resampling ratios; balance identities; local SHAP additivity and agreement with saved scores; verified real case selection for each model; non-fabrication of unavailable examples; correct known labels for false alarms and missed fraud; readable feature values and discrepancy signs; identical SHAP contributions when only the threshold changes; removal of the POST training endpoint; secure Power BI URL validation; cross-origin write protection; static assets and module delivery.

`node --check --input-type=module` passes for both frontend JavaScript modules. `git diff --check` passes.

## Browser checks on the revised local app

- Overview retains 6,362,620 transactions, 8,213 known fraud transactions and 0.129% prevalence, with a direct entry point into explanations.
- The original model at threshold 50/100 retains 4,562 true positives, 1 false alarm, 8 missed fraud and 813,943 true negatives across 818,514 test transactions.
- Explain predictions displays actual test examples: strong fraud at 99/100 (#4471420), borderline fraud at 50.77/100 (#6281482), missed fraud at 48.78/100 (#6362584), a legitimate false alarm at 75.99/100 (#5086130), and clear legitimate activity at 1/100 (#4463748).
- Strong/borderline comparison renders opposing SHAP effects and a shared bar scale. The borderline example's positive and negative influences almost cancel; no fabricated explanation values are used.
- The false alarm remains labelled legitimate despite its review flag. The missed case remains labelled fraud despite no flag. The clear legitimate example is correctly left unflagged.
- Switching to SMOTE-NC changes the explanation and model name. Its absent borderline example is marked unavailable.
- A PAYMENT filter yields an explicit explanation that models cover only TRANSFER/CASH_OUT in hours 324–743. Clear filters restores available examples.
- Keyboard change from 50 to 51/100 changes true positives from 4,562 to 4,559 and preserves slider focus. Restored 50/100 afterward.
- Browse transactions opens the same readable SHAP component for transaction #5033183; the close control returns focus to the invoking button.
- Sampling results renders the saved comparison tables with no run/retrain button, polling job, or browser training action.
- Desktop explanation comparison has no document-level horizontal overflow. Mobile breakpoints were retained and adapted in CSS; a separate mobile-device run was not performed.

## Scope

The models, datasets and held-out scores were reused; no training or new performance claims were introduced. Explanations remain post-transaction model explanations rather than causal claims or calibrated confidence estimates. Reviewer notes and report configuration retain their existing authorization rules.

Live Power BI embedding still requires a secure reportEmbed URL and the viewer's Microsoft permissions. No user study, real-bank validation, formal drift detector, LIME or counterfactual generator is claimed.
