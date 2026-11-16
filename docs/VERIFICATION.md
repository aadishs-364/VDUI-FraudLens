# Verification — 16 November 2026

## Automated checks

`python -m pytest tests -q`: **12 passed**, 3.79 seconds (final matched-version run).

Covered exact full-data totals; filter consistency; empty subsets; invalid requests; complete test-set counts (not the enriched BI sample); threshold monotonicity; missed-fraud queue; chronological train/validation/test boundaries; equal test population across models; sampling ratio; derived balance identities; per-transaction TreeSHAP additivity and score agreement for all four models; invalid Power BI URLs and cross-origin writes; calibration bin totals; static and artifact routes.

Compatibility cleanup: runtime pinned to scikit-learn 1.9.0, matching the original saved estimator. Lab models regenerated with the same version. Starlette may emit a test-client deprecation warning; model-version warnings are resolved.

## Browser checks

- Overview populated with 6,362,620 transactions and 8,213 labelled fraud.
- Clicking TRANSFER updated the full-data count to 532,909 / 4,097 fraud and changed the linked held-out metrics to 163,661 rows.
- Missed-fraud queue showed 8 original-model cases at threshold 0.5.
- Transaction 6362584 explained at output 0.487751; baseline plus all contributions matched the model output.
- Sampling lab's Run comparison button started a backend job, disabled while running, and returned to Completed with reproducible result counts.
- Switching models updated the UI correctly. In the final matched-version rerun, SMOTE-NC has 89 false alarms and 14 misses at 0.5.
- Threshold 0.50 → 0.51 changed original-model misses from 8 → 11. Restored 0.50.
- Course mapping and all four reviewer-note forms rendered.
- Original PDF iframe was blank in this browser; replaced it with a verified rendered image of the actual export and a PDF link. The published-report iframe remains configurable separately.
- JavaScript syntax check passed after final UI edits.

## Not claimed

- Live Power BI Service embedding is not connected or tested: a secure published-report URL and Microsoft access are still needed.
- No user study, deployment security review, causal validation, or real-bank evaluation was performed.
- No LLM-generated narrative, formal drift detector, or full-syllabus implementation is claimed.
- Original PPT/IEEE paper/literature entries are not automatically certified complete by the web app.

The local server is left running at http://127.0.0.1:8765 for the user.
