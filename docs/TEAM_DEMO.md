# Four-person demo and handoff

## Aadish — 90 seconds
Open Overview. Explain the question: how can an analyst find fraud and understand a model's flag? Show exact population 6.36M / 8,213 and the full-data timeline. Click TRANSFER and show linked changes. Reset. Explain the frontend/backend architecture and why the enriched Power BI CSV is not used for raw prevalence. Show Power BI report and download the PBIX.

## Aditya — 90 seconds
Explain position/length encodings, zero baselines, accent colours, moving average and EDA. In Model performance show archived amount distribution and correlation chart. Distinguish historical observed fraud from predicted fraud. Explain simulated hours and unspecified currency. Read a second literature paper to meet the two-per-person requirement.

## Kruthik — 2 minutes
Open Sampling results. Explain the chronological train/validation/test partitions. Compare the saved results for weights, repeated examples, and SMOTE-NC synthetic examples; there is no training control. Show the measured trade-off between false alarms and missed fraud in the corrected Sampling results table. Discuss why sampling does not guarantee improvement. Return to Overview and change model/threshold. Explain precision, recall, and the four confusion-matrix cells. Threshold selection in the experiment uses validation, not test.

## Sharath — 2 minutes
Open Explain predictions and enable Compare two explanations. Choose two available examples at a shared score cutoff using the class-weighted forest. Read the observed facts and how they push toward fraud or legitimate activity. Explain how the three inputs change each model score. PaySim’s balance fields and derived discrepancies were excluded after the shortcut audit. Show reference + positive influences − negative influences = output, and explain that these are score points, not probabilities or currency. Select the false alarm and point out that its known label is legitimate despite the flag. Then show missed fraud and a clear legitimate example. Browse transactions opens the same explanation for any row. Distinguish local SHAP from global importance. Finish with Project details; record actual reviewer observations rather than assumed validation.

## Final team tasks

- Complete eight paper summaries (two each), with verified references.
- Keep Power BI report to 3–5 main story visuals for the course submission.
- Update the IEEE draft and final slides with the new experimental protocol and measured results from cache/experiments.json.
- Confirm original PBIX data source paths in Power BI Desktop on the demo laptop.
- For live embedding, Aadish publishes the report through the college Microsoft account and pastes its secure reportEmbed URL into the app. Without that, demonstrate the working web charts and the static original PDF honestly.
- Rehearse twice, keeping one clear story: hook → build-up → insight → action.
