# FraudLens — interactive VDUI research workspace

A working HTML/CSS/JavaScript frontend served by a Python FastAPI backend, using the team's actual PaySim data, model outputs, SHAP explanations, anomaly flags, and Power BI artifacts.

## Open it

**Live demo: https://vdui-fraudlens.onrender.com**

Anyone with the link can explore it; no sign-in is needed to view. It runs on Render's free plan, so the first visit after a quiet spell can take up to about a minute while the server wakes up.

### Run it locally

Double-click **Start_Dashboard.cmd**, then visit **http://127.0.0.1:8765**. Keep its terminal open.

On another laptop, install Python 3.12 and run **Setup.cmd** once. Place the original `VDUI_Fraud_Project` in Downloads, or set `VDUI_SOURCE` to its absolute directory before setup/start. The app reads that project and writes its own caches; it does not rewrite the existing PBIX.

## Deployment

| Part | Service | What it does |
|---|---|---|
| Frontend + API | **Render** web service `vdui-fraudlens` (free plan, Singapore) | Serves the FastAPI backend and the HTML/JS frontend from one process. Configured in `render.yaml`; redeploys automatically on every push to `main`. |
| Database | **Neon** Postgres, project `VDUI_FraudLens` (`twilight-bonus-63686769`), Singapore | Stores only small app state in one table, `fraudlens_state`: reviewer notes and the Power BI embed URL. The PaySim data and models are read-only files in `cloud/`, not stored in Postgres. |
| Uptime monitoring | **UptimeRobot** HTTP monitor | Pings `https://vdui-fraudlens.onrender.com/health` on a schedule. This alerts us when the site is down and keeps the free instance from sleeping as often. |

### Health checks

- `GET /health`: lightweight liveness check. It returns `{"status": "ok", "service": "fraudlens"}` and does not load data or touch the database. Render's `healthCheckPath` and UptimeRobot both use it.
- `GET /ready`: deeper readiness check. It confirms the data/model artifacts are present and that Neon answers `SELECT 1`, then returns `"database": "connected"`. Use it for troubleshooting, not for frequent pings, because it wakes the database.

Free hosting can still sleep, restart or hit usage limits; monitoring is not an always-on guarantee.

### Who can access what

- **Website:** public to anyone with the link. Viewing, filtering, thresholds and explanations need no account.
- **Saving changes** (review notes, Power BI URL): needs the `ADMIN_TOKEN`. The site asks for it and keeps it only in that browser tab.
- **Neon database:** not public. Only the Render backend connects, using the `DATABASE_URL` secret stored in Render's environment settings. Teammates cannot open it unless the project owner adds them in the Neon console, or shares the connection string privately.
- **Render / Neon / UptimeRobot dashboards:** owner accounts only.

Never commit `DATABASE_URL` or `ADMIN_TOKEN`; local copies live in the git-ignored `.env.deploy`. More detail is in [docs/HOSTING.md](docs/HOSTING.md).

## Seven views

1. **Overview:** exact full-population totals, hourly fraud amounts and 24-hour moving average, linked transaction-type filters, computed narrative, model selector, threshold control and confusion matrix.
2. **Explain predictions:** guided real examples of a strong fraud signal, a borderline flag, missed fraud, a false alarm and clear legitimate activity. Compare two explanations with a common bar scale. Each explanation separates the model decision from the known simulation label, describes recorded feature values in plain language, and shows signed SHAP contributions in score points. Missing example types are shown as unavailable rather than fabricated.
3. **Browse transactions:** searchable, paginated held-out transactions; queues for flagged cases, missed fraud, false alarms, and Isolation Forest anomalies. Explain opens the same checked explanation component for any transaction and the selected model/threshold.
4. **Sampling results:** read-only class-weighted baseline / random oversampling / SMOTE-NC comparison. Shows saved training sizes, average precision, precision, recall, FP/FN, timings, and validation-selected thresholds. No training button or browser training endpoint is provided.
5. **Model performance:** calibration with 95% Wilson intervals on binned observed rates, temporal and transaction-type error comparisons, original global SHAP and archived EDA figures. Undefined daily rates are gaps rather than false zeroes.
6. **Power BI report:** original PDF snapshot, PBIX/CSV downloads, and a configurable secure Power BI iframe. Live embedding requires a report published to Power BI Service and the viewer's Microsoft permissions/licensing. Until configured, the original PDF is visibly labelled static. Web filters and embedded report slicers are independent.
7. **Project details:** Unit 1/4 mapping, course source links, rubric checklist, and persistent reviewer evidence for Munzner's four nested levels.

### Explainability walkthrough

Open **Explain predictions** (or `/#explain`). At the original model's default threshold of 50/100, the examples include an actual fraud scoring about 99/100, a borderline fraud flag at 50.77/100, missed fraud at 48.78/100, and a legitimate false alarm at 75.99/100. These are actual saved test records, not illustrative scores or synthesized transactions. Examples update with the model, threshold and applied filters.

The reference score plus all positive and negative SHAP contributions reproduces the model output. A +10 contribution means ten model-score points, not money or a guaranteed probability increase. The reference is the model's SHAP baseline, not population fraud prevalence. “Near threshold” means within ten score points of the selected review cutoff; it describes decision sensitivity rather than calibrated confidence. Changing the cutoff changes the flag but leaves the model's explanation unchanged for the same transaction.

The **New to this project?** guide explains synthetic data, simulation hours, unidentified currency, full-dataset versus test-period scopes, precision, recall and errors. CSV exports apply the same type/time filters as the displayed test results.

## Data and methodology

- Dataset: **6,362,620** PaySim transactions, **8,213** labelled fraud cases; simulation steps 1–743. Currency is unspecified; amounts are not asserted to be rupees.
- Full original training period: steps ≤323, 1,951,895 TRANSFER/CASH_OUT rows.
- Untouched original test period: steps 324–743, **818,514 rows**, **4,570 fraud**.
- The original Power BI CSV is an enriched 80,000-row sample, retaining every test fraud and sampling legitimate transactions. Its unweighted prevalence is unsuitable as a population KPI. This app uses full underlying data instead.
- New experiment training: steps ≤260, stratified random cap of 160,000 rows, 298 fraud; validation steps 261–323 (383,630 rows); identical original test period for all methods.
- Scale numeric primitives with training statistics. Treat type and hour as categorical in SMOTE-NC. Recompute derived balance errors afterwards. Target minority/majority ratio 0.1. Do not synthesize validation or test data.
- All new experiments use the same 60-tree Random Forest settings. Only the weighted baseline has class weights; oversampled methods do not double-compensate with weights.
- Select the maximum-F1 threshold on validation, freeze it, then score the test set. The UI threshold is for exploration; do not choose it by maximising displayed test performance and report that as unbiased evaluation.
- Compare sampling methods against the **new weighted baseline**, not the original RF trained on substantially more data.

## Results from this machine

At threshold 0.5, on the same complete future test period:

| New method | Precision | Recall | False alarms | Missed fraud |
|---|---:|---:|---:|---:|
| Class-weighted RF | 99.8685% | 99.7155% | 6 | 13 |
| Random oversampling | 99.8904% | 99.6937% | 5 | 14 |
| SMOTE-NC | 98.0840% | 99.6937% | 89 | 14 |

SMOTE did **not** improve this run. Retain that finding honestly. Results are dataset/seed/model specific, and PaySim's simulated fraud patterns and post-transaction balance fields make it easier than operational fraud detection. New experiment results and thresholds live in `cache/experiments.json`.

The original model's archived scores give 4,562 TP, 1 FP, 8 FN, and 813,943 TN at 0.5. The runtime is pinned to scikit-learn 1.9.0, matching the original saved estimator. Its explanation endpoint also verifies the model output against the saved transaction score and verifies SHAP additivity before returning an explanation. Lab models are trained under the same runtime.

## Course documents reviewed

- [Final syllabus](https://drive.google.com/file/d/1Ba7ijbbgR8n52W-qwosTQ9zUmu4ku1S6/view): Unit 1 foundations, EDA, visual encoding and perception; Unit 4 AI-assisted visualization, uncertainty, XAI and responsible monitoring.
- [Mini-project guidelines](https://drive.google.com/file/d/1ooH_a5ROd_E7yEVSdK33TbqNXD9foXVV/view): Power BI with 3–5 visuals; PPT; IEEE draft; **two papers per student**. The website is an extended showcase, not a replacement for required deliverables.
- [Unit 4 Lecture 6](https://docs.google.com/presentation/d/11Di3IAHFKS6VjiFs8PBahsQp4FOfUp1K/edit): local/global explanation distinction and Munzner validation.

The screenshots are reference material. The grading image describes submissions rather than a new ML algorithm. We map it to deliverables and checks; we do not mark unperformed user studies or missing papers as complete.

## Important boundaries

- This is **post-transaction review**, because new balances are features; it is not a pre-payment fraud blocker.
- SHAP explains model behaviour, not causal mechanisms. Correlated balance features share attribution.
- Archived global SHAP uses a balanced 400-row sample, not population-weighted importance; its panel remains on the original RF and is labelled accordingly.
- Anomaly ≠ fraud. Temporal errors ≠ a formal drift test. Transaction-type comparisons ≠ demographic fairness certification.
- The narrative is a deterministic data summary, not an LLM output. No LLM API or credentials are needed.
- The hosted site is read-only for visitors; only the admin token can save. There are no user accounts. Human-review notes are evidence, not fabricated validation.
- Training is an offline maintenance task only: run `python experiments.py` locally, then `python package_cloud.py` to package refreshed artifacts. The website never starts training, including when run locally. Restart the server after replacing model artifacts so cached scores and explanations are reloaded.
- LIME, counterfactuals, formal drift detection and all remaining syllabus topics are not claimed as implemented.

## Reproduce / test

```powershell
.venv\Scripts\python prepare.py
.venv\Scripts\python experiments.py
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python -m uvicorn server:app --host 127.0.0.1 --port 8765
```

After regenerating caches, restart the web server to reload cached data and explanations. Tests check full counts, filters and filtered exports, threshold behaviour, untouched test membership, resampling ratios, balance identities, local explanation additivity for all models, honest case selection, threshold-independent SHAP contributions, absence of browser training, invalid embed URLs, and artifact routes.

## Code map

`config.py` paths / feature contract; `prepare.py` exact data caches; `experiments.py` offline sampling comparison; `explanations.py` case selection and readable feature/decision context; `server.py` REST API and local persistence; `frontend/explanation-view.js` shared explanation renderer; `frontend/` UI; `tests/` integration checks; `docs/` course/demo handoff.

API documentation: https://vdui-fraudlens.onrender.com/docs (or http://127.0.0.1:8765/docs locally)

## Reference implementations

- [SMOTE-NC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)
- [Secure Power BI embedding](https://learn.microsoft.com/en-us/power-bi/collaborate-share/service-embed-secure)
- [Munzner's nested model](https://www.cs.ubc.ca/labs/imager/tr/2009/NestedModel/)
