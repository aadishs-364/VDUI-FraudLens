# FraudLens — interactive VDUI research workspace

A working HTML/CSS/JavaScript frontend served by a Python FastAPI backend, using PaySim data, balance-free fraud scores, SHAP explanations, and an archived Power BI report.

## Open it

**Live demo: https://vdui-fraudlens.onrender.com**

Anyone with the link can explore it; no sign-in is needed to view. It runs on Render's free plan, so the first visit after a quiet spell can take up to about a minute while the server wakes up.

### Run it locally

Double-click **Start_Dashboard.cmd**, then visit **http://127.0.0.1:8765**. Keep its terminal open.

Install Python 3.12 and run **Setup.cmd** once. The launcher uses the checked-in model bundle and report archive by default.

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
3. **Browse transactions:** searchable, paginated held-out transactions; queues for flagged cases, missed fraud, and false alarms. Explain opens the same checked explanation component for any transaction and the selected model/threshold.
4. **Sampling results:** Account-history boosting benchmark plus the class-weighted baseline, random oversampling, and SMOTE-NC comparison. Shows saved training sizes, average precision, precision, recall, FP/FN, timings, and validation-selected thresholds. No training button or browser training endpoint is provided.
5. **Model performance:** calibration with 95% Wilson intervals on binned observed rates, temporal and transaction-type error comparisons, global SHAP for the selected model and archived EDA figures. Undefined daily rates are gaps rather than false zeroes.
6. **Power BI report:** archived PDF snapshot and historical PBIX/CSV downloads, and a configurable secure Power BI iframe. Live embedding requires a report published to Power BI Service and the viewer's Microsoft permissions/licensing. Until configured, the original PDF is visibly labelled static. Web filters and embedded report slicers are independent.
7. **Project details:** Unit 1/4 mapping, course source links, rubric checklist, and persistent reviewer evidence for Munzner's four nested levels.

### Explainability walkthrough

Open **Explain predictions** (or `/#explain`) to compare selected held-out transactions with known simulation labels. Change the model, cutoff or filters to refresh the examples. An example is unavailable when no test row meets its criteria.

The reference score plus all positive and negative SHAP contributions reproduces the model output. A +10 contribution means ten model-score points, not money or a guaranteed probability increase. The reference is the model's SHAP baseline, not population fraud prevalence. “Near threshold” means within ten score points of the selected review cutoff; it describes decision sensitivity rather than calibrated confidence. Changing the cutoff changes the flag but leaves the model's explanation unchanged for the same transaction.

The **New to this project?** guide explains synthetic data, simulation hours, unidentified currency, full-dataset versus test-period scopes, precision, recall and errors. CSV exports apply the same type/time filters as the displayed test results.

## Data and methodology

- PaySim contains **6,362,620** synthetic transactions and **8,213** labelled fraud cases. The dashboard reports amounts in PaySim units.
- The default XGBoost model uses transaction type, amount, simulated hour of day, and context from earlier hours. All models exclude current and past balances, computed discrepancies, raw account IDs, and the simulator’s fraud flag.
- PaySim v1 clips legitimate sender balances at zero and generates fraud attempts that try to empty accounts. Balance fields can expose those rules or show that the simulator cancelled a transfer. The [PaySim data card](https://www.kaggle.com/ealaxi/paysim1/metadata) advises excluding the four balance columns.
- Training uses steps **1–260**. The account-history benchmarks use all **1,568,265** earlier eligible rows and the three sampling comparisons use a stratified cap of **160,000** rows. Validation uses steps **261–323** and selects each method’s maximum-F1 cutoff. The complete future test period uses steps **324–743**, with **818,514** transfer and cash-out rows including **4,570** labelled frauds.
- The three 60-tree Random Forests share the same training rows and hyperparameters. Class weighting uses the original training rows. Random oversampling repeats frauds, and SMOTE-NC creates fraud examples from numeric amounts while keeping type and hour categorical. Both target one fraud per ten legitimate examples. Sampling and the SMOTE amount scaler use training rows only.
- The **Sampling results** view displays saved average precision and test results at both a common 50/100 score and the validation-selected cutoff. Dashboard cutoff changes are exploratory.
- The archived Power BI, CSV, slides, and original figures describe the earlier balance-based analysis. The Power BI CSV retains all test frauds and samples legitimate records. Use the web dashboard and its filtered score export for the current evaluation.

### Account-history benchmark

The model uses earlier account counts and recency. It also compares the current amount with the typical, largest, and most recent amounts of the same transaction type sent to the recipient. Account identifiers are used to join records. History comes from **strictly earlier simulation hours**.

The [saved report](cloud/cache/history_benchmark.json) and the dashboard’s **Sampling results** compare the default model with the earlier account-history model, the three-input XGBoost, and Gaussian Naive Bayes. The recipient-amount model is selected by its lower average precision across two validation windows. The review cutoff maximizes F1 over the complete validation period.

On the same 818,514 later test transactions, recipient amount history raises average precision from **45.16% to 47.57%**. At the validation-selected cutoff of **40.29/100**, it catches **1,613 of 4,570** labelled frauds and raises **671** false alarms, for **70.62% precision** and **35.30% recall**.

The Naive Bayes benchmark adapts [Chugh et al. (IEEE ICMI 2025)](https://ieeexplore.ieee.org/document/11141199). The paper uses balance fields, describes amount outlier filtering, normalization and class balancing, and leaves the Naive Bayes likelihood family unspecified. Our adaptation chooses Gaussian likelihoods, uses type, amount and simulated hour, and applies the IQR filter, standardization, and class balancing to training only. The saved example includes exact model contributions to log odds and exact SHAP contributions to the score.

## Course documents reviewed

- [Final syllabus](https://drive.google.com/file/d/1Ba7ijbbgR8n52W-qwosTQ9zUmu4ku1S6/view): Unit 1 foundations, EDA, visual encoding and perception; Unit 4 AI-assisted visualization, uncertainty, XAI and responsible monitoring.
- [Mini-project guidelines](https://drive.google.com/file/d/1ooH_a5ROd_E7yEVSdK33TbqNXD9foXVV/view): Power BI with 3–5 visuals; PPT; IEEE draft; **two papers per student**. The website is an extended showcase, not a replacement for required deliverables.
- [Unit 4 Lecture 6](https://docs.google.com/presentation/d/11Di3IAHFKS6VjiFs8PBahsQp4FOfUp1K/edit): local/global explanation distinction and Munzner validation.

The screenshots are reference material. The grading image describes submissions rather than a new ML algorithm. We map it to deliverables and checks; we do not mark unperformed user studies or missing papers as complete.

## Important boundaries

- This is an evaluation on one synthetic dataset. The inputs are available before the balance changes, and real-world performance remains unmeasured.
- SHAP attributes a simulation model’s score to the recorded inputs it used.
- Global SHAP uses a fixed held-out sample of 2,000 transactions for the three sampling models and 512 transactions for the account-history model.
- The earlier Isolation Forest flags remain in the archived artifacts. Temporal and transaction-type comparisons describe test errors.
- The narrative is a deterministic data summary, not an LLM output. No LLM API or credentials are needed.
- The hosted site is read-only for visitors; only the admin token can save. There are no user accounts. Human-review notes are evidence, not fabricated validation.
- Run model training offline and restart the server after replacing the model bundle.
- LIME, counterfactuals, formal drift detection and all remaining syllabus topics are not claimed as implemented.

## Reproduce and test

From the repository root with Python 3.12 and dependencies installed:

```bash
export VDUI_SOURCE=cloud/source VDUI_CACHE=cloud/cache
python -m pytest -q
python -m uvicorn server:app --host 127.0.0.1 --port 8765
```

To rebuild the checked-in models from the original PaySim CSV or a ZIP containing that CSV:

```bash
export VDUI_SOURCE=cloud/source VDUI_CACHE=cloud/cache
python experiments.py --paysim-csv /path/to/PS_20174392719_1491204439457_log.csv
python history_benchmark.py --paysim-csv /path/to/PS_20174392719_1491204439457_log.csv --output cloud/cache/history_benchmark.json --package
python -m pytest -q
```

The trainer checks the test IDs, amounts, types, hours, and labels against the existing test cache before replacing scores. For a separate checkout of the original project, set `VDUI_SOURCE` to its directory and `VDUI_CACHE` to a local cache, run `prepare.py`, then run `experiments.py` using its processed parquet. Rebuild history from the original PaySim CSV, with the report written into `VDUI_CACHE`. Run `package_cloud.py` from those same environment settings to copy the refreshed bundle into `cloud/`.

## Code map

`config.py` paths / feature contract; `prepare.py` exact data caches; `experiments.py` offline sampling comparison; `history_features.py` and `history_benchmark.py` earlier account activity and boosting; `explanations.py` case selection and readable feature/decision context; `server.py` REST API and local persistence; `frontend/explanation-view.js` shared explanation renderer; `frontend/` UI; `tests/` integration checks; `docs/` course/demo handoff.

API documentation: https://vdui-fraudlens.onrender.com/docs (or http://127.0.0.1:8765/docs locally)

## Reference implementations

- [SMOTE-NC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)
- [Secure Power BI embedding](https://learn.microsoft.com/en-us/power-bi/collaborate-share/service-embed-secure)
- [Munzner's nested model](https://www.cs.ubc.ca/labs/imager/tr/2009/NestedModel/)
