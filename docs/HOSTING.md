# Hosting and maintenance

Render runs the frontend and FastAPI backend together on the free Singapore web service `vdui-fraudlens`. The private source repository is https://github.com/aadishs-364/VDUI-FraudLens.

Neon project: `VDUI_FraudLens` (`twilight-bonus-63686769`), production branch, Singapore. The `fraudlens_state` table stores review notes and the secure Power BI embed URL. Synthetic analytics data and saved models are versioned immutable artifacts in `cloud/`; they are not copied into PostgreSQL.

## Monitoring

- `/health`: lightweight process liveness, HTTP GET/HEAD, returns `status: ok`. Use this for UptimeRobot.
- `/ready`: verifies required artifacts and the Neon connection; returns `database: connected` when successful. Use for troubleshooting, not frequent keep-alive pings.
- Free hosting may sleep, restart, and impose usage limits. Monitoring is not an always-on guarantee.

## Editing

Public visitors can explore filters, thresholds, saved sampling results, and explanations. Saving review notes or a Power BI URL requires the administrator token. The website prompts for it and holds it in the current browser tab's session storage. Retrieve `ADMIN_TOKEN` from Render's environment settings or the ignored local `.env.deploy` file; never put it in slides, Git, or a shared chat.

Hosted retraining is disabled to fit the free instance. Follow the README’s offline rebuild instructions and commit the verified model bundle. Render redeploys on commits to main. The hosted app reads model inputs and test scores from the packaged bundle.

The live Power BI iframe still needs your own secure report embed URL and viewers' Power BI authorization. Until configured, the site displays the original dashboard snapshot and provides artifact downloads.

## Secrets

`DATABASE_URL` and `ADMIN_TOKEN` are backend environment variables. `.env.deploy` is ignored by Git. The database owner connection is limited to this separate academic project; a larger production deployment should migrate to a dedicated least-privilege application role.

## Validation

Automated tests cover the active feature contract, regenerated scores, chronological splits, SHAP for all three forests, filters, calibration, downloads, and service routes. Run `python -m pytest -q` locally with the original inputs or set `VDUI_SOURCE=cloud/source` and `VDUI_CACHE=cloud/cache` to test the packaged artifacts.
