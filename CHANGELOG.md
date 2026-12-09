# Changelog

All notable changes to SilkRoad Lens are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## 0.4.0 - 2026-12-09

- Made the purchase planner the landing view, with editable stock, inbound units, backorders and supplier terms.
- Added budget-constrained purchase allocation in whole packs, including minimum orders, remaining stock gaps and pre-receipt risk.
- Added a downloadable plan and a reproducible 40-SKU benchmark. Updated the dashboard theme and forecast timeline annotations.

## 0.3.0 - 2026-12-08

- Added an interactive China–Europe transit-delay stress test with a minimum fill constraint and scenario CSV export.
- Added a reproducible policy matrix, matched physical receipt delays and a separate view of on-hand and in-transit inventory value.
- Reported the cost and committed-stock trade-off and the highest fill achieved across the replay windows.

## 0.2.0 - 2026-12-01

The product release: the analysis becomes a decision cockpit with an audit trail.

### Added

- Streamlit cockpit with five views: Executive, Forecast explorer, Inventory planner, Model quality, and Method & data.
- Multi-page executive PDF (`reports/executive_report.pdf`) generated from pipeline artifacts.
- Deterministic weekly planner brief (`reports/weekly_brief.md`) with no hand-written numbers and no LLM.
- Service-level sensitivity frontier across 90%, 95%, 97.5%, 99%, and 99.5% cycle-service targets.
- SKU capital chart, inventory policy comparison, and forecast quality figure.
- Documentation set: case study, business case, data card, model card, evaluation protocol, ADR, and documentation index.
- CI workflow, Dockerfile, Makefile, and `run.ps1`.
- Test coverage for config, data validation, feature leakage, models, inventory, and the end-to-end pipeline.

### Changed

- README rewritten around the decision, the measured evidence, and the honest naive-policy tradeoff.
- Executive metric deltas now state direction explicitly and compare against the named baseline.
- SKU descriptions are ellipsized consistently in charts and planner tables.

### Fixed

- Inventory frontier labels no longer overlap at five service levels.
- Weekly brief generation no longer depends on a `service_level` column that the metrics table does not contain.
- Test assertion for `NaN` no longer matches ordinary words containing “nan”.

## 0.1.0 - 2026-11-30

The analysis release: a reproducible forecast-to-inventory pipeline on public data.

### Added

- UCI Online Retail II ingestion, cleaning, validation, and a 40-SKU × 106-week panel.
- Synthetic cross-border generator for offline smoke tests and CI.
- Leakage-safe feature builder: lags, rolling statistics, calendar effects, price, lead time, and SKU statistics.
- Baselines: seasonal naive, 4-week moving average, and drift.
- Global quantile gradient boosting (P10/P50/P90) with split-conformal calibration.
- Rolling-origin backtest with WAPE, MASE, bias, pinball loss, and empirical coverage.
- Newsvendor inventory simulation with lead time, safety stock, and stockout, holding, and ordering cost.
- 22 tests and a Ruff lint gate.
