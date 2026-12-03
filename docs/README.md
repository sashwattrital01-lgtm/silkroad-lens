# Documentation

This folder is the audit trail for SilkRoad Lens. The README is the pitch; these documents are the evidence and the caveats.

## Start here

| Document | Audience | What it answers |
|---|---|---|
| [Case study](case_study.md) | Recruiters, product, consulting | What was the decision, what did I build, and what does it prove? |
| [Business case](business_case.md) | Finance, operations, executives | What changes, what does it save, and what would break it? |
| [Executive report (PDF)](../reports/executive_report.pdf) | Decision-makers | Two-page memo with charts, assumptions, and pilot plan |
| [Weekly brief](../reports/weekly_brief.md) | Planners | Generated operating note with this run's actions and risks |

## Technical evidence

| Document | What it covers |
|---|---|
| [Data card](data_card.md) | Provenance, cleaning, schema, known biases, licence |
| [Model card](model_card.md) | Model type, features, metrics, calibration, limitations, monitoring |
| [Evaluation protocol](evaluation_protocol.md) | Splits, leakage controls, metric definitions, inventory assumptions |
| [ADR 0001](adr/0001-forecasting-approach.md) | Why a global quantile GBM instead of per-SKU LightGBM |
| [Architecture](assets/architecture.svg) | End-to-end flow from transactions to cockpit |

## Reproduce

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.data.load --config configs/base.yaml --force
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m silkroad_lens.reporting --config configs/base.yaml
python -m pytest -q
python -m ruff check src tests
```

The app reads only the artifacts in `reports/` and `data/processed/`. If the app and a chart disagree, rerun the pipeline; the pipeline is the source of truth.

## Reading paths

- **5 minutes:** README → case study → executive report.
- **Technical review:** data card → evaluation protocol → model card → tests.
- **Business review:** business case → sensitivity table → pilot design.
- **Reproduction:** quickstart → pipeline output → `reports/run_metadata.json`.
