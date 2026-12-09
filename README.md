<div align="center">

# SilkRoad Lens

### Probabilistic demand forecasting → purchase planning → cash impact

**A reproducible decision system built on 1.07 million real retail transactions.**

[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-0F766E)](.github/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.4.0-0F766E.svg)](CHANGELOG.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0F766E.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/model-quantile%20GBM-0F766E.svg)](docs/model_card.md)
[![Streamlit](https://img.shields.io/badge/app-Streamlit-0F766E.svg)](src/silkroad_lens/app.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F766E.svg)](LICENSE)

[Case study](docs/case_study.md) · [Executive report](reports/executive_report.pdf) · [Weekly brief](reports/weekly_brief.md) · [Business case](docs/business_case.md)

</div>

SilkRoad Lens helps a retail planner decide what to order under a shared purchasing budget. It uses SKU forecasts to set stock targets, allocates cash across SKUs under supplier constraints, and shows which gaps still need action.

![SilkRoad Lens purchase planner](docs/assets/purchase-planner.png)

## Budget-constrained purchase planner

1. Set available cash, additional transit weeks and the safety-stock target.
2. Review on-hand stock, inbound stock due by the planned receipt, backorders, pack sizes, minimum orders and unit costs by SKU.
3. Run the plan, review projected shortages before new orders arrive, and export the SKU-level recommendations and inputs.

The 40-SKU example allocates **9,999.72 CU** of a **10,000 CU** budget to **39 SKUs**, leaving **29,892 units below target**. With two more transit weeks and the same budget, the remaining gap rises to **41,388 units**. Demand comes from historical UK retail data. The opening inventory and supplier terms are example inputs. CU denotes benchmark currency units. [Download the worked example](reports/purchase_plan_demo.csv) · [Purchase methodology](docs/evaluation_protocol.md#12-budget-constrained-purchase-plan)

Reproduce the default plan and the two-week comparison from the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m silkroad_lens.optimization.purchase
python -m silkroad_lens.optimization.purchase --extra-weeks 2 --output reports/purchase_delay_example.csv
```

## China–Europe lead-time stress test

In **Corridor stress test**, set the shipping delay, safety-stock setting and minimum fill rate you need in every backtest window. Compare keeping the original lead time in the planning model with updating it. The view shows fill, cumulative replay cost and average stock value on hand and in transit. Download the exact comparison as CSV.

![SilkRoad Lens corridor stress test](docs/assets/corridor.png)

In the **two-week delay** case with a **99% safety-stock setting**, updating the lead time for the seasonal-naive forecast with a buffer raised overall fill from **76.4% to 80.6%**. Replay cost fell by **7.4%**, while average committed inventory value rose by **31.6%**. The strongest worst-window fill was **79.6%**, so the planner finds no qualifying policy at an **85% floor**.

The example reuses the committed UK retail benchmark and models a hypothetical China–Europe delay. Costs and stock values use benchmark currency units. Historical rerouting motivates the scenario. [IMF shipping context](https://www.imf.org/en/Blogs/Articles/2024/03/07/Red-Sea-Attacks-Disrupt-Global-Trade) · [Scenario output](reports/corridor_sensitivity.csv) · [Replay methodology](docs/evaluation_protocol.md#11-corridor-stress-test)

From the repository root, replay the default matrix using the committed panel and forecasts:

```powershell
$env:PYTHONPATH = "src"
python -m silkroad_lens.optimization.corridor
```

## At a glance

| Dimension | SilkRoad Lens | Baseline | Change |
|---|---:|---:|---:|
| Forecast accuracy (WAPE) | **54.7%** | 72.1% seasonal naive | **−24.1%** |
| Interval calibration (80% coverage) | **78.0%** | 80.0% target | −2.0 pp |
| Fill rate at 99% service | **89.0%** | 86.3% status quo | **+2.7 pp** |
| Average inventory | **$170.2K** | $203.1K status quo | **−16.2%** |
| 12-week relevant cost | **$77.8K** | $81.4K status quo | **−4.4%** |
| Working capital released | **$32.9K** | — | **modeled** |

**Scope:** 40 high-revenue SKUs · 106 weeks of real transactions · 3-fold rolling-origin backtest · 12-week horizon · 1,440 out-of-sample SKU-week predictions per model.

The headline is not a forecast score. It is a decision: **order this much, hold this much cash, accept this fill-rate risk.** The repository makes every step from raw invoice to order recommendation inspectable.

---

## The problem

A cross-border seller commits inventory weeks before demand is known. Two errors are expensive:

- **Stockout:** lost margin, wasted acquisition spend, lower marketplace ranking, unhappy customers.
- **Overstock:** trapped working capital, storage fees, markdowns, obsolescence.

Most small and mid-size sellers plan with a spreadsheet: last year's same week, a growth assumption, and a gut-feel buffer. That approach hides uncertainty, ignores lead time, and cannot answer the question finance actually asks: *what does this decision cost, and what does it release?*

SilkRoad Lens closes that gap with four connected layers:

1. **A probabilistic forecast** at SKU × week level (P10 / P50 / P90).
2. **A lead-time inventory policy** that turns the forecast into order targets and safety stock.
3. **A constrained purchase planner** that allocates cash in supplier pack sizes and surfaces unfilled gaps.
4. **A cash-impact model** that reports fill, inventory, stockout, holding, and ordering cost under explicit assumptions.

![Out-of-sample forecast quality](reports/figures/forecast_quality.png)

*Rolling-origin backtest on 40 SKUs. The model improves point accuracy and keeps 80% interval coverage close to target; it does not claim a perfect forecast.*

---

## Evidence

### Forecast accuracy

Three expanding-window folds, each with a 12-week holdout. No random split. All models see the same cutoffs and rows.

| Model | WAPE ↓ | MASE ↓ | Bias | Pinball 80 ↓ | Coverage 80 |
|---|---:|---:|---:|---:|---:|
| **Quantile GBM** | **54.7%** | **0.99** | **−2.2%** | **40.02** | **78.0%** |
| Moving average | 58.0% | 1.12 | −13.5% | 45.33 | 71.5% |
| Drift | 70.0% | 1.35 | −15.0% | 49.78 | 81.6% |
| Seasonal naive | 72.1% | 1.28 | +16.1% | 52.65 | 74.7% |

WAPE above 50% is expected here: the panel contains lumpy wholesale orders and zero-demand weeks. The useful signal is the gap to the baseline, not the absolute score. The model is a single **global** modeling setup with one gradient-boosted regressor per quantile (P10/P50/P90), not 40 separate per-SKU models and not LightGBM. See the [model card](docs/model_card.md) for the labeling note.

### Inventory decision at the 99% operating point

The simulation replays every 12-week validation path under identical demand, 4-week lead time, and starting inventory.

| Policy | Fill | Avg. inventory | Stockout | Holding | Ordering | Total cost | Cash released |
|---|---:|---:|---:|---:|---:|---:|---:|
| Status quo: seasonal naive + cover | 86.3% | $203.1K | $55.9K | $9.4K | $16.2K | $81.4K | — |
| Naive forecast + 99% newsvendor | 92.2% | $251.3K | $32.1K | $11.6K | $22.8K | $66.5K | −$48.2K |
| **SilkRoad Lens: quantile + 99% newsvendor** | **89.0%** | **$170.2K** | **$42.1K** | **$7.9K** | **$27.8K** | **$77.8K** | **$32.9K** |

![Inventory policy comparison](reports/figures/inventory_policy.png)

*Same demand, same lead time, same starting position. The proposed policy trades some fill for materially lower inventory and a lower total cost than the status quo.*

### The result that keeps it honest

> **A biased naive forecast with a 99% buffer has a lower modeled total cost than the proposed policy.**
>
> Its +16.1% positive bias acts as free safety stock: fill rises to 92.2% and total cost falls to $66.5K. It also ties up **$251.3K** of inventory — **$81.2K more** than the proposed policy. If working capital is unconstrained, the naive policy looks better on this simulation. If cash efficiency matters, the model policy releases $32.9K while still improving fill and lowering cost versus the status quo.

This tradeoff is the point of the project. Forecast accuracy alone does not guarantee a better inventory policy; bias, order cost, and the shape of the forecast tail all matter. The repository reports all three policies and the full service-level frontier instead of hiding the uncomfortable comparison.

### The operating point is a choice

| Cycle service | Fill | Avg. inventory | Total cost | Cash released vs. status quo |
|---:|---:|---:|---:|---:|
| 90.0% | 86.0% | $129.2K | $89.0K | $73.9K |
| 95.0% | 87.1% | $142.8K | $84.4K | $60.3K |
| 97.5% | 88.1% | $155.1K | $80.4K | $48.0K |
| **99.0%** | **89.0%** | **$170.2K** | **$77.8K** | **$32.9K** |
| 99.5% | 89.6% | $180.4K | $76.3K | $22.7K |

The 99% target is a conservative planning choice, not a mathematically unique optimum. A simple critical-ratio estimate with a 4-week overage window is about 97.8%. The frontier shows what a cash-constrained seller gives up, and what a service-constrained seller pays.

![Service-level frontier](reports/figures/inventory_frontier.png)

### What is measured vs. modeled

| Layer | Status | Evidence |
|---|---|---|
| Forecast accuracy | **Measured** | Rolling-origin backtest on real transactions |
| Interval calibration | **Measured** | Empirical 80% coverage |
| Fill rate, inventory, cost | **Modeled** | Simulation with stated assumptions |
| Working-capital release | **Modeled** | Average inventory value × unit cost |
| Live client savings | **Not claimed** | No pilot, no audited P&L |

The panel generates about **$3.11M of revenue over 106 weeks**, or roughly **$1.53M annualized**. The $32.9K inventory release is about **2.2% of annualized panel revenue** — a mechanical ratio, not a promise that a $10M seller would release $220K. Scaling is not linear.

---

## Architecture

```mermaid
flowchart LR
    Source["UCI transactions or synthetic data"] --> Panel["Validated weekly SKU panel"]
    Panel --> Model["Rolling-origin forecasts and calibration"]
    Model --> Replay["Historical fill and cost replay"]
    Model --> Plan["Budget-constrained purchase plan"]
    Inputs["Stock position, supplier terms and cash"] --> Plan
    Replay --> Evidence["Dashboard, PDF and weekly brief"]
    Plan --> Review["Order review and CSV"]
```

[Forecast pipeline diagram](docs/assets/architecture.svg)

**Design choices**

- **One global model** shares strength across SKUs and keeps the interface small enough to replace.
- **Quantiles, not a point forecast**, because the inventory decision depends on the tail.
- **A cost model, not just accuracy**, because a forecast win is not automatically a business win.
- **A versioned forecast snapshot** that both the historical replay and purchase planner can reuse.
- **Public data by default**, so a reviewer can rerun the entire analysis.

| Module | Responsibility |
|---|---|
| `data/` | UCI ingestion, cleaning, synthetic fallback, validation |
| `features/` | lag/rolling features, calendar effects, leakage-safe SKU statistics |
| `models/` | seasonal naive, moving average, drift, quantile GBM, conformal calibration |
| `optimization/` | newsvendor simulation, corridor sensitivity, purchase allocation |
| `explain/` | deterministic, artifact-grounded weekly planner brief |
| `app.py` | Streamlit cockpit for executives, planners, and model review |
| `reporting.py` | static figures and a multi-page executive PDF |

---

## Quickstart

**Requirements:** Python 3.11+, 4 GB RAM. The full UCI run takes a few minutes on a laptop.

### 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,report]"
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,report]"
```

### Try the saved benchmark

Launch the app from the repository root after installation. The forecast, panel and worked purchase plan are committed for immediate review.

```bash
streamlit run src/silkroad_lens/app.py
```

### 2. Add the public data

Download [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place the workbook at:

```text
data/raw/online_retail_II.xlsx
```

The raw file is 45.6 MB and is not committed. The processed 40-SKU panel is committed so the app and reports work immediately.

### 3. Reproduce the analysis

Windows PowerShell:

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.data.load --config configs/base.yaml --force
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m silkroad_lens.reporting --config configs/base.yaml
streamlit run src/silkroad_lens/app.py
```

macOS/Linux:

```bash
export PYTHONPATH=src
python -m silkroad_lens.data.load --config configs/base.yaml --force
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m silkroad_lens.reporting --config configs/base.yaml
streamlit run src/silkroad_lens/app.py
```

Open `http://localhost:8501`.

**No raw workbook?** Run the synthetic smoke test:

```powershell
python -m silkroad_lens.pipeline --config configs/base.yaml --synthetic
```

Synthetic results are for integration testing only and are never presented as evidence.

### 4. Verify

```powershell
python -m pytest -q
python -m ruff check src tests
```

### Docker

```bash
docker build -t silkroad-lens .
docker run --rm -p 8501:8501 silkroad-lens
```

The image ships the committed processed panel and report artifacts; it does not need the raw workbook.

---

## Repository map

```text
silkroad-lens/
├── configs/base.yaml                 # data, forecast, model, and inventory settings
├── data/
│   ├── raw/                          # UCI workbook (git-ignored)
│   └── processed/weekly_demand.parquet
├── docs/
│   ├── case_study.md                 # recruiter-facing narrative
│   ├── business_case.md              # decision memo, tradeoffs, pilot design
│   ├── data_card.md                  # provenance, cleaning, biases
│   ├── model_card.md                 # model, metrics, limitations, monitoring
│   ├── evaluation_protocol.md        # splits, leakage controls, cost assumptions
│   └── adr/0001-forecasting-approach.md
├── reports/
│   ├── executive_report.pdf
│   ├── weekly_brief.md               # generated, no hand-written numbers
│   ├── forecast_metrics.csv
│   ├── inventory_metrics.csv
│   ├── inventory_sensitivity.csv
│   └── figures/
├── src/silkroad_lens/
│   ├── data/ · features/ · models/ · optimization/ · explain/
│   ├── pipeline.py                   # end-to-end run
│   ├── reporting.py                  # figures + PDF
│   └── app.py                        # Streamlit cockpit
└── tests/                            # unit, leakage, and end-to-end pipeline tests
```

---

## Methodology

**Forecasting**

- Baselines: seasonal naive (lag 52), 4-week moving average, drift.
- Global `HistGradientBoostingRegressor(loss="quantile")`, one regressor per quantile (P10/P50/P90).
- Features: lags 1/2/4/8/13/26/52, rolling mean/std 4/8/13, week-of-year sin/cos, month, quarter, price, lead time, SKU mean/std/CV/trend.
- Split-conformal adjustment on the last 12 training weeks of each fold.
- Recursive 12-week forecasts; quantiles sorted and clipped at zero.
- Rolling-origin evaluation with a strict cutoff; no future demand or future price in any feature.

**Inventory**

- Newsvendor critical fractile with a 4-week lead time and weekly review.
- Safety stock from lead-time demand variability, approximated from the P10/P90 interval.
- Three policies replayed on the same demand path: status quo, naive + buffer, model + buffer.
- Cost model: 40% gross margin, 20% annual holding cost, $50 per order, lost sales at unit margin.
- Sensitivity across 90%, 95%, 97.5%, 99%, and 99.5% cycle-service targets.

**Evaluation**

- Metrics: WAPE, MASE, bias, pinball loss, empirical 80% coverage.
- No random train/test split for time series.
- Tests include a direct leakage check: changing future demand must not change past features.
- Inventory results are decision simulations, not causal estimates or audited savings.

Full detail: [evaluation protocol](docs/evaluation_protocol.md) · [model card](docs/model_card.md) · [data card](docs/data_card.md) · [ADR](docs/adr/0001-forecasting-approach.md).

---

## Data

| Source | Use | License |
|---|---|---|
| [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | Real transaction benchmark: 1,067,371 rows, 2009–2011 | CC BY 4.0 |
| `silkroad_lens.data.synthetic` | Offline smoke tests and demos | Generated in-repo |

The benchmark is a **UK online giftware retailer**, not a Chinese cross-border seller. It is used because the transactions are real, the licence is clear, and anyone can reproduce the pipeline. The decision logic transfers to cross-border inventory; the dollar results do not. The raw workbook is not redistributed. Customer IDs are dropped; no PII is published.

---

## What did not work

- **The naive forecast is a strong inventory baseline.** Its positive bias acts as free safety stock. With a 99% buffer it has the lowest modeled total cost but ties up $81.2K more inventory than the proposed policy.
- **Better forecasts increased ordering frequency.** The model places 556 orders versus 323 for the status quo, adding $11.7K of order cost. MOQs and container batching would change the policy.
- **The forecast tail is slightly narrow.** 80% coverage is 78.0%, and the 99% buffer relies on a normal approximation rather than empirical residuals.
- **Promotion blindness.** The public benchmark has no reliable promotion calendar. A real cross-border pilot needs 11.11, Black Friday, and Chinese New Year features before trusting the tail.
- **Retrospective SKU selection.** The top-40 panel uses full-period revenue, which is a documented benchmark choice, not a live assortment decision.
- **No external signals in v0.1.** Freight indices, port activity, and news are on the roadmap, not in the results.

These are documented in the [model card](docs/model_card.md) and [business case](docs/business_case.md) rather than buried in a notebook.

---

## Roadmap

| Horizon | Work | Status |
|---|---|---|
| v0.1 | Public-data pipeline, baselines, quantile model, inventory simulation | **Done** |
| v0.2 | Streamlit cockpit, executive PDF, deterministic weekly brief, sensitivity frontier | **Done** |
| Next 4–6 weeks | Promotion/event features, empirical residual bootstrap, MOQ and container constraints, drift monitoring | Planned |
| Weeks 7–12 | China cross-border pilot dataset, multi-warehouse allocation, bilingual executive report, planner shadow-mode pilot | Planned |
| Semester | Integrate with RiskBridge, add user interviews and a live pilot readout | Planned |

The immediate next experiment is **tail calibration**: replace the normal approximation with empirical residual bootstrapping and test whether the 99% policy still releases cash after MOQ constraints are added.

---

## Skills demonstrated

| Area | Evidence in this repository |
|---|---|
| **AI / machine learning** | Global quantile gradient boosting, conformal calibration, recursive forecasting, leakage controls |
| **Data science** | Rolling-origin backtest, WAPE/MASE/pinball/coverage, sensitivity analysis, error interpretation |
| **IT / engineering** | Typed Python package, 27 tests, CI, Docker, Streamlit, deterministic report generation |
| **Economics** | Newsvendor critical ratio, opportunity cost of inventory, service–cost frontier, unit economics |
| **Business / consulting** | Executive memo, pilot design, assumption register, explicit measured-vs-modeled boundary, decision-ready tradeoffs |

---

## About

Built as the flagship case study in a portfolio for Tsinghua University's IMIS program. The portfolio spans AI, data science, IT, economics, and business, with a focus on cross-border commerce and financial inclusion in China's digital economy. The companion flagship, **RiskBridge**, applies the same standard to SME credit risk.

This repository is a decision-support demo, not a production purchasing system. A human planner must review order recommendations, especially for high-capital or long-lead-time SKUs.

---

## Citation

```bibtex
@misc{silkroadlens2026,
  title  = {SilkRoad Lens: Cross-Border Demand Forecasting and Inventory Intelligence},
  author = {{SilkRoad Lens Project}},
  year   = {2026},
  note   = {Open-source portfolio case study}
}
```

If you use the underlying data, cite the dataset:

```bibtex
@misc{chen2012onlineretailii,
  author    = {Chen, Daqing},
  title     = {Online Retail II},
  year      = {2012},
  publisher = {UCI Machine Learning Repository},
  doi       = {10.24432/C5CG6D},
  url       = {https://archive.ics.uci.edu/dataset/502/online+retail+ii}
}
```

## License

Code and documentation: MIT. Data: CC BY 4.0, not redistributed. See [LICENSE](LICENSE) and the [data card](docs/data_card.md).
