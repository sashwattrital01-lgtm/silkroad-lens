# Case Study · SilkRoad Lens

**A decision system for cross-border inventory: probabilistic demand forecasts, lead-time order targets, and a modeled cash impact.**

---

## The decision

A seller must commit to inventory weeks before demand is known. The planner's real question is not "what will sales be?" It is:

> *How much do I order now, how much cash does that tie up, and what service risk am I accepting?*

SilkRoad Lens uses probabilistic SKU forecasts to estimate stock targets. The historical replay compares the fill and cash trade-offs of alternative stock policies. The purchase planner applies those forecasts to an inventory snapshot and recommends order quantities under a shared cash limit and supplier terms.

I built the project end to end: problem framing, data cleaning, leakage-safe feature engineering, quantile modeling, rolling-origin evaluation, inventory simulation, the Streamlit cockpit, the executive PDF, and the test suite.

---

## Why this problem

Cross-border commerce makes the inventory bet longer and less forgiving. A seller may commit 45–90 days before demand is realized, then absorb platform promotions, influencer spikes, freight delays, and tariff changes. Both errors are expensive:

- **Stockout:** lost margin, wasted acquisition spend, lower marketplace ranking, damaged customer trust.
- **Overstock:** trapped working capital, storage fees, markdowns, and obsolescence.

Most small and mid-size operators plan with last year's same week, a growth assumption, and a gut-feel buffer. That approach has three failures: it hides uncertainty behind one number, it does not connect the forecast to a lead-time order decision, and it cannot tell finance what the decision costs or releases.

I used the public **UCI Online Retail II** dataset because the transactions are real, the licence is clear, and a reviewer can reproduce every number. The benchmark is a UK giftware retailer, not a Chinese cross-border seller. That distinction is stated everywhere: the decision logic transfers; the dollar results do not.

---

## What I built

### 1. A reproducible data layer

- 1,067,371 raw invoice lines, cleaned to positive, non-cancelled transactions.
- 40 high-revenue SKUs with at least 80 weeks of history and 1,000 units of demand.
- 106 weekly buckets (2009-11-30 to 2011-12-05), 4,176 SKU-week rows.
- Validation for schema, duplicate SKU-weeks, missing weeks, negative demand, and complete calendars.
- A synthetic cross-border generator for CI and offline demos, never used as evidence.

### 2. A leakage-safe forecasting pipeline

- Baselines: seasonal naive, 4-week moving average, drift.
- One **global** quantile modeling setup: one gradient-boosted regressor per quantile (P10/P50/P90).
- Features: lags 1–52, rolling mean/std 4/8/13, week-of-year sin/cos, month, quarter, price, lead time, and SKU-level mean/std/CV/trend.
- Split-conformal calibration on the last 12 training weeks of each fold.
- Recursive 12-week forecasts with sorted, non-negative quantiles.
- Three expanding-window folds; every model sees the same cutoffs and validation rows.

The model is scikit-learn's histogram gradient boosting, labeled **Quantile GBM** everywhere. It is not LightGBM, and the repository does not pretend otherwise. The [ADR](adr/0001-forecasting-approach.md) records why.

### 3. A decision layer, not just a forecast

- Newsvendor policy with a 4-week lead time and weekly review.
- Safety stock derived from lead-time demand variability.
- Three policies replayed on identical demand paths: status quo, naive + buffer, model + buffer.
- Cost model: 40% gross margin, 20% annual holding cost, $50 per order, lost sales at unit margin.
- Sensitivity across 90%, 95%, 97.5%, 99%, and 99.5% cycle-service targets.

### 4. A product surface

- A Streamlit cockpit with three views: executive summary, inventory planner, and model quality.
- An executive PDF with the decision memo, forecast evidence, inventory tradeoff, assumptions, and pilot plan.
- A deterministic weekly brief generated from the artifacts — no hand-written numbers, no LLM.
- CI, Docker, 22 tests, and a lint gate.

---

## Evidence

### Forecast quality

| Model | WAPE ↓ | MASE ↓ | Bias | 80% coverage |
|---|---:|---:|---:|---:|
| **Quantile GBM** | **54.7%** | **0.99** | **−2.2%** | **78.0%** |
| Moving average | 58.0% | 1.12 | −13.5% | 71.5% |
| Drift | 70.0% | 1.35 | −15.0% | 81.6% |
| Seasonal naive | 72.1% | 1.28 | +16.1% | 74.7% |

The model cuts WAPE by **24.1%** versus seasonal naive and lands close to the nominal 80% coverage target. WAPE above 50% is not a bug: the panel contains lumpy wholesale orders and zero-demand weeks. The useful signal is the out-of-sample gap to simple baselines.

### Inventory outcome at 99% service

| Policy | Fill | Avg. inventory | Total cost (12 wk) | Cash released |
|---|---:|---:|---:|---:|
| Status quo: seasonal naive + cover | 86.3% | $203.1K | $81.4K | — |
| Naive forecast + 99% newsvendor | 92.2% | $251.3K | $66.5K | −$48.2K |
| **SilkRoad Lens: quantile + 99% newsvendor** | **89.0%** | **$170.2K** | **$77.8K** | **$32.9K** |

Versus the status quo, the proposed policy improves fill by **2.7 percentage points**, releases **$32.9K** of average inventory (**−16.2%**), and lowers modeled 12-week relevant cost by **4.4%**. The stockout and holding savings ($15.3K) more than offset the $11.7K increase in ordering cost.

---

## The tradeoff that matters

The most important result is not the model's win. It is the comparison that complicates it.

A naive forecast with a 99% buffer has a **lower modeled total cost** than the proposed policy — $66.5K versus $77.8K. Its +16.1% positive bias acts as free safety stock: it over-orders, fill rises to 92.2%, and stockout cost falls. It also ties up **$251.3K** of inventory, $81.2K more than the model policy.

That produces a real decision, not a marketing claim:

- If the objective is **minimum modeled cost** and working capital is unconstrained, the biased naive policy looks better in this simulation.
- If the objective is **cash efficiency**, the model policy releases $32.9K while still improving fill and lowering cost versus the status quo.
- If the seller is **service-constrained**, the 99.5% operating point improves fill to 89.6% at a lower total cost but releases only $22.7K.

The right operating point depends on the constraint. That is why the cockpit shows the frontier instead of one cherry-picked number.

This finding also changed how I frame the project. The deliverable is not "my model is better." It is "here is the decision, the evidence, the tradeoff, and the condition under which I would choose differently."

---

## What I would do in a real engagement

**Stage 1 — shadow mode (8 weeks).** Run the model beside 20–40 SKUs without changing purchase orders. Log recommendations, planner decisions, and override reasons. Measure WAPE, bias, coverage, fill, inventory, stockout units, and expedite spend.

**Stage 2 — controlled pilot (8–12 weeks).** Split SKUs into matched treatment and control groups by volume, margin, and lead time. Pre-register success metrics and guardrails. Keep a human planner in the loop.

**Stage 3 — scale only if the evidence supports it.** Re-fit the cost model with finance, add promotion calendars, MOQs, container constraints, and multi-warehouse allocation. Replace assumptions with the company's general ledger.

The public benchmark cannot prove a China cross-border lift. It can prove that the pipeline is reproducible, the evaluation is honest, and the decision logic is sound enough to test with a real seller.

---

## What this project demonstrates

| Target role | What the work shows |
|---|---|
| **Product management** | A named user and decision, a metric tree from forecast to cash, a working cockpit, explicit non-goals, and a pilot plan |
| **Tech consulting** | Issue framing, baseline discipline, scenario analysis, an executive memo, and a cost-of-error model |
| **Quantitative analysis** | Rolling-origin backtesting, calibration, bias analysis, sensitivity, and a clear measured-vs-modeled boundary |
| **AI strategy** | A narrow model with a replaceable interface, human-in-the-loop design, monitoring plan, and honest failure modes |

It also demonstrates the engineering standard I want to carry into the IMIS program: typed Python, tests, CI, Docker, deterministic reports, and documentation that a reviewer can audit.

---

## Limitations

- The benchmark is a UK online giftware retailer, not a Chinese cross-border seller.
- Demand is sales, not latent demand; stockouts censor the target.
- The cost model is an assumption, not a general ledger.
- The top-40 SKU selection is retrospective and uses full-period revenue.
- The simulation is single-echelon and ignores MOQs, containers, and multi-warehouse allocation.
- The 80% interval is slightly narrow, and the 99% tail uses a normal approximation.
- No live pilot, no audited savings, no causal claims about price or promotion.

These are documented in the [model card](model_card.md), [data card](data_card.md), and [evaluation protocol](evaluation_protocol.md).

---

## Artifacts

- [Executive report](../reports/executive_report.pdf)
- [Weekly planner brief](../reports/weekly_brief.md)
- [Business case](business_case.md)
- [Model card](model_card.md)
- [Data card](data_card.md)
- [Evaluation protocol](evaluation_protocol.md)
- [Repository README](../README.md)

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m silkroad_lens.reporting --config configs/base.yaml
streamlit run src/silkroad_lens/app.py
```


## What to buy with a fixed cash budget

A planner can enter stock on hand, expected receipts, backorders and supplier terms, then solve for purchase quantities and review the remaining gaps. With the example inventory assumptions, the optimizer spends **9,999.72 CU** on **39 SKUs** under a **10,000 CU** cap. It leaves **29,892 units below target** and identifies **40 SKUs** with forecast gaps before a new purchase would arrive. A two-week delay raises the remaining target gap to **41,388 units** at the same cap. The decision owner can review expediting or stock transfers for near-term gaps and keep the purchase CSV as an audit record. [Worked plan](../reports/purchase_plan_demo.csv) · [Purchase methodology](evaluation_protocol.md#12-budget-constrained-purchase-plan)

## Planning for a China–Europe transit delay

The planning decision changes when receipts move two weeks later. Holding the original schedule, the seasonal-naive policy with a 99% buffer filled **76.4%** of demand in the replay. Updating its planning lead time increased fill to **80.6%** and lowered combined stockout, ordering and on-hand holding costs by **7.4%**. Average committed inventory rose from **185.0K to 243.4K** in benchmark currency units, including stock in transit.

The best policy under this delay filled **79.6%** in its worst replay window. An 85% minimum would require a wider choice of policies, such as a different opening stock position or an expedited order. Their economics need actual carrier and seller inputs before a purchasing decision. [Scenario results](../reports/corridor_sensitivity.csv) · [Evaluation protocol](evaluation_protocol.md#11-corridor-stress-test)
