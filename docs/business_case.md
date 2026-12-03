# Business Case — SilkRoad Lens

**Decision:** replace a spreadsheet-style seasonal-naive cover policy with a probabilistic forecast and a lead-time newsvendor buffer for 40 high-revenue SKUs.

**Evidence base:** 3-fold rolling-origin backtest on UCI Online Retail II, 36 out-of-sample weeks, 1,440 SKU-week predictions per model. Inventory results are a **simulation** under explicit cost assumptions, not an audited client result.

**Headline at the 99% cycle-service operating point:**

| Metric | Status quo | SilkRoad Lens | Change |
|---|---:|---:|---:|
| Forecast WAPE | 72.1% | **54.7%** | **−17.4 pp** |
| Fill rate | 86.3% | **89.0%** | **+2.7 pp** |
| Average inventory | $203.1K | **$170.2K** | **−$32.9K (−16.2%)** |
| Stockout cost (12 wk) | $55.9K | **$42.1K** | **−$13.7K** |
| Holding cost (12 wk) | $9.4K | **$7.9K** | **−$1.5K** |
| Order cost (12 wk) | $16.2K | $27.8K | +$11.7K |
| **Total relevant cost (12 wk)** | **$81.4K** | **$77.8K** | **−$3.6K (−4.4%)** |

The result is not “the model wins everywhere.” It is a specific, defensible trade: better forecasts plus a service-level buffer release working capital and improve service, while ordering more frequently raises order cost. The model still wins on total relevant cost versus the status quo.

---

## 1. The problem

A cross-border seller commits inventory weeks before demand is known. Two errors are expensive:

- **Stockout:** lost margin, wasted acquisition spend, lower marketplace ranking, unhappy customers.
- **Overstock:** trapped cash, storage and markdown costs, obsolescence.

Most small and mid-size sellers plan with a spreadsheet: last year’s same week, a growth assumption, and a gut-feel buffer. That approach has three failures:

1. It hides uncertainty behind a single number.
2. It does not connect the forecast to a lead-time order decision.
3. It cannot quantify the cash-versus-service tradeoff for finance.

SilkRoad Lens addresses those three failures with a probabilistic forecast, a lead-time newsvendor policy, and a planner cockpit that shows the frontier.

## 2. What is measured versus modeled

| Layer | Status | Evidence |
|---|---|---|
| Demand forecast accuracy | **Measured** | Rolling-origin backtest on real transactions |
| Interval calibration | **Measured** | Empirical 80% coverage |
| Fill rate / inventory / cost | **Modeled** | Simulation with stated assumptions |
| Working-capital release | **Modeled** | Average inventory value × unit cost |
| Live client savings | **Not claimed** | No pilot, no audited P&L |

This distinction is deliberate. A portfolio project should not present a simulated dollar as an invoice.

## 3. Forecast result

| Model | WAPE ↓ | MASE ↓ | Bias | Pinball 80 ↓ | Coverage 80 |
|---|---:|---:|---:|---:|---:|
| **Quantile GBM** | **54.7%** | **0.99** | **−2.2%** | **40.02** | **78.0%** |
| Moving average | 58.0% | 1.12 | −13.5% | 45.33 | 71.5% |
| Drift | 70.0% | 1.35 | −15.0% | 49.78 | 81.6% |
| Seasonal naive | 72.1% | 1.28 | +16.1% | 52.65 | 74.7% |

The Quantile GBM cuts WAPE by **24.1%** relative to seasonal naive and has near-nominal 80% coverage. It is not a suspiciously perfect result: WAPE above 50% reflects lumpy wholesale demand, zero-demand weeks, and a difficult 12-week horizon.

## 4. Inventory result

Simulation assumptions:

- 4-week lead time, weekly review.
- 40% gross margin.
- 20% annual holding cost on unit cost.
- $50 per order.
- Lost-sales cost = unit margin only.
- Initial inventory = mean of the last 4 pre-cutoff weeks × lead time.
- 12-week validation path per SKU per fold.

| Policy | Fill rate | Avg. inventory | Stockout cost | Holding | Ordering | Total cost | Cash released |
|---|---:|---:|---:|---:|---:|---:|---:|
| Status quo: seasonal naive + cover | 86.3% | $203.1K | $55.9K | $9.4K | $16.2K | $81.4K | — |
| Naive forecast + 99% newsvendor | 92.2% | $251.3K | $32.1K | $11.6K | $22.8K | $66.5K | −$48.2K |
| **SilkRoad Lens: quantile + 99% newsvendor** | **89.0%** | **$170.2K** | **$42.1K** | **$7.9K** | **$27.8K** | **$77.8K** | **$32.9K** |

### Why the model policy wins versus the status quo

- **Better point forecast:** WAPE 54.7% vs. 72.1%, so the order is anchored on a more accurate median.
- **Explicit safety stock:** the status quo has no buffer beyond the forecast; the model policy sets one from lead-time variance.
- **Lower inventory:** the model holds 16.2% less average inventory while improving fill by 2.7 points.
- **Lower total cost:** stockout and holding savings ($15.3K) more than offset the $11.7K increase in order cost.

### The uncomfortable result: naive + 99% has lower total cost

The naive forecast has a **+16.1% positive bias**. That bias acts as an accidental safety stock: it over-orders, which raises inventory to $251.3K but pushes fill to 92.2% and total cost down to $66.5K.

This is an important finding, not a footnote:

- If the objective is **minimum total cost** and working capital is unconstrained, the biased naive policy looks better in this simulation.
- If the objective is **cash efficiency**, the model policy releases **$81.2K** more inventory than naive + 99% while giving up 3.2 points of fill.
- A CFO with a working-capital constraint may prefer the model; a CFO optimizing only the modeled cost line may prefer naive + a buffer.

The honest conclusion is that **forecast accuracy alone does not guarantee a lower-cost inventory policy**. The cost of ordering, the bias of the baseline, and the shape of the forecast tail all matter. The project reports all three policies and the sensitivity frontier rather than hiding the naive result.

## 5. Service-level frontier

The model policy at different cycle-service targets:

| Cycle service | Fill rate | Avg. inventory | Total cost | Cash released vs. status quo | Cost savings vs. status quo |
|---:|---:|---:|---:|---:|---:|
| 90.0% | 86.0% | $129.2K | $89.0K | $73.9K | −$7.7K |
| 95.0% | 87.1% | $142.8K | $84.4K | $60.3K | −$3.0K |
| 97.5% | 88.1% | $155.1K | $80.4K | $48.0K | +$1.0K |
| **99.0%** | **89.0%** | **$170.2K** | **$77.8K** | **$32.9K** | **+$3.6K** |
| 99.5% | 89.6% | $180.4K | $76.3K | $22.7K | +$5.1K |

The 99% target is a **conservative planning choice**, not a mathematically unique optimum. A simple critical-ratio estimate with a 4-week overage window is about 97.8%; simulated cost continues to fall at 99.5% because the forecast tail is under-buffered, while cash release falls. The frontier makes the tradeoff explicit.

If the seller is cash-constrained, 97.5% is attractive: it still beats the status quo on cost and releases $48.0K. If the seller is service-constrained, 99.5% improves fill to 89.6% at a lower total cost but releases only $22.7K. The right point depends on the constraint, not on a universal “best” number.

## 6. Unit economics

The 40-SKU panel generates about **$3.11M of revenue over 106 weeks**, or roughly **$1.53M annualized**. The $32.9K average-inventory release is about **2.2% of annualized panel revenue**. This is a mechanical ratio, not a promise that a $10M seller would release $220K; scaling is not linear, and assortment, lead time, and demand variability differ.

The 12-week modeled cost saving is **$3.6K**. We do not annualize it as a headline because a 12-week validation path is not a full year, and the cost regime may change. A simple mechanical annualization would be about $15.7K, but it is not a forecast.

## 7. Assumptions that drive the result

| Assumption | Value | Sensitivity |
|---|---:|---|
| Lead time | 4 weeks | Longer lead time raises safety stock and forecast error |
| Gross margin | 40% | Lower margin reduces the cost of a stockout |
| Holding cost | 20%/yr | Higher holding cost favors the lower-inventory policy |
| Order cost | $50 | Higher order cost penalizes the model's more frequent orders |
| Lost-sales cost | Unit margin | Adding goodwill/ranking penalties favors higher fill |
| Initial inventory | 4-week mean × lead time | Neutral across policies, but affects early weeks |
| Demand | UCI UK retailer | Not China cross-border; structural differences matter |

The model's higher order count (556 vs. 323) is a real tradeoff. If a seller has MOQs or container-based ordering, the order cost is not $50; it is a lumpy constraint. That would change the policy, which is why the next version needs MOQ and multi-warehouse constraints.

## 8. Pilot design before any live rollout

**Stage 1 — shadow mode (8 weeks).**

- Run SilkRoad Lens alongside the current planner for 20–40 SKUs.
- Do not change purchase orders; log the model recommendation, the planner decision, and the reason for any override.
- Measure: WAPE, bias, 80% coverage, fill rate, inventory value, stockout units, expedite spend.

**Stage 2 — controlled pilot (8–12 weeks).**

- Split SKUs into matched treatment/control groups by volume, margin, and lead time.
- Use the model recommendation for the treatment group with a planner override.
- Pre-register success metrics: fill rate, average inventory, stockout cost, order cost, planner time.
- Guardrails: no increase in stockout cost above X%, no inventory increase above Y%, no SKU with a catastrophic stockout.

**Stage 3 — scale decision.**

- Scale only if the treatment group improves fill or inventory without a material cost regression.
- Re-fit the cost model with finance; replace assumptions with actual margin, holding, and order costs.
- Add promotion calendars, MOQs, multi-warehouse allocation, and supplier lead-time variability.

## 9. What would change the recommendation

- **Lead time > 8 weeks:** forecast error grows; the model may need a larger buffer or a supplier-risk overlay.
- **Gross margin < 20%:** stockouts are cheaper; the optimal service level falls.
- **Holding cost > 40%/yr:** inventory reduction becomes more valuable; the model policy looks stronger.
- **Order cost > $200:** the model's higher order frequency becomes a serious penalty; batching/MOQ logic is required.
- **>50% zero-demand weeks:** a global quantile model may lose to Croston/intermittent methods; segment the assortment.
- **Promotion-heavy demand:** without event features, the model will miss 11.11/Black Friday spikes; add a promotion layer before a pilot.

## 10. Limitations and honest claims

- The dataset is a UK online giftware retailer, not a Chinese cross-border seller.
- Demand is sales, not latent demand; stockouts censor the target.
- The cost model is an assumption, not a general ledger.
- The top-40 SKU selection is retrospective and uses full-period revenue.
- The simulation is single-echelon and ignores MOQs, containers, and multi-warehouse allocation.
- No live pilot, no audited savings, no causal claims about price or promotion.
- The model's 80% interval is slightly narrow (78.0% coverage), and the 99% tail is approximated, not guaranteed.

## 11. Reproduce

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.data.load --config configs/base.yaml --force
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m pytest -q
streamlit run src/silkroad_lens/app.py
```

Artifacts: `reports/forecast_metrics.csv`, `reports/inventory_metrics.csv`, `reports/inventory_sensitivity.csv`, `reports/sku_summary.csv`, `reports/latest_forecast.parquet`.

See [evaluation protocol](evaluation_protocol.md), [model card](model_card.md), and [data card](data_card.md) for definitions and caveats.
