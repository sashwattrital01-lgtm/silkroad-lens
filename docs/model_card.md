# Model Card - Quantile GBM (SilkRoad Lens v0.2)

## 1. Model overview

| Item | Detail |
|---|---|
| Name | Quantile GBM |
| Model version | 0.1.0 (unchanged by the v0.2 product release) |
| Type | Global gradient-boosted regression trees, one model per quantile |
| Implementation | `sklearn.ensemble.HistGradientBoostingRegressor(loss="quantile")` |
| Quantiles | P10, P50, P90 |
| Horizon | 12 weeks, recursive |
| Training unit | SKU × week |
| Target | Weekly units sold |
| Output | Median forecast + 80% prediction interval |
| Calibration | Split conformal on the last 12 training weeks |
| Owner | SilkRoad Lens Project |
| Last updated | 2026-11-30 |

**Labeling note:** this is **not LightGBM**. It is scikit-learn's histogram gradient boosting. The repository uses the label “Quantile GBM” everywhere to avoid a false claim.

## 2. Intended use

- Decision support for weekly SKU-level inventory planning.
- Comparing a probabilistic forecast against simple baselines on a public benchmark.
- Demonstrating an end-to-end analytics product: data → forecast → order → cash impact → cockpit.
- Teaching and portfolio review.

## 3. Out-of-scope use

- Automated purchasing without a human planner.
- Financial advice, valuation, or audited savings claims.
- Demand planning for a live SKU with no history.
- Causal inference about price, promotions, or tariffs.
- Markets or assortments structurally different from the training panel.
- Safety-critical inventory (medical, hazardous, regulated).

## 4. Training data

| Item | Detail |
|---|---|
| Source | UCI Online Retail II (CC BY 4.0) |
| Panel | 40 top-revenue SKUs, 106 weeks, 4,176 SKU-week rows |
| Period | 2009-11-30 to 2011-12-05 |
| Target | Units sold per week |
| Features | Lags 1/2/4/8/13/26/52; rolling mean/std 4/8/13; week sin/cos; month; quarter; price; lead time; SKU mean/std/CV/trend; promo placeholder |
| Excluded | Customer ID, country, invoice ID, raw description text |

The model is trained on the training window for each rolling-origin fold. Static SKU statistics and price inputs are computed only from that window. See the [data card](data_card.md) and [evaluation protocol](evaluation_protocol.md).

## 5. Architecture and hyperparameters

```text
Panel (SKU × week)
  → leakage-safe feature frame
  → 3 × HistGradientBoostingRegressor(loss="quantile", quantile=q)
  → sort quantiles / clip at zero
  → split-conformal 80% adjustment
  → recursive 12-week forecast
```

| Hyperparameter | Value |
|---|---:|
| `max_iter` | 250 |
| `learning_rate` | 0.05 |
| `max_leaf_nodes` | 31 |
| `min_samples_leaf` | 20 |
| `l2_regularization` | 0.1 |
| `early_stopping` | False |
| `random_state` | 42 |
| Calibration weeks | 12 |

## 6. Evaluation

Rolling-origin backtest: 3 folds × 12 weeks, 40 SKUs, 1,440 SKU-week predictions per model. No random split.

### Point and interval metrics

<!-- RESULTS_TABLE_START -->
| Model | WAPE ↓ | MASE ↓ | Bias | Pinball 80 ↓ | Coverage 80 |
|---|---:|---:|---:|---:|---:|
| **Quantile GBM** | **54.7%** | **0.99** | **−2.2%** | **40.02** | **78.0%** |
| Moving average | 58.0% | 1.12 | −13.5% | 45.33 | 71.5% |
| Drift | 70.0% | 1.35 | −15.0% | 49.78 | 81.6% |
| Seasonal naive | 72.1% | 1.28 | +16.1% | 52.65 | 74.7% |
<!-- RESULTS_TABLE_END -->

**Interpretation**

- The Quantile GBM has the lowest WAPE and MASE. It cuts WAPE by **24.1%** relative to seasonal naive.
- The 80% interval covers **78.0%** of actuals, close to the 80% target. It is slightly narrow but not wildly overconfident.
- Seasonal naive has a **+16.1% positive bias**. That bias acts as an accidental safety stock in inventory simulations, which is why a “worse” forecast can sometimes produce a lower-cost policy. This is discussed in the [business case](business_case.md).

### Inventory simulation

At the 99% cycle-service operating point, 4-week lead time, 40% gross margin, 20% annual holding cost, $50 order cost:

<!-- INVENTORY_TABLE_START -->
| Policy | Fill rate | Avg. inventory | Stockout cost | Total cost | Cash released |
|---|---:|---:|---:|---:|---:|
| Status quo: seasonal naive + cover | 86.3% | $203.1K | $55.9K | $81.4K | — |
| Naive forecast + 99% newsvendor | 92.2% | $251.3K | $32.1K | $66.5K | −$48.2K |
| **SilkRoad Lens: quantile + 99% newsvendor** | **89.0%** | **$170.2K** | **$42.1K** | **$77.8K** | **$32.9K** |
<!-- INVENTORY_TABLE_END -->

The model policy improves fill rate by **2.7 percentage points**, releases **$32.9K** of average inventory, and reduces modeled total cost by **$3.6K** versus the status quo. The naive forecast with a 99% buffer has a lower total cost but ties up **$81.2K more inventory** than the model policy.

## 7. Calibration and uncertainty

- Quantile predictions are sorted, so P10 ≤ P50 ≤ P90 after prediction.
- A split-conformal adjustment is learned on the last 12 weeks of each training window for the 80% interval.
- The inventory layer does **not** treat P90 as a 99% upper bound. It approximates a weekly sigma from the P10/P90 interval and aggregates lead-time variance under a normal approximation. This is a modeling assumption, not a distribution-free guarantee.
- Tail calibration at 95–99% is the main technical weakness. A next version should use empirical residual bootstrapping or a direct P99 quantile model.

## 8. Limitations and failure modes

| Limitation | Consequence | Mitigation |
|---|---|---|
| Public UK retailer data | Dollar results do not transfer to China cross-border | Label benchmark; re-fit on seller data before a pilot |
| No promotion calendar | Underestimates 11.11 / Black Friday spikes | Add event features; scenario planning |
| Sales are censored by stockouts | Downward demand bias | Collect lost-sales/stockout logs; use censored-demand model |
| Lumpy wholesale demand | High WAPE on intermittent SKUs | Intermittent-demand model; SKU segmentation |
| Normal lead-time approximation | Tail risk may be understated | Empirical bootstrap; stress tests |
| Single-echelon | Ignores warehouses, MOQs, containers | Add allocation and constraints |
| 40-SKU panel | Not a full assortment | Scale test on 1,000+ SKUs |
| Cost assumptions | Savings are modeled, not audited | Finance review; sensitivity analysis |

## 9. Fairness, privacy, and ethics

- No personally identifiable information is used or published.
- Customer IDs in the raw data are dropped.
- The model does not make decisions about people; it forecasts product demand.
- The project does not claim causal effects or audited financial savings.
- A human planner must review order recommendations, especially for high-capital or long-lead-time SKUs.

## 10. Monitoring plan (before a live pilot)

- **Accuracy:** weekly WAPE, MASE, and bias by SKU and category.
- **Calibration:** 80% coverage; tail coverage at 90/95/99% where data allows.
- **Decision quality:** fill rate, inventory value, stockout units, expedite spend.
- **Drift:** feature distributions, demand level, price, lead time, promotion frequency.
- **Alerts:** coverage <70% for two consecutive weeks, WAPE > baseline for a category, or a structural break in lead time.
- **Override logging:** planner overrides and reasons, so the model can learn from them.

## 11. Citation

If you use this model, cite the repository and the underlying dataset:

```bibtex
@misc{chen2012onlineretailii,
  author = {Chen, Daqing},
  title  = {Online Retail II},
  year   = {2012},
  doi    = {10.24432/C5CG6D},
  url    = {https://archive.ics.uci.edu/dataset/502/online+retail+ii}
}
```

## 12. Change log

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-11-30 | Initial model card; 3-fold backtest, conformal interval, inventory simulation |
