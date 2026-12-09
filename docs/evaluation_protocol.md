# Evaluation Protocol — SilkRoad Lens

**Purpose:** make every headline number reproducible, comparable to a baseline, and honest about what is measured versus assumed.

## 1. Evaluation questions

1. Does the quantile model beat simple baselines on **out-of-sample point accuracy**?
2. Are its **P10/P90 intervals** calibrated, or just narrow?
3. Does better forecasting improve the **inventory decision** after lead time and costs?
4. How sensitive is that decision to the **service-level target** and cost assumptions?
5. Where does the model fail, and what would we do before a live pilot?

## 2. Time-series split

No random train/test split is used. The panel is split with a **rolling origin**:

```text
fold 0: train [start, max - 36w]   validate (max - 36w, max - 24w]
fold 1: train [start, max - 24w]   validate (max - 24w, max - 12w]
fold 2: train [start, max - 12w]   validate (max - 12w, max]
```

- Horizon: **12 weeks** per fold.
- Folds: **3**.
- Total out-of-sample coverage: the last **36 weeks**.
- Cutoffs are derived from `panel["week"].max()`; they are not hard-coded dates.
- Every model sees exactly the same cutoffs and validation rows.

The final production forecast is fitted on **all visible history** and predicts the next 12 weeks. It is *not* used in the backtest metrics.

## 3. Leakage controls

| Risk | Control |
|---|---|
| Future demand in lag features | `lag_k` is `groupby(sku).shift(k)`; rolling features use `.shift(1)` before rolling |
| Future SKU statistics | `compute_sku_stats` is fitted on the training window only |
| Future prices | Weekly prices are preserved; cost inputs use pre-cutoff medians |
| Future promotion flags | `promo` is treated as known at forecast time; UCI has none, so it is zero |
| Target leakage in features | The target `demand` is never used unshifted |
| Conformal calibration leakage | The last 12 training weeks are held out inside each fold |
| Inventory look-ahead | Initial inventory uses pre-cutoff demand; simulation demand is only used to score the policy |
| SKU selection | Top-40 selection uses full-period revenue; this is a known retrospective benchmark choice, documented in the data card |

The test suite includes a direct leakage test: changing future demand must not change past feature rows.

## 4. Models compared

| Model | Role |
|---|---|
| Seasonal naive (lag 52) | Hard-to-beat seasonal baseline |
| Moving average (4 weeks) | Smooth, low-variance baseline |
| Drift | Trend baseline |
| Quantile gradient boosting (P10/P50/P90) | Proposed model |
| Split-conformal adjustment | Calibrates the 80% interval |

The proposed model is a single **global** model across SKUs, not 40 separate models. It uses lagged demand, rolling mean/volatility, calendar features, price, lead time, and static SKU statistics. Quantile predictions are sorted to prevent crossing.

## 5. Metrics

Let \(y_t\) be actual demand and \(\hat{y}_t\) the forecast.

### WAPE

\[
\mathrm{WAPE} = \frac{\sum_t |y_t - \hat{y}_t|}{\sum_t |y_t|}
\]

Lower is better. WAPE weights high-volume SKUs more heavily, which matches inventory exposure.

### MASE

\[
\mathrm{MASE} = \frac{\mathrm{MAE}}{\frac{1}{T-52}\sum_t |y_t - y_{t-52}|}
\]

The denominator is computed on the training history for each SKU, using the seasonal naive error. This makes the metric scale-free.

### Bias

\[
\mathrm{Bias} = \frac{\sum_t (\hat{y}_t - y_t)}{\sum_t y_t}
\]

Positive means over-forecasting. Bias matters for inventory even when WAPE is good.

### Pinball loss (80% interval)

\[
L_q(y, \hat{y}) = \max(q(y-\hat{y}), (q-1)(y-\hat{y}))
\]

The reported `pinball_80` is \(0.5 \times (L_{0.1} + L_{0.9})\), the average of the two quantile losses / 2. Lower is better.

### Interval coverage

\[
\mathrm{Coverage}_{80} = \frac{1}{T}\sum_t \mathbf{1}[\hat{y}_{0.1,t} \le y_t \le \hat{y}_{0.9,t}]
\]

Target: 80%. A model can have low pinball loss and poor coverage; both are reported.

## 6. Inventory evaluation

For each fold × SKU, the 12-week validation path is replayed under three policies:

1. **Status quo:** seasonal-naive forecast + lead-time cover, no explicit safety stock.
2. **Naive forecast + newsvendor:** seasonal-naive mean and interval with a service-level buffer.
3. **SilkRoad Lens:** quantile-GBM mean and interval with the same service-level buffer.

### Cost assumptions

| Assumption | Value | Rationale |
|---|---:|---|
| Lead time | 4 weeks | Cross-border ocean/air planning assumption |
| Review period | 1 week | Weekly planner cadence |
| Gross margin | 40% | Typical giftware/accessory planning assumption |
| Holding cost | 20% of unit cost per year | Capital, storage, insurance, obsolescence proxy |
| Order cost | $50 per order | Admin/transport fixed-cost proxy |
| Lost-sales cost | Unit margin | Conservative: no goodwill or marketplace-ranking penalty |
| Initial inventory | Mean of last 4 pre-cutoff weeks × lead time | Neutral starting position across policies |
| Service level | 99% cycle service | Critical-ratio operating point; sensitivity reported |

Unit cost is \(price \times (1 - gross margin)\). Holding cost per unit-week is \(unit cost \times 0.20 / 52\). Stockout cost is lost units × unit margin. Revenue is not counted as a cost saving; only the cost components above are compared.

### Outputs

- Fill rate = units sold / units demanded.
- Average inventory value.
- Stockout, holding, and order costs.
- Total relevant cost.
- Cash released vs. the status quo.
- Cost savings vs. the status quo.

These are **simulated** dollars under the assumptions above, not audited savings.

## 7. Service-level sensitivity

The pipeline reruns the inventory comparison at:

```text
90.0%, 95.0%, 97.5%, 99.0%, 99.5%
```

The output is `reports/inventory_sensitivity.csv`. The README reports the frontier rather than a single cherry-picked point. The 99% default is a **conservative planning choice**, not a claim of unique optimality. A simple critical-ratio estimate with a 4-week overage window is about 97.8%; the simulated total cost continues to fall at 99.5% because the forecast tail is under-buffered, while cash release falls. The frontier makes that tradeoff explicit.

## 8. Robustness checks

- **Baseline comparison:** the proposed model must beat seasonal naive on WAPE and MASE, not just one metric.
- **Interval check:** coverage should be near 80%; if it is far below, the model is overconfident.
- **Cost check:** a forecast win is not a business win. The inventory simulation must show a defensible tradeoff.
- **Sensitivity:** results should not reverse at adjacent service levels without an explanation.
- **Error analysis:** worst SKUs are inspected for intermittency, promotions, and structural breaks.
- **Synthetic smoke test:** a 4-SKU, 62-week pipeline runs in CI to catch integration bugs without the 45 MB workbook.

## 9. What this protocol does not establish

- It does not establish causality between price, promotions, and demand.
- It does not prove the same lift on a Chinese cross-border seller.
- The historical replay uses a single warehouse and omits minimum orders, container constraints and tariffs. The separate purchase plan applies SKU-level minimum orders.
- It does not include a live A/B test or a planner-in-the-loop pilot.
- It does not audit the cost assumptions against a company's general ledger.

Those are the next experiments, not claims in the README.

## 10. Reproduce

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.data.load --config configs/base.yaml --force
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m pytest -q
```

Artifacts land in `reports/`. The dashboard reads those artifacts. The corridor view replays the stored forecasts under the selected settings.


## 11. Corridor stress test

The scenario sweeps zero to four extra transit weeks and keeps the historical demand and precomputed forecasts fixed. Each 12-week evaluation window begins with the same stock for every policy, estimated from the last four training weeks and the original lead time. The initial pipeline is empty. Every order placed in a replay faces the same extra delay regardless of the policy. The updated plan uses that delay to size its reorder point and target from the first week.

During a replay, orders can be placed through the last week and are charged at placement. For protection periods beyond the forecast horizon, carry forward the final forecast and interval width. Stockout, ordering and on-hand holding costs are accumulated over the evaluation windows. The invested stock measure sums on-hand and in-transit stock at assumed unit costs, then averages the end-of-week portfolio values over the three replay windows. Modelled costs exclude freight surcharges and financing charges on in-transit stock.

The planner chooses the lowest-cost tested policy subject to achieving the requested fill rate in every replay window. Average committed stock breaks cost ties. The safety-stock setting controls the buffer and is distinct from realized fill. A feasible policy on this small historical benchmark needs further evaluation on a seller's actual demand, shipments and service requirements.

The source demand is from a UK retailer. The China–Europe shipping delay is an input inspired by historical rerouting and serves as a stress scenario. Extra transit weeks are sensitivity settings. [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · [Historical Asia–Europe rerouting evidence](https://www.wto.org/english/res_e/booksp_e/stat_10oct24_e.pdf#page=14)

Run `python -m silkroad_lens.optimization.corridor` from the root after installation to reproduce `reports/corridor_sensitivity.csv`. The snapshot uses the configured 99% safety-stock setting for all reported delays. The dashboard lets you vary that setting and download the selected comparison.

## 12. Budget-constrained purchase plan

The planner covers the supplier lead time plus one review week. It sums the weekly medians for expected demand, estimates weekly dispersion from the P10–P90 interval and combines the dispersions under an independence assumption. A normal-tail multiplier sets safety stock. The purchase target rounds the result up to whole units. This service setting is an input to the buffer and can differ from achieved fill.

Inventory position equals on-hand units plus inbound units due by the new receipt minus backorders. The planner compares this position with median demand before the new receipt to estimate a timing gap. It uses aggregate inbound units and cannot distinguish their arrival sequence within that window.

The integer program buys in packs, applies the supplier minimum for any ordered SKU and caps total spend at the cash budget in hundredths of a currency unit. It maximizes units of target gap covered, weighted by estimated margin per SKU. Extra units needed to satisfy a pack or minimum do not add objective value. A second solve minimizes spending while preserving the optimal coverage value. The UI shows remaining target gaps and excess units separately.

The worked example assumes starting stock equal to 70% of median demand at the original lead time, no inbound or backorders, 12-unit packs and a 24-unit minimum. Example unit costs use the benchmark margin assumption. The solve excludes freight, tariffs, fixed order fees, warehouse capacity and order date calendars. Use the separate corridor replay to study historical fill and cost. The single-period purchase plan estimates target coverage for the supplied snapshot. [Worked output](../reports/purchase_plan_demo.csv)
