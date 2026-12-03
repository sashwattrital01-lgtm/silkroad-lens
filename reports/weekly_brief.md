# SilkRoad Lens · Weekly Planning Brief

**Data through:** 2011-12-05 · **Run:** 2026-12-01T21:31:35 · **Source:** UCI Online Retail II (cached panel)
**Scope:** 40 SKUs · 106 weeks of history · 12-week planning horizon · 3-fold backtest

> Decision support only. Forecast metrics are measured out of sample; inventory dollars are simulated under the assumptions in `docs/evaluation_protocol.md`.

## 1 · This week at a glance

At the **99.0% cycle-service target**, the proposed policy is modeled to fill **89.0%** of demand while holding **$170.2K** of average inventory. Versus the status quo (86.3% fill, $203.1K inventory), that is **+2.7 pp** fill and **$32.9K** of working capital released over the 12-week simulation.

The forecast behind the policy cut WAPE to **54.7%** from **72.1%** for seasonal naive (**24.1% lower**) across 1,440 out-of-sample SKU-weeks.

## 2 · Forecast evidence

| Model | WAPE ↓ | MASE ↓ | Bias | 80% coverage |
|---|---:|---:|---:|---:|
| **Quantile GBM** | 54.7% | 0.99 | -2.2% | 78.0% |
| Moving average | 58.0% | 1.12 | -13.5% | 71.5% |
| Drift | 70.0% | 1.35 | -15.0% | 81.6% |
| Seasonal naive | 72.1% | 1.28 | +16.1% | 74.7% |

## 3 · Inventory decision at the operating point

| Policy | Fill | Avg. inventory | Stockout | Ordering | Total cost | Cash release |
|---|---:|---:|---:|---:|---:|---:|
| Status quo: seasonal naive + cover | 86.3% | $203.1K | $55.9K | $16.1K | $81.4K | — |
| Naive forecast + 99% newsvendor | 92.2% | $251.3K | $32.1K | $22.8K | $66.5K | -$48.2K |
| **SilkRoad Lens: quantile forecast + 99% newsvendor** | 89.0% | $170.2K | $42.1K | $27.8K | $77.8K | +$32.9K |

**Read this honestly.** The naive forecast with a 99.0% buffer has a lower modeled total cost ($66.5K) because its +16.1% positive bias acts as free safety stock. It also ties up **$81.2K more inventory** than the proposed policy. The operating point is a working-capital decision, not a pure forecast contest.

## 4 · Planner actions

Top five SKUs by capital at the reorder target:

| SKU | Item | 12-wk forecast | Target stock | Order to target | Capital at target | Flag |
|---|---|---:|---:|---:|---:|---|
| 22423 | REGENCY CAKESTAND 3 TIER | 1,506 | 1,018 | 579 | $7.8K | high capital |
| 22086 | PAPER CHAIN KIT 50'S CHRISTMAS | 3,059 | 3,399 | 1,963 | $6.0K | high volatility; high capital |
| 79321 | CHILLI LIGHTS | 1,436 | 1,753 | 1,110 | $5.2K | high volatility; high capital |
| 85123A | WHITE HANGING HEART T-LIGHT HOLDER | 4,646 | 2,924 | 1,685 | $5.2K | high capital |
| 21137 | BLACK RECORD COVER FRAME | 1,209 | 1,808 | 1,300 | $4.1K | high volatility; high capital |

`Order to target` is the steady-state replenishment quantity, not a released purchase order. A planner must confirm supplier MOQs, container fill, and cash constraints.

## 5 · Risks and caveats

- **Interval calibration.** Empirical 80% coverage is 78.0% (-2.0 pp vs target). The 99.0% buffer uses a normal approximation; empirical residual bootstrapping is the next fix.
- **Ordering cost.** The model policy places 556 orders versus 323 for the status quo, adding $11.7K of ordering cost. MOQs and container batching would change the policy.
- **Benchmark, not a China pilot.** The data is a UK giftware retailer. The decision logic transfers to cross-border inventory; the dollar results do not.
- **Promotion blindness.** The public benchmark has no reliable promotion calendar. 11.11, Black Friday, and Chinese New Year must be added before trusting the tail.
- **Static economics.** Lead time is 4 weeks, gross margin 40%, holding cost 20%/year, and order cost $50. Re-run the sensitivity if finance disagrees with any input.

## 6 · Reproduce

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.pipeline --config configs/base.yaml
python -m silkroad_lens.reporting --config configs/base.yaml
```

Generated deterministically from `reports/*.csv` and `reports/run_metadata.json`. No number in this brief is written by hand.
