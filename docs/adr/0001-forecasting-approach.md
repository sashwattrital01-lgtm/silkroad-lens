# ADR 0001 — Use a global quantile gradient-boosting model, not per-SKU LightGBM

- **Status:** Accepted for v0.1
- **Date:** 2026-11-30
- **Deciders:** SilkRoad Lens Project
- **Related:** `docs/model_card.md`, `docs/evaluation_protocol.md`

## Context

SilkRoad Lens needs a 12-week probabilistic SKU forecast that can be converted into an inventory decision. The project has:

- 40 SKUs and 106 weekly observations in the public benchmark.
- A Windows development environment with Python 3.15 and no native LightGBM install.
- A portfolio deadline measured in weeks, not a research budget.
- A requirement that a reviewer can clone the repo and reproduce the result.

The forecast must support P10/P50/P90 intervals, handle SKU-level heterogeneity, and beat seasonal naive out of sample. A single global model is attractive because many SKUs have short or intermittent histories, and pooling can borrow strength across them.

## Options considered

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| Seasonal naive / ETS per SKU | Transparent, fast, strong seasonal baseline | No cross-SKU learning; intervals are parametric; weak on intermittent demand | Keep as baselines |
| LightGBM quantile per SKU | Strong tabular performance, native quantile loss | 40 small models; native dependency; harder to reproduce on this machine | Rejected for v0.1 |
| LightGBM quantile global | Strong performance, native categorical support | Extra dependency; not installed locally; label risk if not actually used | Not used |
| scikit-learn `HistGradientBoostingRegressor` global | Quantile loss, no extra dependency, fast, reproducible, handles NaN | Fewer tuning knobs; no native categorical features; less industry flash | **Selected** |
| Prophet / deep learning | Good demos, automatic seasonality | Overkill for 40×106; harder to test; weaker tabular baselines; slow CI | Rejected |
| Per-SKU linear regression | Interpretable | Poor nonlinearity/interaction capture; 106 rows per SKU | Rejected |

## Decision

Use **one global `HistGradientBoostingRegressor` per quantile** (P10, P50, P90) with:

- Lagged demand: 1, 2, 4, 8, 13, 26, 52 weeks.
- Rolling mean and standard deviation: 4, 8, 13 weeks.
- Calendar features (week-of-year sin/cos, month, quarter).
- Static SKU statistics computed only on the training window.
- Price, lead time, and a promotion placeholder.
- A split-conformal adjustment on the last 12 training weeks for the 80% interval.
- Recursive multi-step prediction, feeding the median back as history.

The model is labeled **Quantile GBM** everywhere. It is not LightGBM, and the repository does not claim otherwise.

## Why this is defensible

1. **It is the right complexity for the data.** Forty SKUs × 106 weeks is not a deep-learning problem. A global tree ensemble with engineered lags is a strong, standard tabular baseline.
2. **It is reproducible.** `scikit-learn` is already a dependency; no native build or GPU is required. CI can run the full smoke test.
3. **It supports the decision.** Quantile loss gives an asymmetric distribution, and conformal calibration gives an honest 80% interval. The inventory layer needs both.
4. **It is easy to replace.** The `GlobalForecaster` interface is narrow (`fit`, `predict`, `predict_panel`). A LightGBM or temporal-fusion model can be swapped in without changing the inventory or app layers.
5. **It keeps the baseline honest.** Seasonal naive, moving average, and drift are evaluated on the same folds. If the GBM did not beat them, the README would say so.

## Consequences

- **Positive:** fast pipeline, no native dependency, clear labels, reproducible CI, easy to explain in an interview.
- **Negative:** no native categorical handling; less tuning surface than LightGBM; may underperform on very large SKU catalogs.
- **Risk:** quantile GBM can be overconfident in the tails. The 80% coverage is monitored, and the inventory layer uses a service-level buffer rather than trusting the median alone.
- **Follow-up:** benchmark against LightGBM and a temporal-fusion transformer on a larger panel; keep the current model as the reproducible baseline.

## Revisit triggers

Revisit this decision if:

- The SKU panel grows beyond ~2,000 SKUs or 300 weeks.
- Quantile coverage falls below 70% on two consecutive backtests.
- A live pilot shows the inventory cost is dominated by forecast tail error rather than point error.
- A GPU/LightGBM environment becomes standard for the deployment target.
