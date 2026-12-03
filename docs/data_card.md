# Data Card — SilkRoad Lens

**Version:** 0.2  
**Last updated:** 2026-11-30  
**Owner:** SilkRoad Lens Project  
**Contact:** Open an issue in the repository

## 1. Dataset summary

| Item | Value |
|---|---|
| Primary source | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) |
| Original donor | Chen, D. (2012), UCI Machine Learning Repository |
| DOI | [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) |
| License | CC BY 4.0 |
| Raw file | `data/raw/online_retail_II.xlsx` (45.6 MB, two sheets) |
| Raw rows | 1,067,371 |
| Raw period | 2009-12-01 to 2011-12-09 |
| Business | UK-registered, non-store online giftware retailer; many wholesale customers |
| Unit of analysis | SKU × week |
| Target | Units sold per SKU per week (`demand`) |
| Panel used | 40 SKUs × 106 weeks (4,176 SKU-week rows; some SKUs enter or exit) |
| Panel period | 2009-11-30 to 2011-12-05 |
| Total demand in panel | 1,185,641 units |

**Important framing:** this is a **public UK retailer benchmark**, not a Chinese cross-border seller. It is used because the transactions are real, the licence is clear, and anyone can reproduce the pipeline. The decision logic transfers to cross-border inventory; the dollar results do not.

## 2. Why this dataset

- Real invoice-level transactions, not a synthetic toy.
- Two full years, enough for annual seasonality and a 36-week rolling-origin holdout.
- SKU-level demand, price, and cancellation flags support realistic cleaning.
- Public and citable, so a reviewer can rerun the pipeline.

The repository also includes a synthetic cross-border generator (`silkroad_lens.data.synthetic`) for smoke tests and offline demos. Synthetic results are never presented as evidence of real-world impact.

## 3. Schema

### Raw columns

| Column | Type | Use |
|---|---|---|
| `Invoice` | string | Invoice ID; cancellations start with `C` |
| `StockCode` | string | Product code |
| `Description` | string | Product description |
| `Quantity` | integer | Units; negative for returns |
| `InvoiceDate` | datetime | Transaction timestamp |
| `Price` | float | Unit price |
| `Customer ID` | float | Dropped; not used, not published |
| `Country` | string | Mostly United Kingdom; not used in v0.1 |

### Processed panel

| Column | Type | Definition |
|---|---|---|
| `sku` | string | Product code |
| `week` | date | Monday-starting week |
| `demand` | float | Sum of positive units in the week |
| `revenue` | float | Sum of `Quantity × Price` |
| `unit_price` | float | Median transaction price in the SKU-week; filled from the SKU median when there were no sales |
| `description` | string | Most frequent product description |
| `promo` | integer | 0 in the UCI panel; reserved for event data |
| `stockout` | integer | 0 in the UCI panel; the benchmark has no reliable stockout flag |
| `lead_time_weeks` | integer | 4 weeks, a planning assumption |
| `week_idx` | integer | Consecutive week index within SKU |

## 4. Cleaning pipeline

1. Read both sheets and concatenate.
2. Drop exact duplicate rows.
3. Keep `Quantity > 0` and `Price > 0`.
4. Exclude invoices whose ID starts with `C` (cancellations).
5. Keep product codes matching `^\d{5}[A-Z]?$`.
6. Drop missing descriptions and strip whitespace.
7. Bucket `InvoiceDate` into Monday-starting weeks (`W-SUN` periods).
8. Aggregate to SKU × week.
9. Select the top 40 SKUs by revenue with at least 80 weeks of history and at least 1,000 units of demand.
10. Reindex each SKU to a complete weekly calendar between its first and last observed week; fill missing demand with zero.

After cleaning: **1,002,005 transaction rows** and **11,176,189 units**. The weekly intermediate has **195,982 SKU-week rows** before the top-40 filter.

## 5. Known issues and biases

- **Partial weeks.** The first week (2009-11-30) contains only Dec 1–6, 2009; the last week (2011-12-05) contains only Dec 1–5, 2011. This can distort the first and last seasonal positions. The model uses calendar week features, so the effect is bounded but not zero.
- **No stockout flag.** Demand is sales, not latent demand. Stockouts censor demand and bias forecasts downward. The benchmark does not let us correct this; the synthetic generator includes stockouts so the pipeline can be tested.
- **No promotion calendar.** The UCI data has no reliable promotion or campaign flag. `promo` is zero in the real panel. This is a major limitation for cross-border planning, where 11.11 and Black Friday matter.
- **Wholesale mix.** Many customers are wholesalers, producing lumpy, large orders. This makes weekly demand intermittent and harder than a direct-to-consumer SKU.
- **Price is not causal.** Price is used as a static SKU attribute, not as a demand elasticity estimate. Do not read a price coefficient as causal.
- **Survivorship.** The top-40 selection uses full-period revenue. That is a retrospective benchmark choice, not a live assortment decision. It also means the evaluation is not a perfectly realistic "select SKUs at the cutoff" experiment.
- **Geography.** The retailer is UK-based. There is no China-specific tariff, freight, or platform signal in v0.1.
- **No customer-level data.** Customer ID is dropped. The project does not model acquisition, churn, or customer lifetime value.

## 6. Privacy and ethics

- The raw data contains customer IDs; they are dropped during cleaning and are not committed.
- No personally identifiable information is published.
- The dataset is public and licensed CC BY 4.0. Attribution is included in the README and this card.
- Do not use this project to make automated purchasing decisions without human review. Do not present simulated savings as audited financial results.

## 7. Reproduction

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.data.load --config configs/base.yaml --force
python -m silkroad_lens.pipeline --config configs/base.yaml
```

The raw workbook is not committed. Download it from UCI and place it at `data/raw/online_retail_II.xlsx`, or run the synthetic smoke test:

```powershell
python -m silkroad_lens.pipeline --config configs/base.yaml --synthetic
```

## 8. Citation

```bibtex
@misc{chen2012onlineretailii,
  author       = {Chen, Daqing},
  title        = {Online Retail II},
  year         = {2012},
  publisher    = {UCI Machine Learning Repository},
  doi          = {10.24432/C5CG6D},
  url          = {https://archive.ics.uci.edu/dataset/502/online+retail+ii}
}
```

## 9. Change log

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-11-30 | Initial card; UCI panel, cleaning rules, leakage fix for weekly prices |
