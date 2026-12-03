# Data

This folder holds the data layer for SilkRoad Lens.

```text
data/
├── raw/          # original UCI workbook (git-ignored, 45.6 MB)
└── processed/    # weekly SKU panel used by the app and reports
```

## Raw data

Download [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place the extracted workbook at:

```text
data/raw/online_retail_II.xlsx
```

The file is **not committed** because it is 45.6 MB and should be obtained from the source. Licence: CC BY 4.0.

## Processed data

`data/processed/weekly_demand.parquet` is committed so the demo app and reports can run without re-reading Excel. It contains 40 SKUs × 106 weeks of weekly demand, price, and planning attributes. Rebuild it with:

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.data.load --config configs/base.yaml --force
```

## Synthetic fallback

If the raw workbook is missing, the pipeline can generate a synthetic cross-border panel:

```powershell
$env:PYTHONPATH='src'
python -m silkroad_lens.pipeline --config configs/base.yaml --synthetic
```

Synthetic results are for smoke testing and demos only. They are not evidence of real-world impact.

See [`docs/data_card.md`](../docs/data_card.md) for provenance, schema, cleaning rules, and known biases.
