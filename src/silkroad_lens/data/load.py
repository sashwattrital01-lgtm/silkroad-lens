"""Load and clean the public Online Retail II benchmark into a weekly SKU panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..config import Config
from .synthetic import generate_synthetic_panel
from .validate import validate_panel

PRODUCT_CODE_PATTERN = r"^\d{5}[A-Z]?$"


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read all sheets from the UCI Online Retail II workbook."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")
    workbook = pd.ExcelFile(path)
    frames = [pd.read_excel(workbook, sheet_name=sheet) for sheet in workbook.sheet_names]
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep positive product sales and add a weekly bucket."""
    required = {"Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Transactions are missing columns: {sorted(missing)}")

    out = df.copy()
    out["Invoice"] = out["Invoice"].astype(str)
    out["StockCode"] = out["StockCode"].astype(str).str.strip().str.upper()
    out = out[(out["Quantity"] > 0) & (out["Price"] > 0)]
    out = out[~out["Invoice"].str.upper().str.startswith("C")]
    out = out[out["StockCode"].str.match(PRODUCT_CODE_PATTERN, na=False)]
    out = out.dropna(subset=["Description"])
    out["Description"] = out["Description"].astype(str).str.strip()
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"])
    # W-SUN periods start on Monday, matching the weekly date_range used below.
    out["week"] = out["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    out["revenue"] = out["Quantity"] * out["Price"]
    return out


def build_weekly_panel(
    transactions: pd.DataFrame,
    top_n: int = 40,
    min_weeks: int = 80,
    min_total_demand: int = 1000,
    lead_time_weeks: int = 4,
) -> pd.DataFrame:
    """Aggregate transactions to a complete weekly panel for the top SKUs."""
    weekly = (
        transactions.groupby(["StockCode", "week"], as_index=False)
        .agg(
            demand=("Quantity", "sum"),
            revenue=("revenue", "sum"),
            unit_price=("Price", "median"),
        )
        .sort_values(["StockCode", "week"])
    )

    descriptions = (
        transactions.groupby(["StockCode", "Description"]).size().reset_index(name="n")
        .sort_values(["StockCode", "n"], ascending=[True, False])
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
    )

    stats = weekly.groupby("StockCode").agg(
        total_demand=("demand", "sum"),
        total_revenue=("revenue", "sum"),
        weeks=("week", "nunique"),
        first_week=("week", "min"),
        last_week=("week", "max"),
    )
    stats["description"] = descriptions.reindex(stats.index).fillna("")

    eligible = stats[
        (stats["weeks"] >= min_weeks) & (stats["total_demand"] >= min_total_demand)
    ].sort_values("total_revenue", ascending=False)
    eligible = eligible.head(top_n)

    if eligible.empty:
        raise ValueError("No SKUs passed the history and demand filters")

    selected = weekly[weekly["StockCode"].isin(eligible.index)]
    all_weeks = pd.date_range(weekly["week"].min(), weekly["week"].max(), freq="W-MON")
    frames = []

    for sku, group in selected.groupby("StockCode", sort=False):
        first_week = group["week"].min()
        last_week = group["week"].max()
        price_median = group["unit_price"].dropna().median()
        if pd.isna(price_median) or price_median <= 0:
            row = eligible.loc[sku]
            price_median = float(row["total_revenue"] / max(row["total_demand"], 1))

        complete = (
            group.set_index("week")
            .reindex(all_weeks)
            .rename_axis("week")
            .reset_index()
        )
        complete["StockCode"] = sku
        complete["demand"] = complete["demand"].fillna(0.0)
        complete["revenue"] = complete["revenue"].fillna(0.0)
        # Keep observed weekly prices; only fill SKU-weeks with no sales from
        # the SKU's observed median. Using a full-history median here would
        # leak future price information into the features.
        complete["unit_price"] = complete["unit_price"].fillna(float(price_median))
        complete["description"] = str(eligible.loc[sku, "description"])
        complete["lead_time_weeks"] = int(lead_time_weeks)
        complete["promo"] = 0
        complete["stockout"] = 0
        complete = complete[
            (complete["week"] >= first_week) & (complete["week"] <= last_week)
        ].copy()
        frames.append(complete)

    panel = pd.concat(frames, ignore_index=True).rename(columns={"StockCode": "sku"})
    panel = panel[
        [
            "sku",
            "week",
            "demand",
            "revenue",
            "unit_price",
            "description",
            "promo",
            "stockout",
            "lead_time_weeks",
        ]
    ].sort_values(["sku", "week"])
    panel = panel.reset_index(drop=True)
    panel["week_idx"] = panel.groupby("sku").cumcount()
    return panel


def save_panel(panel: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(path, index=False)


def load_panel(path: str | Path) -> pd.DataFrame:
    panel = pd.read_parquet(path)
    panel["week"] = pd.to_datetime(panel["week"])
    return panel


def load_or_build_panel(config: Config, force: bool = False) -> tuple[pd.DataFrame, str]:
    """Load a cached panel, build it from raw data, or generate synthetic data."""
    if config.data.synthetic:
        panel = generate_synthetic_panel(
            n_skus=config.data.synthetic_skus,
            n_weeks=config.data.synthetic_weeks,
        )
        validate_panel(panel)
        save_panel(panel, config.processed_data_path)
        return panel, "synthetic"

    if config.processed_data_path.exists() and not force:
        panel = load_panel(config.processed_data_path)
        validate_panel(panel)
        source = (
            "UCI Online Retail II (cached panel)"
            if config.raw_data_path.exists()
            else "cached weekly panel"
        )
        return panel, source

    if config.raw_data_path.exists():
        raw = read_raw(config.raw_data_path)
        cleaned = clean_transactions(raw)
        panel = build_weekly_panel(
            cleaned,
            top_n=config.data.top_n_skus,
            min_weeks=config.data.min_history_weeks,
            min_total_demand=config.data.min_total_demand,
            lead_time_weeks=config.inventory.lead_time_weeks,
        )
        source = "UCI Online Retail II"
    else:
        print(
            "Raw data not found; generating the synthetic cross-border panel instead.\n"
            "Run with --synthetic to make this explicit."
        )
        panel = generate_synthetic_panel(
            n_skus=config.data.synthetic_skus,
            n_weeks=config.data.synthetic_weeks,
        )
        source = "synthetic"

    validate_panel(panel)
    save_panel(panel, config.processed_data_path)
    return panel, source


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the weekly SKU demand panel.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--force", action="store_true", help="Rebuild the processed panel")
    args = parser.parse_args()

    config = Config.load(args.config)
    config.ensure_directories()
    panel, source = load_or_build_panel(config, force=args.force)
    print(f"Source: {source}")
    print(f"Panel: {panel['sku'].nunique()} SKUs x {panel['week'].nunique()} weeks")
    print(f"Date range: {panel['week'].min().date()} to {panel['week'].max().date()}")
    print(f"Saved: {config.processed_data_path}")


if __name__ == "__main__":
    main()
