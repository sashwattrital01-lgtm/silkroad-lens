"""Panel validation."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = {
    "sku",
    "week",
    "demand",
    "unit_price",
    "lead_time_weeks",
}


def validate_panel(panel: pd.DataFrame, min_weeks: int = 1) -> None:
    """Raise a ValueError if the panel violates core assumptions."""
    missing = REQUIRED_COLUMNS - set(panel.columns)
    if missing:
        raise ValueError(f"Panel is missing required columns: {sorted(missing)}")
    if panel.empty:
        raise ValueError("Panel is empty")
    if panel["sku"].isna().any() or panel["week"].isna().any():
        raise ValueError("Panel contains missing SKU or week values")
    if (panel["demand"] < 0).any():
        raise ValueError("Panel contains negative demand")
    if (panel["unit_price"] <= 0).any():
        raise ValueError("Panel contains non-positive unit prices")
    if panel.duplicated(["sku", "week"]).any():
        raise ValueError("Panel contains duplicate SKU-week rows")

    for sku, group in panel.groupby("sku"):
        weeks = pd.to_datetime(group["week"]).sort_values()
        if len(weeks) < min_weeks:
            raise ValueError(f"{sku} has fewer than {min_weeks} weeks of history")
        if len(weeks) > 1:
            gaps = weeks.diff().dropna().dt.days
            if not (gaps == 7).all():
                raise ValueError(f"{sku} has a non-weekly gap in its history")
