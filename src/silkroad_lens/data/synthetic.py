"""Synthetic cross-border demand generator.

This is deliberately simple but realistic enough to exercise the whole
pipeline: trend, annual seasonality, promotions, intermittent demand, and
stockout-censored observations. It is not a substitute for seller data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_panel(
    n_skus: int = 36,
    n_weeks: int = 130,
    seed: int = 42,
    start: str = "2022-01-03",
) -> pd.DataFrame:
    """Generate a weekly SKU-level panel with known promotions and stockouts."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start=start, periods=n_weeks, freq="W-MON")
    rows: list[dict] = []

    for i in range(n_skus):
        sku = f"SYN-{i:03d}"
        base = float(rng.uniform(25, 260))
        trend = float(rng.normal(0.0, 0.0022))
        annual_amp = float(rng.uniform(0.06, 0.28))
        phase = float(rng.uniform(0, 2 * np.pi))
        noise = float(rng.uniform(0.08, 0.24))
        price = float(round(rng.uniform(4, 45), 2))
        lead_time = int(rng.integers(2, 7))
        promo_weeks = set(
            rng.choice(np.arange(n_weeks), size=max(2, int(n_weeks * 0.08)), replace=False).tolist()
        )
        stockout_weeks = set(
            rng.choice(np.arange(n_weeks), size=max(1, int(n_weeks * 0.04)), replace=False).tolist()
        )

        for t, week in enumerate(weeks):
            seasonal = 1.0 + annual_amp * np.sin(2 * np.pi * (t / 52.0) + phase)
            promo = 1.0
            is_promo = 0
            if t in promo_weeks:
                promo = float(rng.uniform(1.2, 1.8))
                is_promo = 1

            latent = base * max(0.05, 1.0 + trend * t) * seasonal * promo
            demand = latent * float(rng.lognormal(mean=0.0, sigma=noise))
            observed = demand
            stockout = 0
            if t in stockout_weeks:
                observed = demand * float(rng.uniform(0.2, 0.6))
                stockout = 1

            quantity = int(max(0, round(observed)))
            rows.append(
                {
                    "sku": sku,
                    "week": week,
                    "demand": quantity,
                    "revenue": quantity * price,
                    "unit_price": price,
                    "description": f"Synthetic cross-border SKU {i + 1:02d}",
                    "promo": is_promo,
                    "stockout": stockout,
                    "lead_time_weeks": lead_time,
                }
            )

    panel = pd.DataFrame(rows)
    panel = panel.sort_values(["sku", "week"]).reset_index(drop=True)
    panel["week_idx"] = panel.groupby("sku").cumcount()
    return panel
