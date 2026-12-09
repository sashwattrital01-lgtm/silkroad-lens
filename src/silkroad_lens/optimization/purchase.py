"""Budget-constrained replenishment using dated SKU forecasts."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import norm

from silkroad_lens.config import Config
from silkroad_lens.optimization.inventory import sigma_from_interval

DEMO_BUDGET = 10_000.0
QUANTITY_FIELDS = ["on_hand", "inbound", "backorders", "pack_size", "minimum_order"]


def demo_inputs(latest: pd.DataFrame, gross_margin: float) -> pd.DataFrame:
    """Provide explicit example stock positions and supplier constraints."""
    rows = []
    for sku, forecast in latest.groupby("sku", sort=True):
        ordered = forecast.sort_values("horizon_step")
        lead = int(ordered["lead_time_weeks"].iloc[0])
        rows.append(
            {
                "sku": str(sku),
                "on_hand": int(np.floor(0.7 * ordered["pred"].iloc[:lead].sum())),
                "inbound": 0,
                "backorders": 0,
                "pack_size": 12,
                "minimum_order": 24,
                "unit_cost": round(float(ordered["unit_price"].iloc[0]) * (1 - gross_margin), 2),
            }
        )
    return pd.DataFrame(rows, columns=["sku", *QUANTITY_FIELDS, "unit_cost"])


def max_extra_weeks(latest: pd.DataFrame) -> int:
    """Leave one forecast week for the weekly review after each lead time."""
    groups = latest.groupby("sku")["lead_time_weeks"]
    return int((groups.size() - groups.first() - 1).min())


def _allocate(
    needs: np.ndarray,
    packs: np.ndarray,
    moqs: np.ndarray,
    costs: np.ndarray,
    margins: np.ndarray,
    budget: int,
) -> np.ndarray:
    if budget == 0 or not np.any((needs > 0) & (margins > 0)):
        return np.zeros(len(needs), dtype=np.int64)

    size = len(needs)
    minimum = np.maximum(1, (moqs + packs - 1) // packs)
    maximum = np.maximum(minimum, (needs + packs - 1) // packs)
    # A semi-integer pack decision is zero or a whole number at or above the MOQ.
    eligible = (needs > 0) & (margins > 0) & (minimum * packs * costs <= budget)
    lower = np.r_[np.where(eligible, minimum, 0), np.zeros(size)]
    upper = np.r_[np.where(eligible, maximum, 0), needs]
    spending = np.r_[packs * costs, np.zeros(size)]
    value = np.r_[np.zeros(size), margins]
    covered_by_purchase = np.c_[-np.diag(packs), np.eye(size)]
    constraints = [
        LinearConstraint(covered_by_purchase, -np.inf, 0),
        LinearConstraint(spending, 0, budget),
    ]
    settings = {
        "bounds": Bounds(lower, upper),
        "integrality": np.r_[np.where(eligible, 3, 1), np.ones(size)],
        "options": {"time_limit": 10.0, "mip_rel_gap": 0.0},
    }
    best = milp(-value, constraints=constraints, **settings)
    if not best.success:
        raise RuntimeError("The solver could not verify an allocation for these inputs.")
    # Preserve the exact integer objective while breaking ties on cash committed.
    best_value = int(round(-best.fun))
    economical = milp(
        spending,
        constraints=[*constraints, LinearConstraint(value, best_value, best_value)],
        **settings,
    )
    result = economical if economical.success else best
    quantities = np.rint(result.x[:size]).astype(np.int64) * packs
    if quantities @ costs > budget or np.any((quantities > 0) & (quantities < moqs)):
        raise RuntimeError("The solver returned an allocation outside the purchase constraints.")
    return quantities


def purchase_plan(
    latest: pd.DataFrame,
    inputs: pd.DataFrame,
    *,
    budget: float,
    service_level: float,
    extra_weeks: int,
) -> pd.DataFrame:
    """Allocate today's order across SKUs and expose the remaining planning gaps."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Enter a nonnegative purchase budget.")
    if not 0.5 < service_level < 1 or extra_weeks < 0:
        raise ValueError("Use a service setting between 50% and 100% and a nonnegative delay.")
    if latest.empty:
        raise ValueError("A forecast is required to build a purchase plan.")
    plan = inputs[["sku", *QUANTITY_FIELDS, "unit_cost"]].copy()
    if plan.empty or plan["sku"].duplicated().any():
        raise ValueError("Provide a single row per SKU.")
    plan["sku"] = plan["sku"].astype(str)
    counts = plan[QUANTITY_FIELDS].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Stock, packs and minimum orders require nonnegative whole units.")
    if (plan["pack_size"] < 1).any():
        raise ValueError("Pack size must be at least one unit.")
    plan[QUANTITY_FIELDS] = plan[QUANTITY_FIELDS].astype("int64")
    unit_cost = plan["unit_cost"].to_numpy(dtype=float)
    if not np.isfinite(unit_cost).all() or (unit_cost < 0.01).any():
        raise ValueError("Unit cost must be at least 0.01.")

    z = norm.ppf(service_level)
    signals = []
    for sku, forecast in latest.groupby("sku", sort=False):
        ordered = forecast.sort_values("horizon_step")
        lead = int(ordered["lead_time_weeks"].iloc[0]) + extra_weeks
        coverage = ordered.iloc[: lead + 1]
        if coverage["horizon_step"].tolist() != list(range(1, lead + 2)):
            raise ValueError("This lead time and review window exceed the available forecast.")
        sigma = sigma_from_interval(coverage["p10"], coverage["p90"])
        safety_stock = z * float(np.linalg.norm(sigma))
        signals.append(
            {
                "sku": str(sku),
                "lead_weeks": lead,
                "demand_before_receipt": float(coverage["pred"].iloc[:lead].sum()),
                "safety_stock": safety_stock,
                "target_units": int(np.ceil(coverage["pred"].sum() + safety_stock)),
                "unit_price": float(ordered["unit_price"].iloc[0]),
            }
        )
    plan = plan.merge(pd.DataFrame(signals), on="sku", how="left", validate="one_to_one")
    if plan["target_units"].isna().any():
        raise ValueError("Some SKUs have no matching forecast.")
    plan["target_units"] = plan["target_units"].astype("int64")
    plan["stock_position"] = plan["on_hand"] + plan["inbound"] - plan["backorders"]
    plan["gap_units"] = (plan["target_units"] - plan["stock_position"]).clip(lower=0)
    plan["pre_receipt_gap"] = (
        np.ceil(plan["demand_before_receipt"] - plan["stock_position"])
        .clip(lower=0)
        .astype("int64")
    )
    costs = np.rint(plan["unit_cost"].to_numpy(dtype=float) * 100).astype(np.int64)
    plan["unit_cost"] = costs / 100
    margins = np.rint(np.maximum(0, plan["unit_price"] - plan["unit_cost"]) * 100).astype(np.int64)
    plan["margin_per_unit"] = margins / 100
    plan["buy_units"] = _allocate(
        plan["gap_units"].to_numpy(),
        plan["pack_size"].to_numpy(),
        plan["minimum_order"].to_numpy(),
        costs,
        margins,
        int(Decimal(str(budget)) * 100),
    )
    plan["purchase_value"] = plan["buy_units"] * costs / 100
    plan["remaining_gap"] = (plan["gap_units"] - plan["buy_units"]).clip(lower=0)
    plan["excess_units"] = (plan["buy_units"] - plan["gap_units"]).clip(lower=0)
    return plan.sort_values(
        ["purchase_value", "remaining_gap", "sku"], ascending=[False, False, True]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--budget", type=float, default=DEMO_BUDGET)
    parser.add_argument("--extra-weeks", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = Config.load(args.config)
    latest = pd.read_parquet(config.reports_dir / "latest_forecast.parquet")
    metadata = json.loads((config.reports_dir / "run_metadata.json").read_text(encoding="utf-8"))
    inputs = demo_inputs(latest, float(metadata["gross_margin"]))
    service = float(metadata["service_level"])
    if args.output is None and (args.budget != DEMO_BUDGET or args.extra_weeks != 0):
        parser.error("Specify --output for a variant to preserve the default plan.")
    plan = purchase_plan(
        latest, inputs, budget=args.budget, service_level=service, extra_weeks=args.extra_weeks
    )
    output = args.output or config.reports_dir / "purchase_plan_demo.csv"
    plan.assign(budget=args.budget, service_level=service, extra_weeks=args.extra_weeks).to_csv(
        output, index=False, lineterminator="\n", float_format="%.10g"
    )
    print(
        f"Wrote {output} with {len(plan)} SKUs and {plan['purchase_value'].sum():,.2f} in purchases."
    )


if __name__ == "__main__":
    main()
