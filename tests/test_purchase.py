"""Purchase-plan regressions for the budget and protection horizon."""

import pandas as pd

from silkroad_lens.optimization.purchase import purchase_plan


def _forecast() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (sku, week, demand, demand, demand, 1, price)
            for sku, series, price in [("A", [5, 5, 7], 12), ("B", [4, 4, 4], 2)]
            for week, demand in enumerate(series, 1)
        ],
        columns=["sku", "horizon_step", "pred", "p10", "p90", "lead_time_weeks", "unit_price"],
    )


def _positions() -> pd.DataFrame:
    return pd.DataFrame(
        [("A", 2, 1, 1, 4, 6, 2.0), ("B", 0, 0, 0, 2, 2, 1.0)],
        columns=[
            "sku",
            "on_hand",
            "inbound",
            "backorders",
            "pack_size",
            "minimum_order",
            "unit_cost",
        ],
    )


def test_allocates_margin_weighted_gap_under_shared_budget() -> None:
    plan = purchase_plan(
        _forecast(),
        _positions(),
        budget=18.0,
        service_level=0.95,
        extra_weeks=0,
    ).set_index("sku")
    assert plan["buy_units"].to_dict() == {"A": 8, "B": 2}
    assert plan["purchase_value"].sum() == 18.0
    assert plan.loc["A", "stock_position"] == 2
    assert plan.loc["A", "pre_receipt_gap"] == 3
    assert plan.loc["B", "remaining_gap"] == 6


def test_delay_extends_protection_period_and_can_block_an_order() -> None:
    plan = purchase_plan(
        _forecast(),
        _positions(),
        budget=0,
        service_level=0.95,
        extra_weeks=1,
    ).set_index("sku")
    assert plan["buy_units"].sum() == 0
    assert plan.loc["A", "lead_weeks"] == 2
    assert plan.loc["A", "target_units"] == 17
    assert plan.loc["A", "remaining_gap"] == 15


def test_pack_and_minimum_round_up_only_if_the_order_is_affordable() -> None:
    inputs = _positions().iloc[[0]].assign(on_hand=9, inbound=0, backorders=0)
    settings = {"service_level": 0.95, "extra_weeks": 0}
    feasible = purchase_plan(_forecast(), inputs, budget=16.0, **settings).iloc[0]
    blocked = purchase_plan(_forecast(), inputs, budget=15.999, **settings).iloc[0]
    assert feasible["gap_units"] == 1
    assert feasible["buy_units"] == 8
    assert feasible["excess_units"] == 7
    assert blocked["buy_units"] == 0
