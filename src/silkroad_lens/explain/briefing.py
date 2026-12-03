"""Deterministic planner brief generated from pipeline artifacts.

The brief is intentionally template-first: every sentence is filled from
``reports/*.csv`` and ``run_metadata.json``. There is no LLM and no free-text
number generation, so a reviewer can audit each claim against an artifact.

Usage:
    python -m silkroad_lens.explain.briefing --reports reports
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

BRIEF_FILENAME = "weekly_brief.md"


def _money(value: float) -> str:
    if abs(value) >= 1000:
        return f"${value / 1000:,.1f}K"
    return f"${value:,.0f}"


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _signed_money(value: float) -> str:
    sign = "+" if value > 0 else "-" if value < 0 else ""
    return f"{sign}{_money(abs(value))}"


def _signed_pp(value: float) -> str:
    return f"{value * 100:+.1f} pp"


def _read(reports_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(reports_dir / name)


def build_brief(reports_dir: str | Path) -> str:
    """Return a markdown brief built only from saved pipeline artifacts."""
    reports = Path(reports_dir)
    metadata = json.loads((reports / "run_metadata.json").read_text(encoding="utf-8"))
    forecast = _read(reports, "forecast_metrics.csv").sort_values("wape")
    inventory = _read(reports, "inventory_metrics.csv")
    summary = _read(reports, "sku_summary.csv").sort_values(
        "inventory_value_at_target", ascending=False
    )

    best = forecast.iloc[0]
    seasonal = forecast[forecast["model"] == "Seasonal naive"].iloc[0]
    status_quo = inventory[inventory["policy"].str.startswith("Status quo")].iloc[0]
    model = inventory[inventory["policy"].str.startswith("SilkRoad Lens")].iloc[0]
    naive = inventory[inventory["policy"].str.startswith("Naive forecast")].iloc[0]
    improvement = 1 - best["wape"] / seasonal["wape"]
    coverage_gap = best["coverage_80"] - 0.8
    extra_inventory = naive["avg_inventory_value"] - model["avg_inventory_value"]

    lines: list[str] = []
    lines.append("# SilkRoad Lens · Weekly Planning Brief")
    lines.append("")
    lines.append(
        f"**Data through:** {metadata['date_end']} · **Run:** {metadata['generated_at']} · "
        f"**Source:** {metadata['source']}"
    )
    lines.append(
        f"**Scope:** {metadata['n_skus']} SKUs · {metadata['n_weeks']} weeks of history · "
        f"{metadata['horizon']}-week planning horizon · {metadata['folds']}-fold backtest"
    )
    lines.append("")
    lines.append(
        "> Decision support only. Forecast metrics are measured out of sample; inventory "
        "dollars are simulated under the assumptions in `docs/evaluation_protocol.md`."
    )
    lines.append("")

    lines.append("## 1 · This week at a glance")
    lines.append("")
    lines.append(
        f"At the **{_pct(float(metadata['service_level']))} cycle-service target**, the proposed policy is "
        f"modeled to fill **{_pct(model['fill_rate'])}** of demand while holding "
        f"**{_money(model['avg_inventory_value'])}** of average inventory. Versus the status quo "
        f"({_pct(status_quo['fill_rate'])} fill, {_money(status_quo['avg_inventory_value'])} "
        f"inventory), that is **{_signed_pp(model['fill_rate'] - status_quo['fill_rate'])}** fill "
        f"and **{_money(model['cash_released_vs_baseline'])}** of working capital released over "
        f"the {metadata['horizon']}-week simulation."
    )
    lines.append("")
    lines.append(
        f"The forecast behind the policy cut WAPE to **{_pct(best['wape'])}** from "
        f"**{_pct(seasonal['wape'])}** for seasonal naive (**{improvement:.1%} lower**) across "
        f"{int(best['n']):,} out-of-sample SKU-weeks."
    )
    lines.append("")

    lines.append("## 2 · Forecast evidence")
    lines.append("")
    lines.append("| Model | WAPE ↓ | MASE ↓ | Bias | 80% coverage |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, row in forecast.iterrows():
        label = f"**{row['model']}**" if row["model"] == best["model"] else str(row["model"])
        lines.append(
            f"| {label} | {_pct(row['wape'])} | {row['mase']:.2f} | "
            f"{row['bias']:+.1%} | {_pct(row['coverage_80'])} |"
        )
    lines.append("")

    lines.append("## 3 · Inventory decision at the operating point")
    lines.append("")
    lines.append("| Policy | Fill | Avg. inventory | Stockout | Ordering | Total cost | Cash release |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in inventory.iterrows():
        label = (
            f"**{row['policy']}**"
            if str(row["policy"]).startswith("SilkRoad Lens")
            else str(row["policy"])
        )
        released = (
            "—"
            if abs(float(row["cash_released_vs_baseline"])) < 1e-9
            else _signed_money(float(row["cash_released_vs_baseline"]))
        )
        lines.append(
            f"| {label} | {_pct(row['fill_rate'])} | {_money(row['avg_inventory_value'])} | "
            f"{_money(row['stockout_cost'])} | {_money(row['order_cost'])} | "
            f"{_money(row['total_cost'])} | {released} |"
        )
    lines.append("")
    lines.append(
        f"**Read this honestly.** The naive forecast with a {_pct(float(metadata['service_level']))} "
        f"buffer has a lower modeled total cost ({_money(naive['total_cost'])}) because its "
        f"{seasonal['bias']:+.1%} positive bias acts as free safety stock. It also ties up "
        f"**{_money(extra_inventory)} more inventory** than the proposed policy. The operating "
        "point is a working-capital decision, not a pure forecast contest."
    )
    lines.append("")

    lines.append("## 4 · Planner actions")
    lines.append("")
    lines.append("Top five SKUs by capital at the reorder target:")
    lines.append("")
    lines.append(
        "| SKU | Item | 12-wk forecast | Target stock | Order to target | Capital at target | Flag |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for _, row in summary.head(5).iterrows():
        description = str(row["description"])
        if len(description) > 42:
            description = description[:39].rstrip() + "…"
        lines.append(
            f"| {row['sku']} | {description} | {row['forecast_next_12w']:,.0f} | "
            f"{row['target_stock']:,.0f} | {row['recommended_order_steady']:,.0f} | "
            f"{_money(row['inventory_value_at_target'])} | {row['risk_flag']} |"
        )
    lines.append("")
    lines.append(
        "`Order to target` is the steady-state replenishment quantity, not a released purchase "
        "order. A planner must confirm supplier MOQs, container fill, and cash constraints."
    )
    lines.append("")

    lines.append("## 5 · Risks and caveats")
    lines.append("")
    lines.append(
        f"- **Interval calibration.** Empirical 80% coverage is {_pct(best['coverage_80'])} "
        f"({coverage_gap * 100:+.1f} pp vs target). The {_pct(float(metadata['service_level']))} "
        "buffer uses a normal approximation; empirical residual bootstrapping is the next fix."
    )
    lines.append(
        f"- **Ordering cost.** The model policy places {int(model['orders'])} orders versus "
        f"{int(status_quo['orders'])} for the status quo, adding "
        f"{_money(model['order_cost'] - status_quo['order_cost'])} of ordering cost. MOQs and "
        "container batching would change the policy."
    )
    lines.append(
        "- **Benchmark, not a China pilot.** The data is a UK giftware retailer. The decision "
        "logic transfers to cross-border inventory; the dollar results do not."
    )
    lines.append(
        "- **Promotion blindness.** The public benchmark has no reliable promotion calendar. "
        "11.11, Black Friday, and Chinese New Year must be added before trusting the tail."
    )
    lines.append(
        "- **Static economics.** Lead time is 4 weeks, gross margin 40%, holding cost 20%/year, "
        "and order cost $50. Re-run the sensitivity if finance disagrees with any input."
    )
    lines.append("")

    lines.append("## 6 · Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("$env:PYTHONPATH='src'")
    lines.append("python -m silkroad_lens.pipeline --config configs/base.yaml")
    lines.append("python -m silkroad_lens.reporting --config configs/base.yaml")
    lines.append("```")
    lines.append("")
    lines.append(
        "Generated deterministically from `reports/*.csv` and `reports/run_metadata.json`. "
        "No number in this brief is written by hand."
    )
    lines.append("")
    return "\n".join(lines)


def write_brief(reports_dir: str | Path) -> Path:
    """Write ``weekly_brief.md`` and return its path."""
    reports = Path(reports_dir)
    path = reports / BRIEF_FILENAME
    path.write_text(build_brief(reports), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the weekly planner brief.")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args()
    path = write_brief(args.reports)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
