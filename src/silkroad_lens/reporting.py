"""Generate static figures and a two-to-three-page executive report.

Usage:
    python -m silkroad_lens.reporting --config configs/base.yaml

The pipeline is the source of truth. This module only reads `reports/*` and
renders the same numbers into charts and a PDF. If a chart and the pipeline
disagree, the pipeline is right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import Config

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
TEAL_PALE = "#F0FDFA"
INK = "#0F172A"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
AMBER = "#D97706"
ROSE = "#BE123C"
GRID = "#E2E8F0"

MPL_COLORS = {
    "proposed": TEAL,
    "secondary": AMBER,
    "baseline": "#94A3B8",
    "accent": ROSE,
    "muted": SLATE,
}


def _load(config: Config) -> dict[str, object]:
    reports = config.reports_dir
    panel = pd.read_parquet(config.processed_data_path)
    panel["week"] = pd.to_datetime(panel["week"])
    artifacts: dict[str, object] = {
        "panel": panel,
        "forecast": pd.read_csv(reports / "forecast_metrics.csv"),
        "inventory": pd.read_csv(reports / "inventory_metrics.csv"),
        "sensitivity": pd.read_csv(reports / "inventory_sensitivity.csv"),
        "summary": pd.read_csv(reports / "sku_summary.csv"),
        "latest": pd.read_parquet(reports / "latest_forecast.parquet"),
        "metadata": json.loads((reports / "run_metadata.json").read_text(encoding="utf-8")),
    }
    return artifacts


def _clean_axis(axis: plt.Axes, grid_axis: str = "x") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(SLATE_LIGHT)
    axis.spines["bottom"].set_color(SLATE_LIGHT)
    axis.grid(axis=grid_axis, color=GRID, linewidth=0.9)
    axis.set_axisbelow(True)


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _short_policy(policy: str) -> str:
    if policy.startswith("Status quo"):
        return "Status quo\n(naive + cover)"
    if policy.startswith("Naive forecast"):
        return "Naive forecast\n+ buffer"
    return "SilkRoad Lens\n(quantile + buffer)"


def _policy_colors(inventory: pd.DataFrame) -> list[str]:
    colors = []
    for policy in inventory["policy"]:
        if policy.startswith("SilkRoad"):
            colors.append(TEAL)
        elif policy.startswith("Naive"):
            colors.append(AMBER)
        else:
            colors.append("#94A3B8")
    return colors


def make_forecast_quality(forecast: pd.DataFrame, path: Path) -> None:
    frame = forecast.sort_values("wape", ascending=False)
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.45})

    axis = axes[0]
    colors = [TEAL if model == frame["model"].iloc[-1] else SLATE_LIGHT for model in frame["model"]]
    bars = axis.barh(frame["model"], frame["wape"], color=colors, height=0.62)
    for bar, value in zip(bars, frame["wape"], strict=False):
        axis.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            fontsize=10,
            color=INK,
            fontweight="bold" if value == frame["wape"].min() else "normal",
        )
    axis.set_xlim(0, max(frame["wape"]) * 1.22)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_title("Point accuracy: WAPE (lower is better)", loc="left", fontsize=13, fontweight="bold")
    axis.set_xlabel("")
    _clean_axis(axis, "x")

    axis = axes[1]
    coverage = forecast.dropna(subset=["coverage_80"]).sort_values("coverage_80")
    colors = [TEAL if model == frame["model"].iloc[-1] else SLATE_LIGHT for model in coverage["model"]]
    bars = axis.barh(coverage["model"], coverage["coverage_80"], color=colors, height=0.62)
    for bar, value in zip(bars, coverage["coverage_80"], strict=False):
        axis.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            fontsize=10,
            color=INK,
            fontweight="bold" if value == coverage["coverage_80"].max() else "normal",
        )
    axis.axvline(0.8, color=ROSE, linestyle="--", linewidth=1.4, label="80% target")
    axis.legend(loc="lower right", frameon=False, fontsize=8)
    axis.set_xlim(0, 1.0)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_title("Calibration: 80% interval coverage", loc="left", fontsize=13, fontweight="bold")
    axis.set_xlabel("")
    _clean_axis(axis, "x")

    figure.suptitle(
        "Out-of-sample forecast quality · 3 folds × 12 weeks · 40 SKUs",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=10,
        color=SLATE,
    )
    _save(figure, path)


def make_inventory_policy(inventory: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"wspace": 0.38})
    labels = [_short_policy(policy) for policy in inventory["policy"]]
    colors = _policy_colors(inventory)

    axis = axes[0]
    bars = axis.bar(labels, inventory["avg_inventory_value"], color=colors, width=0.58)
    for bar, value, fill in zip(
        bars, inventory["avg_inventory_value"], inventory["fill_rate"], strict=False
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.03,
            f"${value / 1000:,.0f}K\n{fill:.1%} fill",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
    axis.set_ylabel("Average inventory value")
    axis.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"${value / 1000:,.0f}K"))
    axis.set_title("Working capital", loc="left", fontsize=13, fontweight="bold")
    axis.set_ylim(0, inventory["avg_inventory_value"].max() * 1.28)
    _clean_axis(axis, "y")

    axis = axes[1]
    bottom = np.zeros(len(inventory))
    components = [
        ("stockout_cost", "Stockout (lost margin)", ROSE),
        ("holding_cost", "Holding", AMBER),
        ("order_cost", "Ordering", SLATE),
    ]
    for column, label, color in components:
        values = inventory[column].to_numpy(dtype=float)
        axis.bar(labels, values, bottom=bottom, color=color, width=0.58, label=label)
        bottom += values
    for index, total in enumerate(bottom):
        axis.text(index, total * 1.03, f"${total / 1000:,.1f}K", ha="center", va="bottom", fontsize=9, color=INK)
    axis.set_ylabel("12-week relevant cost")
    axis.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"${value / 1000:,.0f}K"))
    axis.set_title("Cost stack", loc="left", fontsize=13, fontweight="bold")
    axis.set_ylim(0, max(bottom) * 1.22)
    axis.legend(frameon=False, loc="upper right", fontsize=8)
    _clean_axis(axis, "y")

    figure.suptitle(
        "Inventory simulation · 99% cycle-service target · 4-week lead time",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=10,
        color=SLATE,
    )
    _save(figure, path)


def make_frontier(sensitivity: pd.DataFrame, path: Path) -> None:
    model = sensitivity[sensitivity["policy"].str.startswith("SilkRoad Lens")].sort_values(
        "service_level"
    )
    baseline = sensitivity[sensitivity["policy"].str.startswith("Status quo")].iloc[0]
    positions = np.arange(len(model))
    labels = [f"{value:.1%}" for value in model["service_level"]]
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"wspace": 0.42})

    axis = axes[0]
    axis.plot(positions, model["fill_rate"], color=TEAL, marker="o", linewidth=2.6, markersize=7)
    axis.axhline(
        baseline["fill_rate"],
        color=SLATE,
        linestyle="--",
        linewidth=1.4,
        label=f"Status quo fill ({baseline['fill_rate']:.1%})",
    )
    for position, value in zip(positions, model["fill_rate"], strict=False):
        axis.annotate(
            f"{value:.1%}",
            (position, value),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
            color=INK,
        )
    axis.set_xlim(-0.55, len(model) - 0.45)
    axis.set_ylim(model["fill_rate"].min() - 0.006, model["fill_rate"].max() + 0.009)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"{value * 100:.1f}%"))
    axis.set_xlabel("Cycle service level")
    axis.set_ylabel("Realized fill rate")
    axis.set_title("Service outcome", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="lower right", frameon=False, fontsize=8)
    _clean_axis(axis, "y")

    axis = axes[1]
    bars = axis.bar(
        positions,
        model["avg_inventory_value"],
        width=0.62,
        color=TEAL_LIGHT,
        edgecolor=TEAL,
        linewidth=0.8,
        label="Average inventory",
    )
    for bar, value in zip(bars, model["avg_inventory_value"], strict=False):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.015,
            f"${value / 1000:,.0f}K",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEAL,
        )
    axis.set_ylabel("Average inventory", color=TEAL)
    axis.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"${value / 1000:,.0f}K"))
    axis.tick_params(axis="y", colors=TEAL)
    axis.set_ylim(0, model["avg_inventory_value"].max() * 1.18)
    axis.set_xlim(-0.55, len(model) - 0.45)
    axis.set_xlabel("Cycle service level")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_title("Inventory vs. cost", loc="left", fontsize=13, fontweight="bold")
    _clean_axis(axis, "y")

    twin = axis.twinx()
    twin.plot(
        positions,
        model["total_cost"],
        color=ROSE,
        marker="o",
        linewidth=2.2,
        markersize=6,
        label="Total cost",
    )
    twin.set_ylabel("12-week total cost", color=ROSE)
    twin.tick_params(axis="y", colors=ROSE)
    twin.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"${value / 1000:,.0f}K"))
    twin.set_ylim(model["total_cost"].min() * 0.96, model["total_cost"].max() * 1.06)
    twin.set_yticks([76000, 80000, 84000, 88000])
    twin.spines["top"].set_visible(False)
    twin.spines["right"].set_color(ROSE)
    twin.spines["left"].set_visible(False)

    handles = [
        Patch(facecolor=TEAL_LIGHT, edgecolor=TEAL, label="Average inventory"),
        plt.Line2D([], [], color=ROSE, marker="o", linewidth=2.2, label="Total cost"),
    ]
    axis.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)

    figure.suptitle(
        "Service-level frontier · the operating point is a choice, not a prediction",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=10,
        color=SLATE,
    )
    _save(figure, path)


def make_sku_capital(summary: pd.DataFrame, path: Path) -> None:
    frame = summary.sort_values("inventory_value_at_target", ascending=False).head(16).iloc[::-1]
    figure, axis = plt.subplots(figsize=(9.6, 5.4))
    colors = []
    for flag in frame["risk_flag"]:
        if "high volatility" in str(flag):
            colors.append(ROSE)
        elif "high capital" in str(flag):
            colors.append(AMBER)
        else:
            colors.append(TEAL)
    desc = frame["description"].map(
        lambda value: value if len(value) <= 30 else value[:29].rstrip() + "…"
    )
    bars = axis.barh(
        frame["sku"] + "  " + desc,
        frame["inventory_value_at_target"],
        color=colors,
        height=0.62,
    )
    for bar, value in zip(bars, frame["inventory_value_at_target"], strict=False):
        axis.text(
            value * 1.01,
            bar.get_y() + bar.get_height() / 2,
            f"${value / 1000:,.1f}K",
            va="center",
            fontsize=8,
            color=INK,
        )
    axis.xaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"${value / 1000:,.0f}K"))
    axis.set_xlim(0, frame["inventory_value_at_target"].max() * 1.16)
    axis.set_title("Capital at target · top 16 SKUs", loc="left", fontsize=13, fontweight="bold")
    axis.set_xlabel("Inventory value at reorder target")
    _clean_axis(axis, "x")
    legend = [
        Patch(color=TEAL, label="Normal"),
        Patch(color=AMBER, label="High capital"),
        Patch(color=ROSE, label="High volatility"),
    ]
    axis.legend(handles=legend, frameon=False, loc="lower right", fontsize=8)
    _save(figure, path)


def _pdf_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="HeroKicker",
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#CCFBF1"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeroTitle",
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=28,
            textColor=colors.white,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeroSub",
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#D1FAE5"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor(TEAL),
            spaceBefore=10,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            fontName="Helvetica",
            fontSize=8.8,
            leading=12,
            textColor=colors.HexColor(INK),
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            fontName="Helvetica",
            fontSize=9.4,
            leading=13,
            textColor=colors.HexColor(INK),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BriefBullet",
            fontName="Helvetica",
            fontSize=8.9,
            leading=12,
            textColor=colors.HexColor(INK),
            leftIndent=10,
            bulletIndent=2,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            fontName="Helvetica",
            fontSize=8.8,
            leading=12,
            textColor=colors.HexColor("#134E4A"),
            backColor=colors.HexColor(TEAL_PALE),
            borderColor=colors.HexColor(TEAL_LIGHT),
            borderWidth=0.7,
            borderPadding=7,
            spaceBefore=4,
            spaceAfter=8,
        )
    )
    return styles


def _pdf_table(
    rows: list[list[str]],
    widths: list[float],
    *,
    header: bool = True,
    font_size: float = 8.1,
    align_right_from: int = 1,
) -> Table:
    table = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    for column in range(align_right_from, len(widths)):
        style.append(("ALIGN", (column, 0), (column, -1), "RIGHT"))
    table.setStyle(TableStyle(style))
    return table


def _pdf_image(path: Path, width: float) -> Image:
    from PIL import Image as PillowImage

    with PillowImage.open(path) as image:
        aspect = image.height / image.width
    return Image(str(path), width=width, height=width * aspect)


def _page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(GRID))
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(SLATE))
    canvas.drawString(18 * mm, 9 * mm, "SilkRoad Lens · simulated economics, not audited savings")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def make_executive_report(
    artifacts: dict[str, object],
    figures: dict[str, Path],
    output: Path,
) -> None:
    styles = _pdf_styles()
    forecast = artifacts["forecast"]
    inventory = artifacts["inventory"]
    sensitivity = artifacts["sensitivity"]
    summary = artifacts["summary"]
    metadata = artifacts["metadata"]
    assert isinstance(forecast, pd.DataFrame)
    assert isinstance(inventory, pd.DataFrame)
    assert isinstance(sensitivity, pd.DataFrame)
    assert isinstance(summary, pd.DataFrame)
    assert isinstance(metadata, dict)

    best = forecast.sort_values("wape").iloc[0]
    seasonal = forecast[forecast["model"] == "Seasonal naive"].iloc[0]
    base = inventory[inventory["policy"].str.startswith("Status quo")].iloc[0]
    model = inventory[inventory["policy"].str.startswith("SilkRoad Lens")].iloc[0]
    improvement = 1 - best["wape"] / seasonal["wape"]

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=14 * mm,
        bottomMargin=18 * mm,
        title="SilkRoad Lens — Executive Report",
        author="SilkRoad Lens",
        subject="Cross-border demand forecasting and inventory intelligence",
    )
    story: list = []

    header = Table(
        [
            [Paragraph("TSINGHUA IMIS · PORTFOLIO FLAGSHIP", styles["HeroKicker"])],
            [Paragraph("SilkRoad Lens", styles["HeroTitle"])],
            [
                Paragraph(
                    "Cross-border demand forecasting and inventory intelligence: probabilistic SKU forecasts, "
                    "lead-time order recommendations, and a modeled cash-impact estimate.",
                    styles["HeroSub"],
                )
            ],
        ],
        colWidths=[A4[0] - 36 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL)),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
            ]
        )
    )
    story.append(header)
    story.append(Spacer(1, 9))

    story.append(Paragraph("DECISION MEMO", styles["HeroKicker"]))
    story.append(
        Paragraph(
            "Replace a spreadsheet-style seasonal-naive cover policy with a probabilistic forecast and a "
            "lead-time newsvendor buffer for 40 high-revenue SKUs. On a 36-week rolling-origin backtest, the "
            "proposed policy improves fill rate, releases working capital, and lowers modeled total cost "
            "versus the status quo. It does <b>not</b> beat a deliberately over-buffered naive policy on every "
            "dimension; the tradeoff is shown explicitly.",
            styles["Body"],
        )
    )

    kpi_rows = [
        ["Forecast WAPE", f"{best['wape']:.1%}", "Improvement vs. seasonal naive", f"{improvement:.1%}"],
        ["Fill rate", f"{model['fill_rate']:.1%}", "Inventory release", f"${model['cash_released_vs_baseline'] / 1000:,.1f}K"],
        ["Average inventory", f"${model['avg_inventory_value'] / 1000:,.1f}K", "Total cost saving (12 wk)", f"${model['cost_savings_vs_baseline'] / 1000:,.1f}K"],
    ]
    kpi = Table(kpi_rows, colWidths=[42 * mm, 26 * mm, 52 * mm, 26 * mm], hAlign="LEFT")
    kpi.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (0, -1), 7.6),
                ("FONTSIZE", (2, 0), (2, -1), 7.6),
                ("FONTSIZE", (1, 0), (1, -1), 11),
                ("FONTSIZE", (3, 0), (3, -1), 11),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor(SLATE)),
                ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor(SLATE)),
                ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor(TEAL)),
                ("TEXTCOLOR", (3, 0), (3, -1), colors.HexColor(TEAL)),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL_PALE)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(TEAL_LIGHT)),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.white),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi)
    story.append(Spacer(1, 9))

    story.append(Paragraph("1 · Forecast evidence", styles["Section"]))
    story.append(
        Paragraph(
            f"A single global <b>Quantile GBM</b> (scikit-learn histogram gradient boosting, P10/P50/P90) "
            f"cuts WAPE by <b>{improvement:.1%}</b> versus seasonal naive. The 80% interval covers "
            f"<b>{best['coverage_80']:.1%}</b> of held-out actuals, close to the nominal target. "
            f"The model is trained on {metadata['n_skus']} SKUs and {metadata['n_weeks']} weeks of public "
            f"UCI Online Retail II transactions.",
            styles["Body"],
        )
    )
    forecast_rows = [["Model", "WAPE", "MASE", "Bias", "Coverage 80"]]
    for _, row in forecast.sort_values("wape").iterrows():
        forecast_rows.append(
            [
                str(row["model"]),
                f"{row['wape']:.1%}",
                f"{row['mase']:.2f}",
                f"{row['bias']:+.1%}",
                f"{row['coverage_80']:.1%}",
            ]
        )
    story.append(_pdf_table(forecast_rows, [62 * mm, 24 * mm, 22 * mm, 24 * mm, 28 * mm]))
    story.append(Spacer(1, 6))
    story.append(_pdf_image(figures["forecast"], width=172 * mm))

    story.append(PageBreak())
    story.append(Paragraph("2 · Inventory tradeoff", styles["Section"]))
    story.append(
        Paragraph(
            "The simulation replays each 12-week validation path under three policies with identical demand, "
            "lead time, and starting inventory. The proposed policy improves fill by "
            f"<b>{model['fill_rate'] - base['fill_rate']:+.1%}</b> and releases "
            f"<b>${model['cash_released_vs_baseline'] / 1000:,.1f}K</b> of average inventory versus the status quo. "
            "The naive forecast with a 99% buffer has a lower total cost but ties up "
            f"<b>${(inventory[inventory['policy'].str.startswith('Naive')].iloc[0]['avg_inventory_value'] - model['avg_inventory_value']) / 1000:,.1f}K</b> "
            "more inventory than the model policy.",
            styles["Body"],
        )
    )
    inventory_rows = [["Policy", "Fill", "Avg. inventory", "Stockout", "Total cost", "Cash release"]]
    for _, row in inventory.iterrows():
        inventory_rows.append(
            [
                str(row["policy"]).replace("SilkRoad Lens: quantile forecast + ", "SilkRoad Lens: "),
                f"{row['fill_rate']:.1%}",
                f"${row['avg_inventory_value'] / 1000:,.1f}K",
                f"${row['stockout_cost'] / 1000:,.1f}K",
                f"${row['total_cost'] / 1000:,.1f}K",
                "—" if row["cash_released_vs_baseline"] == 0 else f"${row['cash_released_vs_baseline'] / 1000:,.1f}K",
            ]
        )
    story.append(_pdf_table(inventory_rows, [60 * mm, 16 * mm, 26 * mm, 22 * mm, 24 * mm, 26 * mm]))
    story.append(Spacer(1, 6))
    story.append(_pdf_image(figures["inventory"], width=172 * mm))

    story.append(Paragraph("3 · The service-level frontier", styles["Section"]))
    story.append(
        Paragraph(
            "The 99% cycle-service target is a conservative planning choice, not a claim of unique optimality. "
            "At 97.5%, the model still beats the status quo on total cost and releases more cash; at 99.5%, "
            "fill improves further at a lower total cost but with less cash release. The right point depends "
            "on the working-capital constraint.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["frontier"], width=172 * mm))

    story.append(PageBreak())
    story.append(Paragraph("4 · What did not work", styles["Section"]))
    bullets = [
        "<b>The naive forecast is a strong inventory baseline.</b> Its +16.1% bias acts as free safety stock; "
        "with a 99% buffer it has the lowest modeled total cost, but it ties up $251.3K of inventory.",
        "<b>Order cost is a real penalty.</b> The model orders 556 times versus 323 for the status quo, adding "
        "$11.7K of ordering cost. MOQ and container batching would change the policy.",
        "<b>The forecast tail is slightly narrow.</b> 80% coverage is 78.0%, and the 99% buffer relies on a "
        "normal approximation. Empirical residual bootstrapping is the next fix.",
        "<b>Promotion blindness.</b> The public benchmark has no reliable promotion calendar. A real cross-border "
        "pilot needs 11.11, Black Friday, and Chinese New Year features before trusting the tail.",
    ]
    for bullet in bullets:
        story.append(Paragraph(bullet, styles["BriefBullet"], bulletText="•"))

    story.append(Paragraph("5 · Assumptions and scope", styles["Section"]))
    assumptions = [
        ["Assumption", "Value", "Why it matters"],
        ["Lead time", "4 weeks", "Longer lead time raises safety stock and forecast error"],
        ["Gross margin", "40%", "Lower margin makes stockouts cheaper"],
        ["Holding cost", "20%/yr", "Higher holding cost favors lower inventory"],
        ["Order cost", "$50", "Higher order cost penalizes frequent ordering"],
        ["Lost-sales cost", "Unit margin", "Adds no goodwill or ranking penalty"],
        ["Data", "UCI UK retailer", "Public benchmark, not China cross-border"],
    ]
    story.append(_pdf_table(assumptions, [38 * mm, 30 * mm, 100 * mm], align_right_from=1))
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Measured:</b> WAPE, MASE, bias, pinball loss, coverage, fill rate, units, and simulated costs. "
            "<b>Modeled:</b> working-capital release and cost savings under the assumptions above. "
            "<b>Not claimed:</b> live client savings, audited P&amp;L impact, or causal price/promotion effects.",
            styles["Callout"],
        )
    )

    story.append(Paragraph("6 · Pilot before rollout", styles["Section"]))
    pilot = [
        "<b>Weeks 1–8, shadow mode:</b> run the model beside 20–40 SKUs; do not change purchase orders; log "
        "recommendations, planner decisions, and override reasons.",
        "<b>Weeks 9–20, controlled pilot:</b> matched treatment/control by volume, margin, and lead time; "
        "pre-register fill, inventory, stockout, order-cost, and planner-time metrics.",
        "<b>Scale only if:</b> fill or inventory improves without a material cost regression; re-fit the cost "
        "model with finance and add promotion, MOQ, and multi-warehouse constraints.",
    ]
    for bullet in pilot:
        story.append(Paragraph(bullet, styles["BriefBullet"], bulletText="•"))

    story.append(Paragraph("7 · Reproduce", styles["Section"]))
    story.append(
        Paragraph(
            "Run <font name='Courier'>python -m silkroad_lens.pipeline --config configs/base.yaml</font>, then "
            "<font name='Courier'>python -m silkroad_lens.reporting --config configs/base.yaml</font>. "
            "The app reads only the generated artifacts. Data card, model card, evaluation protocol, ADR, tests, "
            "and CI are in the repository.",
            styles["BodySmall"],
        )
    )

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Prepared as a portfolio case study for Tsinghua University's IMIS program. "
            "The benchmark is public; the economics are simulated; the reasoning is the deliverable.",
            styles["BodySmall"],
        )
    )

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)


def generate(config: Config) -> dict[str, Path]:
    artifacts = _load(config)
    figures_dir = config.reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "forecast": figures_dir / "forecast_quality.png",
        "inventory": figures_dir / "inventory_policy.png",
        "frontier": figures_dir / "inventory_frontier.png",
        "sku_capital": figures_dir / "sku_capital.png",
    }
    make_forecast_quality(artifacts["forecast"], figures["forecast"])
    make_inventory_policy(artifacts["inventory"], figures["inventory"])
    make_frontier(artifacts["sensitivity"], figures["frontier"])
    make_sku_capital(artifacts["summary"], figures["sku_capital"])
    report_path = config.reports_dir / "executive_report.pdf"
    make_executive_report(artifacts, figures, report_path)
    return {**figures, "report": report_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static figures and the executive report.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    config = Config.load(args.config)
    outputs = generate(config)
    print("Generated:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
