"""SilkRoad Lens planner cockpit.

Run from the repository root:

    streamlit run src/silkroad_lens/app.py

The app consumes saved pipeline artifacts. The corridor stress test replays
those forecasts against configurable receipt delays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import norm

from silkroad_lens.corridor_view import show_corridor
from silkroad_lens.optimization.inventory import sigma_from_interval

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed" / "weekly_demand.parquet"

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
INK = "#0F172A"
SLATE = "#64748B"
AMBER = "#D97706"
ROSE = "#BE123C"
GRID = "#E2E8F0"

st.set_page_config(
    page_title="SilkRoad Lens",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1500px;}
      .hero {
        background: linear-gradient(120deg, #0B3B38 0%, #0F766E 58%, #115E59 100%);
        color: #F8FAFC; border-radius: 20px; padding: 28px 34px 26px 34px;
        box-shadow: 0 18px 40px rgba(15, 118, 110, 0.18); margin-bottom: 20px;
      }
      .hero .kicker {font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase;
        color: #99F6E4; font-weight: 700; margin-bottom: 8px;}
      .hero h1 {font-size: 2.45rem; line-height: 1.1; margin: 0; color: #FFFFFF;
        font-weight: 800; letter-spacing: -0.02em;}
      .hero h1 span {font-size: 1.25rem; font-weight: 500; color: #CCFBF1; margin-left: 10px;}
      .hero p {font-size: 1.02rem; color: #D1FAE5; margin: 10px 0 0 0; max-width: 930px;}
      .section-kicker {font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
        color: #0F766E; font-weight: 700; margin-bottom: 2px;}
      .note {background: #F0FDFA; border-left: 4px solid #0F766E; padding: 12px 16px;
        border-radius: 8px; color: #134E4A; font-size: 0.92rem;}
      .warn {background: #FFFBEB; border-left: 4px solid #D97706; padding: 12px 16px;
        border-radius: 8px; color: #78350F; font-size: 0.92rem;}
      div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E2E8F0;
        border-radius: 14px; padding: 14px 16px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);}
      div[data-testid="stMetricLabel"] {color: #64748B;}
      .stDataFrame {border: 1px solid #E2E8F0; border-radius: 10px;}
      h2, h3 {color: #0F172A; letter-spacing: -0.01em;}
      a {color: #0F766E;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _stamp(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_csv(path: str, _mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _read_parquet(path: str, _mtime: float) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    for column in ("week", "cutoff"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column])
    return frame


@st.cache_data(show_spinner=False)
def _read_json(path: str, _mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_artifacts() -> tuple[dict[str, object] | None, list[str]]:
    required = {
        "panel": PROCESSED,
        "predictions": REPORTS / "backtest_predictions.parquet",
        "latest": REPORTS / "latest_forecast.parquet",
        "forecast_metrics": REPORTS / "forecast_metrics.csv",
        "inventory_metrics": REPORTS / "inventory_metrics.csv",
        "inventory_sensitivity": REPORTS / "inventory_sensitivity.csv",
        "inventory_sku": REPORTS / "inventory_sku_metrics.csv",
        "sku_summary": REPORTS / "sku_summary.csv",
        "metadata": REPORTS / "run_metadata.json",
    }
    missing = [str(path.relative_to(ROOT)) for path in required.values() if not path.exists()]
    if missing:
        return None, missing

    panel = _read_parquet(str(required["panel"]), _stamp(required["panel"]))
    artifacts: dict[str, object] = {
        "panel": panel,
        "predictions": _read_parquet(
            str(required["predictions"]), _stamp(required["predictions"])
        ),
        "latest": _read_parquet(str(required["latest"]), _stamp(required["latest"])),
        "forecast_metrics": _read_csv(
            str(required["forecast_metrics"]), _stamp(required["forecast_metrics"])
        ),
        "inventory_metrics": _read_csv(
            str(required["inventory_metrics"]), _stamp(required["inventory_metrics"])
        ),
        "inventory_sensitivity": _read_csv(
            str(required["inventory_sensitivity"]),
            _stamp(required["inventory_sensitivity"]),
        ),
        "inventory_sku": _read_csv(
            str(required["inventory_sku"]), _stamp(required["inventory_sku"])
        ),
        "sku_summary": _read_csv(
            str(required["sku_summary"]), _stamp(required["sku_summary"])
        ),
        "metadata": _read_json(str(required["metadata"]), _stamp(required["metadata"])),
    }
    return artifacts, []


def money(value: float, decimals: int = 0) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.{decimals}f}"


def pct(value: float, decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value * 100:.{decimals}f}%"


def style_figure(figure: go.Figure, height: int = 380) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, family="Segoe UI, system-ui, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="white"),
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def hero(title: str, subtitle: str, kicker: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="kicker">{kicker}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
data, missing = load_artifacts()
if data is None:
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">SilkRoad Lens</div>
          <h1>Planner cockpit</h1>
          <p>Cross-border demand forecasting and inventory intelligence.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error("The pipeline artifacts are missing. Run the pipeline first.")
    st.code(
        "$env:PYTHONPATH='src'\npython -m silkroad_lens.pipeline --config configs/base.yaml",
        language="powershell",
    )
    st.write("Missing files:")
    st.write("\n".join(f"- `{item}`" for item in missing))
    st.stop()

panel = data["panel"]
predictions = data["predictions"]
latest = data["latest"]
forecast_metrics = data["forecast_metrics"]
inventory_metrics = data["inventory_metrics"]
sensitivity = data["inventory_sensitivity"]
sku_summary = data["sku_summary"]
metadata = data["metadata"]

assert isinstance(panel, pd.DataFrame)
assert isinstance(predictions, pd.DataFrame)
assert isinstance(latest, pd.DataFrame)
assert isinstance(forecast_metrics, pd.DataFrame)
assert isinstance(inventory_metrics, pd.DataFrame)
assert isinstance(sensitivity, pd.DataFrame)
assert isinstance(sku_summary, pd.DataFrame)
assert isinstance(metadata, dict)

descriptions = (
    panel.sort_values("week").groupby("sku")["description"].last().to_dict()
)
best_row = forecast_metrics.sort_values("wape").iloc[0]
best_model = str(best_row["model"])
seasonal_row = forecast_metrics[forecast_metrics["model"] == "Seasonal naive"]
seasonal_wape = float(seasonal_row["wape"].iloc[0]) if not seasonal_row.empty else np.nan
wape_improvement = (
    1.0 - float(best_row["wape"]) / seasonal_wape if seasonal_wape and not np.isnan(seasonal_wape) else np.nan
)
baseline = inventory_metrics[inventory_metrics["policy"].str.startswith("Status quo")]
model_policy = inventory_metrics[inventory_metrics["policy"].str.startswith("SilkRoad Lens")]
baseline = baseline.iloc[0] if not baseline.empty else None
model_policy = model_policy.iloc[0] if not model_policy.empty else None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown("## SilkRoad Lens")
st.sidebar.caption("Cross-border demand & inventory cockpit")
view = st.sidebar.radio(
    "View",
    [
        "Executive view",
        "Forecast explorer",
        "Inventory planner",
        "Corridor stress test",
        "Model quality",
        "Method & data",
    ],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.markdown("**Data snapshot**")
st.sidebar.caption(
    f"{metadata['n_skus']} SKUs · {metadata['n_weeks']} weeks\n\n"
    f"{metadata['date_start']} → {metadata['date_end']}\n\n"
    f"Source: {metadata['source']}"
)
st.sidebar.divider()
st.sidebar.markdown("**Operating assumptions**")
order_cost_label = (
    f"{metadata['order_cost']:,.0f} benchmark currency units"
    if view == "Corridor stress test"
    else f"${metadata['order_cost']:,.0f}"
)
st.sidebar.caption(
    f"Default safety-stock setting: {metadata['service_level']:.1%}\n\n"
    f"Gross margin: {metadata['gross_margin']:.0%}\n\n"
    f"Holding cost: {metadata['holding_cost_rate']:.0%}/yr\n\n"
    f"Order cost: {order_cost_label}"
)
st.sidebar.divider()
st.sidebar.caption(
    "Built by an incoming Tsinghua IMIS student. "
    "All results are reproducible from the public UCI benchmark."
)


# ---------------------------------------------------------------------------
# Executive view
# ---------------------------------------------------------------------------
if view == "Executive view":
    hero(
        "SilkRoad Lens <span>丝路透镜</span>",
        "Probabilistic SKU demand forecasts → order quantities → working-capital and service-level impact. "
        "A decision system, not another dashboard.",
        "Tsinghua IMIS · Portfolio flagship",
    )

    if baseline is not None and model_policy is not None:
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric(
            "Forecast WAPE",
            pct(best_row["wape"]),
            f"{-wape_improvement:+.1%}",
            delta_color="inverse",
            help="Out-of-sample WAPE vs. seasonal naive; lower is better.",
        )
        col2.metric(
            "Fill rate",
            pct(model_policy["fill_rate"]),
            f"{(model_policy['fill_rate'] - baseline['fill_rate']) * 100:+.1f} pp",
            help="Units sold / units demanded, vs. the status-quo policy.",
        )
        col3.metric(
            "Average inventory",
            money(model_policy["avg_inventory_value"]),
            f"{-model_policy['cash_released_vs_baseline'] / baseline['avg_inventory_value']:+.1%}",
            delta_color="inverse",
            help="Average inventory value vs. the status-quo policy.",
        )
        col4.metric(
            "Total relevant cost",
            money(model_policy["total_cost"]),
            f"{-model_policy['cost_savings_vs_baseline'] / baseline['total_cost']:+.1%}",
            delta_color="inverse",
            help="12-week stockout + holding + ordering cost vs. the status-quo policy.",
        )
        col5.metric(
            "Stockout cost",
            money(model_policy["stockout_cost"]),
            f"{(model_policy['stockout_cost'] - baseline['stockout_cost']) / baseline['stockout_cost']:+.1%}",
            delta_color="inverse",
            help="Lost-margin cost vs. the status-quo policy.",
        )
        col6.metric(
            "Orders placed",
            f"{int(model_policy['orders']):,}",
            help="Across 40 SKUs over the 12-week simulation; more frequent ordering raises order cost.",
        )
        st.caption(
            "Deltas compare with the status-quo policy. Forecast WAPE compares with seasonal naive. "
            "Lower WAPE, inventory, and cost are better."
        )

    st.markdown("<div class='section-kicker'>The decision</div>", unsafe_allow_html=True)
    st.subheader("What the model would do this week")
    st.caption(
        "Recommendations are computed from the latest 12-week quantile forecast. "
        "The dollar column is inventory value at target, not an order value."
    )
    top = sku_summary.sort_values("inventory_value_at_target", ascending=False).head(10).copy()
    top_view = top[
        [
            "sku",
            "description",
            "forecast_next_4w",
            "target_stock",
            "recommended_order_steady",
            "inventory_value_at_target",
            "risk_flag",
        ]
    ]
    st.dataframe(
        top_view,
        width="stretch",
        hide_index=True,
        column_config={
            "sku": st.column_config.TextColumn("SKU", width="small"),
            "description": st.column_config.TextColumn("Description", width="large"),
            "forecast_next_4w": st.column_config.NumberColumn("4-wk forecast", format="%.0f"),
            "target_stock": st.column_config.NumberColumn("Target stock", format="%.0f"),
            "recommended_order_steady": st.column_config.NumberColumn("Steady-state order", format="%.0f"),
            "inventory_value_at_target": st.column_config.NumberColumn("Capital at target", format="$%.0f"),
            "risk_flag": st.column_config.TextColumn("Risk flag", width="medium"),
        },
    )

    st.divider()
    left, right = st.columns([1.02, 0.98])
    with left:
        st.markdown("<div class='section-kicker'>Policy comparison</div>", unsafe_allow_html=True)
        st.subheader("Same service target, different forecast input")
        policy_view = inventory_metrics.copy()
        policy_view["fill_rate"] = policy_view["fill_rate"].map(lambda x: f"{x:.1%}")
        for column in ("avg_inventory_value", "stockout_cost", "total_cost", "cash_released_vs_baseline", "cost_savings_vs_baseline"):
            policy_view[column] = policy_view[column].map(money)
        st.dataframe(
            policy_view[
                [
                    "policy",
                    "fill_rate",
                    "avg_inventory_value",
                    "stockout_cost",
                    "total_cost",
                    "cash_released_vs_baseline",
                    "cost_savings_vs_baseline",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "policy": st.column_config.TextColumn("Policy", width="large"),
                "fill_rate": "Fill rate",
                "avg_inventory_value": "Avg. inventory",
                "stockout_cost": "Stockout cost",
                "total_cost": "Total cost",
                "cash_released_vs_baseline": "Cash released",
                "cost_savings_vs_baseline": "Cost savings",
            },
        )
        st.caption(
            "Status quo = seasonal-naive forecast with no explicit safety stock. "
            "The model policy uses the configured cycle-service target and a lead-time newsvendor buffer."
        )

    with right:
        st.markdown("<div class='section-kicker'>Cost stack</div>", unsafe_allow_html=True)
        st.subheader("Where the money goes")
        cost_long = inventory_metrics.melt(
            id_vars="policy",
            value_vars=["stockout_cost", "holding_cost", "order_cost"],
            var_name="Cost driver",
            value_name="Cost",
        )
        cost_long["Cost driver"] = cost_long["Cost driver"].map(
            {"stockout_cost": "Stockout (lost margin)", "holding_cost": "Holding", "order_cost": "Ordering"}
        )
        figure = px.bar(
            cost_long,
            x="policy",
            y="Cost",
            color="Cost driver",
            barmode="stack",
            color_discrete_sequence=[ROSE, AMBER, SLATE],
            labels={"policy": "", "Cost": "USD"},
        )
        figure.update_traces(hovertemplate="%{y:$,.0f}<extra></extra>")
        st.plotly_chart(style_figure(figure, 325), width="stretch")

    st.divider()
    st.markdown("<div class='section-kicker'>Robustness</div>", unsafe_allow_html=True)
    st.subheader("The service-level frontier")
    st.caption(
        "The operating point was not chosen to flatter the model. A 99% cycle-service target follows from the "
        "critical ratio (40% gross margin vs. roughly 2% annual holding cost). Lower targets release more cash but "
        "give back fill rate."
    )
    curve = sensitivity[sensitivity["policy"].str.startswith("SilkRoad Lens")].sort_values(
        "service_level"
    )
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=curve["service_level"],
            y=curve["fill_rate"],
            name="Fill rate",
            mode="lines+markers",
            line=dict(color=TEAL, width=3),
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=curve["service_level"],
            y=curve["avg_inventory_value"],
            name="Avg. inventory",
            mode="lines+markers",
            line=dict(color=AMBER, width=2, dash="dot"),
        ),
        secondary_y=True,
    )
    figure.add_trace(
        go.Scatter(
            x=curve["service_level"],
            y=curve["total_cost"],
            name="Total cost",
            mode="lines+markers",
            line=dict(color=ROSE, width=2, dash="dash"),
        ),
        secondary_y=True,
    )
    figure.update_xaxes(tickformat=".1%", title="Cycle service level")
    figure.update_yaxes(tickformat=".0%", title="Fill rate", secondary_y=False)
    figure.update_yaxes(tickprefix="$", tickformat=",.0f", title="USD", secondary_y=True)
    figure.add_vline(x=float(metadata["service_level"]), line_dash="dash", line_color=SLATE)
    st.plotly_chart(style_figure(figure, 400), width="stretch")

    st.markdown(
        f"""
        <div class="note">
        <b>How to read the result.</b> At the {metadata['service_level']:.1%} target, the model policy holds
        {money(model_policy['avg_inventory_value']) if model_policy is not None else '—'} of average inventory versus
        {money(baseline['avg_inventory_value']) if baseline is not None else '—'} for the status quo, while improving fill rate
        from {pct(baseline['fill_rate']) if baseline is not None else '—'} to {pct(model_policy['fill_rate']) if model_policy is not None else '—'}.
        That is a modeled working-capital release of {money(model_policy['cash_released_vs_baseline']) if model_policy is not None else '—'}
        and a total-cost change of {money(model_policy['cost_savings_vs_baseline']) if model_policy is not None else '—'}.
        These are simulated dollars under explicit assumptions, not an audited client result.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Forecast explorer
# ---------------------------------------------------------------------------
elif view == "Forecast explorer":
    hero(
        "Forecast explorer",
        "Inspect one SKU's demand history, the rolling-origin prediction, and the latest 12-week forecast interval.",
        "SKU-level evidence",
    )

    skus = sorted(panel["sku"].unique().tolist())
    selected_sku = st.selectbox(
        "SKU",
        skus,
        format_func=lambda sku: f"{sku} · {descriptions.get(sku, '')[:56]}",
    )
    folds = sorted(predictions["fold"].unique().tolist())
    selected_fold = st.selectbox("Backtest fold", folds, index=len(folds) - 1)

    sku_history = panel[panel["sku"] == selected_sku].sort_values("week")
    sku_latest = latest[latest["sku"] == selected_sku].sort_values("week")
    sku_pred = predictions[
        (predictions["sku"] == selected_sku)
        & (predictions["fold"] == selected_fold)
        & (predictions["model"] == best_model)
    ].sort_values("week")

    summary_row = sku_summary[sku_summary["sku"] == selected_sku]
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("SKU", selected_sku)
    col2.metric("Backtest WAPE", pct(float(summary_row["wape"].iloc[0])) if not summary_row.empty else "—")
    col3.metric("Bias", pct(float(summary_row["bias"].iloc[0])) if not summary_row.empty else "—")
    col4.metric("Next 4 weeks", f"{float(sku_latest['pred'].iloc[:4].sum()):,.0f} units" if not sku_latest.empty else "—")
    col5.metric("Capital at target", money(float(summary_row["inventory_value_at_target"].iloc[0])) if not summary_row.empty else "—")

    cutoff = pd.Timestamp(predictions[predictions["fold"] == selected_fold]["cutoff"].iloc[0])
    history_view = sku_history[sku_history["week"] >= sku_history["week"].max() - pd.Timedelta(weeks=64)]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=history_view["week"],
            y=history_view["demand"],
            mode="lines",
            name="Actual demand",
            line=dict(color=INK, width=2),
        )
    )
    if not sku_pred.empty:
        figure.add_trace(
            go.Scatter(
                x=sku_pred["week"],
                y=sku_pred["p90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=sku_pred["week"],
                y=sku_pred["p10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(15, 118, 110, 0.14)",
                name="Backtest P10–P90",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=sku_pred["week"],
                y=sku_pred["pred"],
                mode="lines+markers",
                name="Backtest forecast",
                line=dict(color=TEAL, width=2, dash="dash"),
            )
        )
    if not sku_latest.empty:
        figure.add_trace(
            go.Scatter(
                x=sku_latest["week"],
                y=sku_latest["p90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=sku_latest["week"],
                y=sku_latest["p10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(217, 119, 6, 0.16)",
                name="Latest P10–P90",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=sku_latest["week"],
                y=sku_latest["pred"],
                mode="lines+markers",
                name="Latest forecast",
                line=dict(color=AMBER, width=2.5),
            )
        )
    figure.add_vline(x=cutoff, line_dash="dot", line_color=SLATE, annotation_text="Backtest cutoff", annotation_position="top left")
    figure.add_vline(x=sku_history["week"].max(), line_dash="dot", line_color=TEAL, annotation_text="Latest actual", annotation_position="top right")
    figure.update_yaxes(title="Units per week", rangemode="tozero")
    st.plotly_chart(style_figure(figure, 455), width="stretch")

    left, right = st.columns([1.15, 0.85])
    with left:
        st.subheader("Latest 12-week forecast")
        display = sku_latest[["week", "horizon_step", "pred", "p10", "p90"]].copy()
        display["week"] = display["week"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            display,
            width="stretch",
            hide_index=True,
            column_config={
                "week": "Week",
                "horizon_step": "Horizon",
                "pred": st.column_config.NumberColumn("P50", format="%.0f"),
                "p10": st.column_config.NumberColumn("P10", format="%.0f"),
                "p90": st.column_config.NumberColumn("P90", format="%.0f"),
            },
        )
    with right:
        st.subheader("Planner note")
        if not summary_row.empty:
            row = summary_row.iloc[0]
            st.markdown(
                f"""
                <div class="note">
                <b>{selected_sku}</b> — {row['description']}<br><br>
                Recent average demand: <b>{row['avg_weekly_demand']:,.0f}</b> units/week<br>
                Lead time: <b>{int(row['lead_time_weeks'])} weeks</b><br>
                Reorder point: <b>{row['reorder_point']:,.0f}</b> units<br>
                Target stock: <b>{row['target_stock']:,.0f}</b> units<br>
                Capital at target: <b>{money(float(row['inventory_value_at_target']))}</b><br>
                Risk flag: <b>{row['risk_flag']}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.caption(
            "Backtest intervals come from the selected rolling-origin fold. "
            "The latest forecast is fitted on all visible history and starts after the last observed week."
        )


# ---------------------------------------------------------------------------
# Inventory planner
# ---------------------------------------------------------------------------
elif view == "Inventory planner":
    hero(
        "Inventory planner",
        "Stress the order policy, inspect capital at target, and export a planner-ready table. "
        "The service-level slider recalculates the buffer from the latest quantile forecast.",
        "Scenario workspace",
    )

    col1, col2 = st.columns([1.2, 2.8])
    with col1:
        service_pct = st.slider(
            "Cycle service level",
            min_value=90.0,
            max_value=99.5,
            value=float(metadata["service_level"]) * 100,
            step=0.5,
            format="%.1f%%",
        )
        service_level = service_pct / 100.0
        z_value = float(norm.ppf(service_level))
        st.caption(
            f"z = {z_value:.3f}. A cycle-service target is the probability of no stockout per replenishment cycle; "
            "realized fill rate is usually lower when demand is lumpy."
        )
    with col2:
        st.markdown(
            """
            <div class="warn">
            This is a steady-state planning view, not a re-run of the backtest. It uses the latest P10/P90
            intervals to approximate lead-time demand variability. The 12-week backtest remains the evidence
            for forecast quality; this view is for scenario exploration.
            </div>
            """,
            unsafe_allow_html=True,
        )

    rows = []
    for sku, group in latest.groupby("sku", sort=False):
        group = group.sort_values("horizon_step")
        if group.empty:
            continue
        lead_time = int(max(1, min(int(group["lead_time_weeks"].iloc[0]), len(group))))
        lead = group.iloc[:lead_time]
        lead_mean = float(lead["pred"].sum())
        lead_sigma = float(
            np.sqrt(np.sum(sigma_from_interval(lead["p10"], lead["p90"]) ** 2))
        )
        safety = z_value * lead_sigma
        reorder_point = lead_mean + safety
        review = float(group["pred"].iloc[0])
        target = reorder_point + review
        order = max(0.0, target - lead_mean)
        unit_price = float(group["unit_price"].iloc[0])
        unit_cost = unit_price * (1 - float(metadata["gross_margin"]))
        summary = sku_summary[sku_summary["sku"] == sku]
        rows.append(
            {
                "sku": sku,
                "description": descriptions.get(sku, ""),
                "lead_time_weeks": lead_time,
                "forecast_next_4w": float(group["pred"].iloc[:4].sum()),
                "lead_time_demand": lead_mean,
                "safety_stock": safety,
                "reorder_point": reorder_point,
                "target_stock": target,
                "recommended_order": order,
                "unit_cost": unit_cost,
                "inventory_value_at_target": target * unit_cost,
                "risk_flag": summary["risk_flag"].iloc[0] if not summary.empty else "normal",
                "backtest_wape": float(summary["wape"].iloc[0]) if not summary.empty else np.nan,
            }
        )
    planner = pd.DataFrame(rows).sort_values("inventory_value_at_target", ascending=False)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Capital at target", money(float(planner["inventory_value_at_target"].sum())))
    col2.metric("Steady-state order", f"{planner['recommended_order'].sum():,.0f} units")
    col3.metric("Safety stock", f"{planner['safety_stock'].sum():,.0f} units")
    col4.metric("High-capital SKUs", int((planner["risk_flag"].str.contains("high capital")).sum()))

    st.dataframe(
        planner,
        width="stretch",
        hide_index=True,
        column_config={
            "sku": st.column_config.TextColumn("SKU", width="small"),
            "description": st.column_config.TextColumn("Description", width="large"),
            "lead_time_weeks": st.column_config.NumberColumn("Lead", format="%d wk"),
            "forecast_next_4w": st.column_config.NumberColumn("4-wk fcst", format="%.0f"),
            "lead_time_demand": st.column_config.NumberColumn("Lead-time demand", format="%.0f"),
            "safety_stock": st.column_config.NumberColumn("Safety stock", format="%.0f"),
            "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
            "target_stock": st.column_config.NumberColumn("Target stock", format="%.0f"),
            "recommended_order": st.column_config.NumberColumn("Order now", format="%.0f"),
            "unit_cost": st.column_config.NumberColumn("Unit cost", format="$%.2f"),
            "inventory_value_at_target": st.column_config.NumberColumn("Capital", format="$%.0f"),
            "risk_flag": st.column_config.TextColumn("Risk", width="medium"),
            "backtest_wape": st.column_config.NumberColumn("WAPE", format="%.1%"),
        },
    )
    st.download_button(
        "Download planner table (CSV)",
        data=planner.to_csv(index=False).encode("utf-8"),
        file_name=f"silkroad_lens_planner_{service_pct:.1f}pct.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Model quality
# ---------------------------------------------------------------------------
elif view == "Corridor stress test":
    show_corridor(predictions, panel, ROOT)
elif view == "Model quality":
    hero(
        "Model quality",
        "A complex model only earns its place if it beats simple baselines out of sample. "
        "This view shows the rolling-origin evidence, calibration, and failure modes.",
        "Evaluation",
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best model", best_model)
    col2.metric(
        "WAPE",
        pct(best_row["wape"]),
        f"{wape_improvement:.1%} lower than seasonal naive",
        delta_color="off",
    )
    col3.metric("MASE", f"{best_row['mase']:.2f}")
    col4.metric("80% interval coverage", pct(best_row["coverage_80"]), "target 80%")

    left, right = st.columns(2)
    with left:
        st.subheader("Point accuracy")
        metric_view = forecast_metrics.sort_values("wape").copy()
        figure = px.bar(
            metric_view,
            x="wape",
            y="model",
            orientation="h",
            color="model",
            color_discrete_sequence=[TEAL, TEAL_LIGHT, SLATE, AMBER],
            labels={"wape": "WAPE (lower is better)", "model": ""},
            text=metric_view["wape"].map(lambda x: f"{x:.1%}"),
        )
        figure.update_traces(textposition="outside")
        figure.update_xaxes(tickformat=".0%", range=[0, float(metric_view["wape"].max()) * 1.18])
        figure.update_layout(showlegend=False)
        st.plotly_chart(style_figure(figure, 350), width="stretch")

    with right:
        st.subheader("Interval calibration")
        coverage = forecast_metrics.dropna(subset=["coverage_80"]).sort_values("coverage_80")
        figure = px.bar(
            coverage,
            x="coverage_80",
            y="model",
            orientation="h",
            color="model",
            color_discrete_sequence=[TEAL, TEAL_LIGHT, SLATE, AMBER],
            labels={"coverage_80": "Empirical 80% coverage", "model": ""},
            text=coverage["coverage_80"].map(lambda x: f"{x:.1%}"),
        )
        figure.update_traces(textposition="outside")
        figure.add_vline(x=0.8, line_dash="dash", line_color=ROSE, annotation_text="Target 80%")
        figure.update_xaxes(tickformat=".0%", range=[0, 1.0])
        figure.update_layout(showlegend=False)
        st.plotly_chart(style_figure(figure, 350), width="stretch")

    st.subheader("Rolling-origin results by fold")
    fold_table = (
        predictions.groupby(["fold", "model"], as_index=False)
        .apply(
            lambda frame: pd.Series(
                {
                    "wape": np.sum(np.abs(frame["actual"] - frame["pred"]))
                    / max(np.sum(np.abs(frame["actual"])), 1e-9),
                    "bias": np.sum(frame["pred"] - frame["actual"])
                    / max(np.sum(frame["actual"]), 1e-9),
                    "n": len(frame),
                }
            ),
            include_groups=False,
        )
        .sort_values(["fold", "wape"])
    )
    fold_table["cutoff"] = fold_table["fold"].map(
        predictions.groupby("fold")["cutoff"].first().dt.strftime("%Y-%m-%d")
    )
    st.dataframe(
        fold_table[["fold", "cutoff", "model", "n", "wape", "bias"]],
        width="stretch",
        hide_index=True,
        column_config={
            "fold": st.column_config.NumberColumn("Fold", format="%d"),
            "cutoff": "Cutoff",
            "model": "Model",
            "n": "Rows",
            "wape": st.column_config.NumberColumn("WAPE", format="%.1%"),
            "bias": st.column_config.NumberColumn("Bias", format="%.1%"),
        },
    )

    st.subheader("Where the model struggles")
    worst = sku_summary.dropna(subset=["wape"]).sort_values("wape", ascending=False).head(12).copy()
    worst_view = worst[["sku", "description", "avg_weekly_demand", "wape", "bias", "risk_flag"]]
    st.dataframe(
        worst_view,
        width="stretch",
        hide_index=True,
        column_config={
            "sku": st.column_config.TextColumn("SKU", width="small"),
            "description": st.column_config.TextColumn("Description", width="large"),
            "avg_weekly_demand": st.column_config.NumberColumn("Avg. demand", format="%.0f"),
            "wape": st.column_config.NumberColumn("WAPE", format="%.1%"),
            "bias": st.column_config.NumberColumn("Bias", format="%.1%"),
            "risk_flag": "Risk",
        },
    )
    st.caption(
        "High-WAPE SKUs are usually intermittent or promotion-driven. They are candidates for a separate "
        "intermittent-demand model, not for silent inclusion in a global average."
    )


# ---------------------------------------------------------------------------
# Method & data
# ---------------------------------------------------------------------------
else:
    hero(
        "Method & data",
        "What is measured, what is modeled, and what is assumed. The distinction matters when a forecast becomes a purchase order.",
        "Reproducibility",
    )

    left, right = st.columns([1.3, 0.7])
    with left:
        st.subheader("Pipeline")
        st.markdown(
            """
```text
UCI Online Retail II (real transactions)
        │
        ▼
clean → weekly SKU panel → leakage-safe features
        │
        ├── seasonal naive / moving average / drift
        ├── quantile gradient boosting (P10/P50/P90)
        └── split-conformal calibration
                    │
                    ▼
rolling-origin backtest (3 folds × 12 weeks)
                    │
                    ├── WAPE / MASE / bias / pinball / coverage
                    └── lead-time newsvendor simulation
                                │
                                ▼
                    Streamlit planner cockpit
```
            """
        )
        st.subheader("Data")
        st.markdown(
            f"""
- **Source:** UCI Online Retail II, a UK-registered online giftware retailer, transactions from
  **{metadata['date_start']} to {metadata['date_end']}**.
- **Panel:** {metadata['n_skus']} top-revenue SKUs with at least 80 weeks of history and 1,000 units of demand.
- **Frequency:** weekly, Monday-start buckets.
- **Target:** units sold per SKU per week.
- **License:** CC BY 4.0. Citation: Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository,
  DOI 10.24432/C5CG6D.
- **Benchmark caveat:** this is a UK retailer, not a Chinese cross-border seller. It is used as a public,
  reproducible demand benchmark. The decision logic transfers; the dollar results do not.
            """
        )
        st.subheader("Forecasting")
        st.markdown(
            """
- A **single global model** across SKUs, with lagged demand, rolling means and volatility, calendar
  seasonality, price, lead time, and static SKU statistics.
- **Quantile loss** at P10, P50, and P90; predictions are sorted to prevent quantile crossing.
- **Split-conformal** adjustment learned on the last 12 weeks of each training window.
- **Recursive** 12-week prediction: the median forecast is fed back as history, while intervals are retained.
- Baselines are evaluated on exactly the same cutoffs and rows.
            """
        )
        st.subheader("Inventory model")
        st.markdown(
            f"""
- Periodic review, order-up-to policy with a {metadata['service_level']:.1%} cycle-service target.
- Lead-time demand and variance aggregated from the forecast horizon.
- Costs: {metadata['gross_margin']:.0%} gross margin, {metadata['holding_cost_rate']:.0%} annual holding cost,
  ${metadata['order_cost']:,.0f} per order, lost margin on unmet demand.
- Status quo is a seasonal-naive forecast with no explicit safety stock.
- The service level is a **choice**, not a prediction. The sensitivity report shows the frontier.
            """
        )

    with right:
        st.subheader("Measured vs. modeled")
        st.markdown(
            """
<div class="note">
<b>Measured</b><br>
WAPE, MASE, bias, pinball loss, interval coverage, fill rate, units, and simulated costs from the public panel.
</div>
<br>
<div class="warn">
<b>Assumed</b><br>
Margin, holding-cost rate, order cost, lead time, initial inventory, and the stationarity of the cost regime.
These are planning assumptions, not accounting truth.
</div>
<br>
<div class="warn">
<b>Not claimed</b><br>
No live seller pilot, no audited savings, no claim that UCI demand equals Chinese cross-border demand.
</div>
            """,
            unsafe_allow_html=True,
        )
        st.subheader("Reproduce")
        st.code(
            "$env:PYTHONPATH='src'\n"
            "python -m silkroad_lens.data.load --config configs/base.yaml --force\n"
            "python -m silkroad_lens.pipeline --config configs/base.yaml\n"
            "streamlit run src/silkroad_lens/app.py",
            language="powershell",
        )
        st.caption(
            f"Generated {metadata['generated_at']}. Best model: {metadata['best_model']} "
            f"(WAPE {metadata['best_wape']:.1%})."
        )

    st.divider()
    st.subheader("Failure modes and next steps")
    st.markdown(
        """
- **Structural breaks:** a new marketplace algorithm, tariff, or port closure can invalidate lag relationships.
- **Promotion blindness:** the public benchmark has no reliable promotion calendar; the synthetic generator does,
  but synthetic results are not evidence of real-world lift.
- **Lumpy demand:** global quantile models can underperform intermittent-demand methods on slow movers.
- **Single-echelon:** the current simulator ignores multi-warehouse allocation, MOQs, and container constraints.
- **Next:** add a promotion/event feature layer, empirical residual bootstrapping, and a multi-warehouse
  allocation scenario before any live pilot.
        """
    )
