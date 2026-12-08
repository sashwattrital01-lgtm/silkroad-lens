"""Planner controls for the China-to-Europe lead-time scenario."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from silkroad_lens.config import Config
from silkroad_lens.optimization.corridor import PRESETS, choose_policy, compare_corridor


@st.cache_data(show_spinner=False, max_entries=32)
def _replay(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    config: Config,
    delay: int,
    service: float,
) -> pd.DataFrame:
    return compare_corridor(predictions, panel, config, delay, service)


def show_corridor(predictions: pd.DataFrame, panel: pd.DataFrame, root: Path) -> None:
    config = Config.load(root / "configs/base.yaml", root=root)
    st.title("China–Europe shipping delay")
    st.caption(
        "A planning scenario on the loaded retail benchmark. Compare keeping the original "
        "lead time in the reorder settings with updating it after a disruption."
    )
    a, b, c = st.columns(3)
    delay = a.select_slider(
        "Extra transit weeks",
        options=PRESETS,
        value=2,
        help="Applies to all orders placed during each replay.",
    )
    levels = sorted({config.inventory.service_level, *config.inventory.sensitivity_levels})
    service = b.selectbox(
        "Safety stock setting",
        levels,
        index=levels.index(config.inventory.service_level),
        format_func=lambda level: f"{level:.1%}",
        help="Probability used to size the buffer. Achieved fill is measured separately.",
    )
    floor = (
        c.slider(
            "Minimum fill in every fold (%)",
            min_value=50,
            max_value=100,
            value=85,
            help="Minimum share of observed demand filled in each backtest window.",
        )
        / 100
    )
    with st.spinner("Replaying the inventory policies…"):
        comparison = _replay(predictions, panel, config, delay, service)
    selected = choose_policy(comparison, floor)
    if selected is None:
        best_fill = comparison["worst_fold_fill_rate"].max()
        message = "No tested policy met this fill floor in every fold."
        if pd.notna(best_fill):
            message += f" The highest worst-fold fill was {best_fill:.1%}."
        st.warning(message)
    else:
        st.success(
            f"Lowest modeled cost at this fill floor · {selected['plan']} · {selected['policy']}"
        )
        left, center, right = st.columns(3)
        left.metric("Worst fold fill", f"{selected['worst_fold_fill_rate']:.1%}")
        center.metric("Replay cost", f"{selected['total_cost']:,.0f}")
        right.metric("Average committed stock value", f"{selected['avg_committed_capital']:,.0f}")

    st.subheader("Cost and service by policy")
    plot = comparison.assign(worst_fill_pct=comparison["worst_fold_fill_rate"] * 100)
    fig = px.scatter(
        plot,
        x="worst_fill_pct",
        y="total_cost",
        color="plan",
        hover_name="policy",
        hover_data=["avg_on_hand", "avg_in_transit"],
        labels={
            "worst_fill_pct": "Worst fold fill (%)",
            "total_cost": "Replay cost",
            "plan": "Lead-time plan",
            "policy": "Policy",
            "avg_on_hand": "On-hand",
            "avg_in_transit": "In transit",
        },
        color_discrete_sequence=["#64748B", "#0F766E"],
    )
    fig.update_traces(marker={"size": 13})
    fig.add_vline(x=floor * 100, line_dash="dash", line_color="#D97706")
    fig.update_layout(
        height=360,
        margin={"t": 42, "b": 10},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Dashed line shows your minimum fill. Costs sum across the replay windows. "
        "Stock values are averaged across windows and use benchmark currency units."
    )
    columns = {
        "plan": "Lead-time plan",
        "policy": "Policy",
        "fill_rate": "Overall fill",
        "worst_fold_fill_rate": "Worst fold fill",
        "total_cost": "Replay cost",
        "avg_on_hand": "On-hand value",
        "avg_in_transit": "In-transit value",
        "avg_committed_capital": "Committed value",
    }
    display = comparison[list(columns)].rename(columns=columns)
    for label in ("Overall fill", "Worst fold fill"):
        display[label] = display[label].map(lambda fill: "—" if pd.isna(fill) else f"{fill:.1%}")
    st.dataframe(display.round(0), hide_index=True, width="stretch")
    st.download_button(
        "Download scenario results",
        comparison.assign(minimum_fold_fill=floor).to_csv(index=False),
        file_name=f"silkroad-delay-{delay}w.csv",
        mime="text/csv",
    )
    with st.expander("Scenario assumptions"):
        st.markdown(
            "- Matched demand, opening stock and receipt delays for every policy.\n"
            "- The delay is a scenario input. Starting inventory uses recent demand "
            "and the original lead time. The starting pipeline is empty.\n"
            "- Policies pay fixed ordering costs when an order is placed. The simulator "
            "counts stockout and on-hand holding costs within the replay window. "
            "In-transit inventory is valued at assumed unit cost.\n"
            "- Delays are inspired by historical Asia–Europe rerouting. "
            "The model uses no shipment-level or freight-rate observations."
        )
        st.link_button(
            "IMF historical shipping context",
            "https://www.imf.org/en/Blogs/Articles/2024/03/07/Red-Sea-Attacks-Disrupt-Global-Trade",
        )
