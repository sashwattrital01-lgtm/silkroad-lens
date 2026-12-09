"""Interactive purchase planning and review."""

from __future__ import annotations

import hashlib

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from silkroad_lens.optimization.purchase import (
    DEMO_BUDGET,
    demo_inputs,
    max_extra_weeks,
    purchase_plan,
)


@st.cache_data(max_entries=32, show_spinner=False)
def _plan(latest, inputs, budget, service, delay):
    return purchase_plan(latest, inputs, budget=budget, service_level=service, extra_weeks=delay)


def show_purchase_planner(latest: pd.DataFrame, descriptions: dict, metadata: dict) -> None:
    st.title("Purchase planner")
    st.caption(
        f"Forecast snapshot {metadata['date_end']} · "
        "Allocate your buying budget across SKUs and review the gaps before ordering."
    )
    if latest.empty or max_extra_weeks(latest) < 0:
        st.warning(
            "This snapshot needs a full lead-time forecast plus one review week to build a plan."
        )
        return

    defaults = demo_inputs(latest, float(metadata["gross_margin"]))
    with st.form("purchase-settings", border=True):
        st.subheader("Order settings")
        cash, lead, buffer = st.columns(3)
        budget = cash.number_input(
            "Purchase budget (CU)", min_value=0.0, value=DEMO_BUDGET, step=100.0
        )
        extra_weeks = lead.selectbox(
            "Extra transit weeks", list(range(min(4, max_extra_weeks(latest)) + 1))
        )
        service_pct = buffer.number_input(
            "Safety-stock setting (%)",
            min_value=50.01,
            max_value=99.99,
            value=float(metadata["service_level"]) * 100,
            step=0.5,
            help="Sets the demand buffer. It is separate from the achieved fill rate in a replay.",
        )
        with st.expander("Edit stock and supplier inputs"):
            st.caption(
                "Example stock is 70% of forecast demand during the original lead time. "
                "The example supplier uses 12-unit packs and a 24-unit minimum. Enter your own "
                "position, including inbound stock expected before a new order can arrive."
            )
            inputs = st.data_editor(
                defaults,
                key="sku-inputs",
                hide_index=True,
                disabled=["sku"],
                column_config={
                    "sku": "SKU",
                    "on_hand": st.column_config.NumberColumn("On hand", min_value=0, step=1),
                    "inbound": st.column_config.NumberColumn(
                        "Inbound by receipt", min_value=0, step=1
                    ),
                    "backorders": st.column_config.NumberColumn("Backorders", min_value=0, step=1),
                    "pack_size": st.column_config.NumberColumn("Pack size", min_value=1, step=1),
                    "minimum_order": st.column_config.NumberColumn(
                        "Minimum order", min_value=0, step=1
                    ),
                    "unit_cost": st.column_config.NumberColumn(
                        "Unit cost (CU)", min_value=0.01, step=0.01
                    ),
                },
            )
        st.form_submit_button("Update purchase plan", type="primary")
    service = service_pct / 100
    with st.spinner("Allocating the purchase budget…"):
        try:
            plan = _plan(latest, inputs, budget, service, extra_weeks)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
            return

    spend = plan["purchase_value"].sum()
    gap = int(plan["gap_units"].sum())
    remaining = int(plan["remaining_gap"].sum())
    buys = int(plan["buy_units"].gt(0).sum())
    at_risk = int(plan["pre_receipt_gap"].gt(0).sum())
    st.subheader("Purchase plan")
    st.caption("CU means benchmark currency units. Editable inputs start with a worked example.")
    with st.container(key="plan-summary", horizontal=True):
        st.metric("Planned spend", f"{spend:,.2f} CU", border=True)
        st.metric("Budget remaining", f"{budget - spend:,.2f} CU", border=True)
        st.metric("SKUs to order", f"{buys} / {len(plan)}", border=True)
        st.metric("Units below target", f"{remaining:,}", border=True)
    if gap == 0:
        st.success("The current stock position covers the planning targets.")
    elif buys == 0:
        st.info("The budget and supplier constraints yielded an empty order.")
    if at_risk:
        st.warning(
            f"{at_risk} SKUs have a projected shortage before a new order could arrive. "
            "Review their inbound timing separately."
        )

    plan = plan.assign(product=plan["sku"].map(descriptions).fillna(""))
    shortfalls = plan.nlargest(6, "remaining_gap").query("remaining_gap > 0")
    if not shortfalls.empty:
        st.subheader("Largest remaining gaps")
        fig = go.Figure(
            go.Bar(
                x=shortfalls["remaining_gap"],
                y=shortfalls["sku"],
                orientation="h",
                marker_color="#B45309",
                customdata=shortfalls["product"],
                hovertemplate="%{y} · %{customdata}<br>%{x:,} units<extra></extra>",
            )
        )
        fig.update_layout(
            height=250,
            margin={"t": 8, "l": 12, "r": 20, "b": 8},
            xaxis_title="Units below target",
            yaxis={"type": "category", "autorange": "reversed"},
        )
        st.plotly_chart(fig, width="stretch")
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    selection = left.selectbox(
        "Show SKUs", ["All SKUs", "Order lines", "Remaining gaps", "Before-receipt risks"]
    )
    export = plan.assign(
        purchase_budget=budget,
        service_level=service,
        extra_transit_weeks=extra_weeks,
        forecast_snapshot=metadata["date_end"],
    ).to_csv(index=False)
    export_key = hashlib.sha256(export.encode()).hexdigest()[:16]
    right.download_button(
        "Download purchase plan",
        export,
        key=f"purchase-export-{export_key}",
        file_name="silkroad-purchase-plan.csv",
        mime="text/csv",
        on_click="ignore",
    )
    matching = {
        "All SKUs": plan["sku"].notna(),
        "Order lines": plan["buy_units"].gt(0),
        "Remaining gaps": plan["remaining_gap"].gt(0),
        "Before-receipt risks": plan["pre_receipt_gap"].gt(0),
    }
    review_columns = {
        "sku": "SKU",
        "product": "Product",
        "lead_weeks": "Lead weeks",
        "stock_position": "Stock position",
        "target_units": "Target",
        "buy_units": "Buy units",
        "purchase_value": "Spend (CU)",
        "remaining_gap": "Units below target",
        "pre_receipt_gap": "Gap before receipt",
        "excess_units": "Pack excess",
    }
    reviewed = plan.loc[matching[selection], list(review_columns)]
    if reviewed.empty:
        st.info("No SKUs match this filter.")
    else:
        st.dataframe(reviewed.rename(columns=review_columns), hide_index=True, width="stretch")
    with st.expander("How the allocation works"):
        st.markdown(
            "The target covers forecast demand through lead time and one weekly review, "
            "plus safety stock estimated from the P10–P90 interval. Stock position adds on-hand "
            "and eligible inbound units, then subtracts backorders. The solver covers as much of the "
            "remaining target as possible, weighted by modelled unit margin. It respects the budget, "
            "pack sizes and minimum order quantities. The CSV includes the full input and calculation "
            "trail for supplier review."
        )
