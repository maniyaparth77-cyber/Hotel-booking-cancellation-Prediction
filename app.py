"""AI-Powered Hotel Booking Cancellation Analytics & Prediction Dashboard."""

from __future__ import annotations

import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import (
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MONTH_ORDER,
    TARGET_COL,
    engineer_features,
    get_data_quality_summary,
    load_raw_data,
    prepare_analytics_df,
)
from src.history_utils import append_prediction, clear_history, load_history

# ---------------------------------------------------------------------------
# Page Config & Palette
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Hotel Booking Cancellation Analytics & AI Predictor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "primary": "#2563EB",
    "teal": "#0F766E",
    "kept": "#10B981",
    "canceled": "#EF4444",
    "amber": "#F59E0B",
    "slate": "#64748B",
    "indigo": "#4F46E5",
}

PLOTLY_TEMPLATE = "plotly_white"

st.markdown(
    """
    <style>
        /* Layout polish */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0F766E 100%);
            color: #F8FAFC;
            padding: 1.6rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
        }
        .hero-card h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-card p {
            margin: 0;
            font-size: 0.98rem;
            color: #E2E8F0;
            line-height: 1.5;
        }
        /* KPI cards */
        .kpi-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
            margin-bottom: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
        }
        /* Prediction result banner */
        .result-banner {
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            border-left: 6px solid #2563EB;
            background: rgba(37, 99, 235, 0.06);
            margin-bottom: 1rem;
        }
        .result-high {
            border-left-color: #EF4444;
            background: rgba(239, 68, 68, 0.08);
        }
        .result-mod {
            border-left-color: #F59E0B;
            background: rgba(245, 158, 11, 0.10);
        }
        .result-low {
            border-left-color: #10B981;
            background: rgba(16, 185, 129, 0.08);
        }
        .risk-pill {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-left: 0.5rem;
        }
        /* Subtle divider header */
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            margin: 0.6rem 0 0.5rem 0;
        }
        /* Sidebar spacing */
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading hotel_bookings.csv...")
def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df_raw = load_raw_data(DATA_PATH)
    df_analytics = prepare_analytics_df(df_raw)
    dq = get_data_quality_summary(df_raw)
    return df_raw, df_analytics, dq


@st.cache_resource(show_spinner="Loading trained ML pipeline...")
def load_model_and_metrics() -> tuple[object | None, dict | None]:
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    metrics = None
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model, metrics


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def render_kpi(label: str, value: str, sub: str = "", accent: str | None = None) -> None:
    color_style = f"color: {accent};" if accent else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="{color_style}">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=20, r=20, t=48, b=20),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#F8FAFC"),
    )
    return fig


def risk_profile(prob_pct: float) -> tuple[str, str, str]:
    """Return (label, color_hex, css_class) for a cancellation probability percentage."""
    if prob_pct >= 75:
        return "Critical Risk", "#DC2626", "result-high"
    if prob_pct >= 50:
        return "High Risk", "#EF4444", "result-high"
    if prob_pct >= 25:
        return "Moderate Risk", "#F59E0B", "result-mod"
    return "Low Risk", "#10B981", "result-low"


def apply_filters(df: pd.DataFrame, hotels: list[str], years: list[int], segments: list[str], customers: list[str]) -> pd.DataFrame:
    mask = (
        df["hotel"].isin(hotels)
        & df["arrival_date_year"].isin(years)
        & df["market_segment"].isin(segments)
        & df["customer_type"].isin(customers)
    )
    return df.loc[mask]


# ---------------------------------------------------------------------------
# Load Assets
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"Dataset not found at `{DATA_PATH}`. Please place `hotel_bookings.csv` in the project root.")
    st.stop()

df_raw, df_all, dq_summary = load_dataset()
model_pipeline, model_metrics = load_model_and_metrics()

# ---------------------------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏨 Hotel Cancellation AI")
    st.caption("Analytics Dashboard & ML Predictor")
    page = st.radio(
        "Navigate",
        [
            "Home Dashboard",
            "Visual Analytics",
            "Predict Cancellation",
            "Model Performance",
            "Prediction History",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    if page in ("Home Dashboard", "Visual Analytics"):
        st.markdown("### Dashboard Filters")
        all_hotels = sorted(df_all["hotel"].unique().tolist())
        sel_hotels = st.multiselect("Hotel Type", all_hotels, default=all_hotels)

        all_years = sorted(df_all["arrival_date_year"].unique().tolist())
        sel_years = st.multiselect("Arrival Year", all_years, default=all_years)

        all_segments = sorted(df_all["market_segment"].unique().tolist())
        sel_segments = st.multiselect("Market Segment", all_segments, default=all_segments)

        all_customers = sorted(df_all["customer_type"].unique().tolist())
        sel_customers = st.multiselect("Customer Type", all_customers, default=all_customers)

        df_filtered = apply_filters(df_all, sel_hotels, sel_years, sel_segments, sel_customers)
        st.caption(f"Showing **{len(df_filtered):,}** of **{len(df_all):,}** bookings")
    else:
        df_filtered = df_all

    st.markdown("---")
    if model_metrics:
        best_m = model_metrics["models"][model_metrics["best_model_name"]]
        st.success(
            f"**Model Ready:** {model_metrics['best_model_name']}\n\n"
            f"ROC-AUC: **{best_m['roc_auc']:.3f}** | F1: **{best_m['f1_score']:.3f}**"
        )
    else:
        st.warning("Model not trained yet. Run `python src/train_model.py` to generate model artifacts.")


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
if page == "Home Dashboard":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Hotel Booking Cancellation Analytics & AI System</h1>
            <p>
                Interactive business intelligence dashboard and leakage-free Machine Learning predictor
                powered by your real <strong>hotel_bookings.csv</strong> dataset (119,390 records, 2015–2017).
                Use sidebar filters to slice trends dynamically, or open <strong>Predict Cancellation</strong> to score live bookings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df_filtered.empty:
        st.warning("No bookings match the current sidebar filters. Please select at least one option per filter.")
        st.stop()

    total_bookings = len(df_filtered)
    canceled_bookings = int(df_filtered[TARGET_COL].sum())
    kept_bookings = total_bookings - canceled_bookings
    cancel_rate = (canceled_bookings / total_bookings) * 100.0
    avg_lead = float(df_filtered["lead_time"].mean())
    valid_adr = df_filtered.loc[(df_filtered["adr"] >= 0) & (df_filtered["adr"] <= 1000), "adr"]
    avg_adr = float(valid_adr.mean()) if not valid_adr.empty else 0.0
    kept_revenue = float(df_filtered["estimated_revenue"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("Total Bookings", f"{total_bookings:,}", f"{kept_bookings:,} kept stays")
    with c2:
        render_kpi("Canceled", f"{canceled_bookings:,}", "is_canceled = 1", COLORS["canceled"])
    with c3:
        render_kpi("Cancellation Rate", f"{cancel_rate:.2f}%", "Filtered selection", COLORS["amber"] if cancel_rate >= 35 else COLORS["kept"])
    with c4:
        render_kpi("Avg Lead Time", f"{avg_lead:.1f} days", "Advance booking window", COLORS["primary"])
    with c5:
        render_kpi("Avg Daily Rate", f"€{avg_adr:.2f}", f"Est. kept rev: €{kept_revenue/1e6:.2f}M", COLORS["teal"])

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    # Row 1: Monthly Volume & Cancel Rate + Hotel Split
    col_left, col_right = st.columns([1.65, 1])
    with col_left:
        monthly = (
            df_filtered.groupby("arrival_date_month", observed=True)
            .agg(
                total=(TARGET_COL, "count"),
                canceled=(TARGET_COL, "sum"),
            )
            .reset_index()
        )
        monthly["kept"] = monthly["total"] - monthly["canceled"]
        monthly["cancel_rate"] = np.where(monthly["total"] > 0, monthly["canceled"] / monthly["total"] * 100, 0)

        fig_m = go.Figure()
        fig_m.add_bar(
            x=monthly["arrival_date_month"],
            y=monthly["kept"],
            name="Not Canceled",
            marker_color=COLORS["kept"],
        )
        fig_m.add_bar(
            x=monthly["arrival_date_month"],
            y=monthly["canceled"],
            name="Canceled",
            marker_color=COLORS["canceled"],
        )
        fig_m.add_scatter(
            x=monthly["arrival_date_month"],
            y=monthly["cancel_rate"],
            name="Cancellation Rate (%)",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color=COLORS["primary"], width=3),
            marker=dict(size=7),
        )
        fig_m.update_layout(
            title="Monthly Booking Volume & Cancellation Rate",
            barmode="stack",
            xaxis_title="Arrival Month",
            yaxis_title="Bookings",
            yaxis2=dict(title="Cancel Rate (%)", overlaying="y", side="right", range=[0, 100], showgrid=False),
        )
        st.plotly_chart(style_fig(fig_m, 400), width="stretch")

    with col_right:
        hotel_grp = (
            df_filtered.groupby("hotel")
            .agg(total=(TARGET_COL, "count"), canceled=(TARGET_COL, "sum"))
            .reset_index()
        )
        hotel_grp["cancel_rate"] = hotel_grp["canceled"] / hotel_grp["total"] * 100
        hotel_grp["kept"] = hotel_grp["total"] - hotel_grp["canceled"]

        fig_h = px.bar(
            hotel_grp,
            x="hotel",
            y=["kept", "canceled"],
            title="Bookings by Hotel Type",
            labels={"value": "Bookings", "hotel": "Hotel", "variable": "Status"},
            color_discrete_map={"kept": COLORS["kept"], "canceled": COLORS["canceled"]},
            barmode="group",
            text_auto=",",
        )
        fig_h.for_each_trace(lambda t: t.update(name="Not Canceled" if t.name == "kept" else "Canceled"))
        st.plotly_chart(style_fig(fig_h, 400), width="stretch")

    # Row 2: Deposit Type, Market Segment, Project & ML Snapshot
    r2_c1, r2_c2, r2_c3 = st.columns([1, 1.2, 1])
    with r2_c1:
        dep = (
            df_filtered.groupby("deposit_type")
            .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
            .reset_index()
        )
        dep["rate_pct"] = dep["rate"] * 100
        fig_d = px.bar(
            dep.sort_values("rate_pct", ascending=True),
            x="rate_pct",
            y="deposit_type",
            orientation="h",
            title="Cancellation Rate by Deposit Type",
            labels={"rate_pct": "Cancel Rate (%)", "deposit_type": ""},
            text=dep.sort_values("rate_pct", ascending=True)["rate_pct"].map(lambda v: f"{v:.1f}%"),
            color="rate_pct",
            color_continuous_scale="RdYlGn_r",
            range_color=[0, 100],
        )
        fig_d.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_d, 310), width="stretch")

    with r2_c2:
        mkt = (
            df_filtered.groupby("market_segment")
            .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
            .reset_index()
        )
        mkt["rate_pct"] = mkt["rate"] * 100
        mkt = mkt.sort_values("total", ascending=False)
        fig_mkt = px.bar(
            mkt,
            x="market_segment",
            y="rate_pct",
            color="rate_pct",
            title="Cancellation Rate by Market Segment",
            labels={"market_segment": "Segment", "rate_pct": "Cancel Rate (%)"},
            color_continuous_scale="Blues",
            text=mkt["rate_pct"].map(lambda v: f"{v:.1f}%"),
        )
        fig_mkt.update_layout(coloraxis_showscale=False, xaxis_tickangle=-25)
        st.plotly_chart(style_fig(fig_mkt, 310), width="stretch")

    with r2_c3:
        st.markdown("<div class='section-title'>ML Model Snapshot</div>", unsafe_allow_html=True)
        if model_metrics:
            best_name = model_metrics["best_model_name"]
            bm = model_metrics["models"][best_name]
            prep = model_metrics["preprocessing_stats"]
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Active Classifier</div>
                    <div class="kpi-value" style="font-size:1.25rem; color:{COLORS['primary']};">{best_name}</div>
                    <div class="kpi-sub" style="margin-bottom:0.75rem;">Trained on {prep['after_cleaning_rows']:,} deduplicated, cleaned bookings</div>
                    <table style="width:100%; font-size:0.86rem; border-collapse:collapse;">
                        <tr><td style="padding:3px 0;"><b>ROC-AUC</b></td><td style="text-align:right;">{bm['roc_auc']:.4f}</td></tr>
                        <tr><td style="padding:3px 0;"><b>Accuracy</b></td><td style="text-align:right;">{bm['accuracy']*100:.2f}%</td></tr>
                        <tr><td style="padding:3px 0;"><b>F1-Score</b></td><td style="text-align:right;">{bm['f1_score']:.4f}</td></tr>
                        <tr><td style="padding:3px 0;"><b>Precision</b></td><td style="text-align:right;">{bm['precision']:.4f}</td></tr>
                        <tr><td style="padding:3px 0;"><b>Recall</b></td><td style="text-align:right;">{bm['recall']:.4f}</td></tr>
                        <tr><td style="padding:3px 0;"><b>Duplicates Dropped</b></td><td style="text-align:right;">{prep['duplicates_removed']:,}</td></tr>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Run `python src/train_model.py` to train and save the ML pipeline.")

    # Quick insight strip computed dynamically from filtered data
    city_r = df_filtered.loc[df_filtered["hotel"] == "City Hotel", TARGET_COL].mean() * 100
    resort_r = df_filtered.loc[df_filtered["hotel"] == "Resort Hotel", TARGET_COL].mean() * 100
    lt_can = df_filtered.loc[df_filtered[TARGET_COL] == 1, "lead_time"].mean()
    lt_kept = df_filtered.loc[df_filtered[TARGET_COL] == 0, "lead_time"].mean()
    st.info(
        f"**Key Live Insights (filtered data):** "
        f"City Hotel cancel rate: **{city_r:.1f}%** vs Resort Hotel: **{resort_r:.1f}%** "
        f"| Avg lead time for canceled bookings: **{lt_can:.1f} days** vs kept stays: **{lt_kept:.1f} days** "
        f"| Dataset contains **{dq_summary['duplicate_rows']:,} exact duplicates** ({dq_summary['duplicate_rows']/dq_summary['total_rows']*100:.1f}%), removed prior to ML training to avoid leakage."
    )


# ---------------------------------------------------------------------------
# PAGE 2: VISUAL ANALYTICS
# ---------------------------------------------------------------------------
elif page == "Visual Analytics":
    st.title("📊 Visual Analytics & Trends")
    st.caption("All charts update dynamically with the sidebar filters and reflect your real `hotel_bookings.csv` data.")

    if df_filtered.empty:
        st.warning("No bookings match the current filters.")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Trends & Lead Time",
        "Guests, Channels & Geography",
        "Pricing & Behavior",
        "Data Quality & Explorer",
    ])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            yr = (
                df_filtered.groupby(["arrival_date_year", "hotel"])
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            yr["rate_pct"] = yr["rate"] * 100
            yr["arrival_date_year"] = yr["arrival_date_year"].astype(str)
            fig_yr = px.bar(
                yr,
                x="arrival_date_year",
                y="total",
                color="hotel",
                barmode="group",
                text_auto=",",
                title="Annual Booking Volume by Hotel",
                labels={"arrival_date_year": "Year", "total": "Bookings", "hotel": "Hotel"},
                color_discrete_map={"City Hotel": COLORS["primary"], "Resort Hotel": COLORS["teal"]},
            )
            st.plotly_chart(style_fig(fig_yr, 370), width="stretch")

        with c2:
            m_h = (
                df_filtered.groupby(["arrival_date_month", "hotel"], observed=True)
                .agg(rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            m_h["rate_pct"] = m_h["rate"] * 100
            fig_mh = px.line(
                m_h,
                x="arrival_date_month",
                y="rate_pct",
                color="hotel",
                markers=True,
                title="Monthly Cancellation Rate: City vs Resort",
                labels={"arrival_date_month": "Month", "rate_pct": "Cancel Rate (%)", "hotel": "Hotel"},
                color_discrete_map={"City Hotel": COLORS["canceled"], "Resort Hotel": COLORS["teal"]},
            )
            st.plotly_chart(style_fig(fig_mh, 370), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fig_lt = px.histogram(
                df_filtered,
                x="lead_time",
                color="cancellation_label",
                nbins=45,
                barmode="overlay",
                opacity=0.65,
                title="Lead Time Distribution by Outcome",
                labels={"lead_time": "Lead Time (days)", "cancellation_label": "Status"},
                color_discrete_map={"Not Canceled": COLORS["kept"], "Canceled": COLORS["canceled"]},
            )
            st.plotly_chart(style_fig(fig_lt, 370), width="stretch")

        with c4:
            lt_bins = pd.cut(
                df_filtered["lead_time"],
                bins=[-1, 7, 30, 90, 180, 365, 1000],
                labels=["0–7d", "8–30d", "31–90d", "91–180d", "181–365d", "365d+"],
            )
            lt_grp = (
                df_filtered.assign(lead_bucket=lt_bins)
                .groupby("lead_bucket", observed=True)
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            lt_grp["rate_pct"] = lt_grp["rate"] * 100
            fig_lb = px.bar(
                lt_grp,
                x="lead_bucket",
                y="rate_pct",
                text=lt_grp["rate_pct"].map(lambda v: f"{v:.1f}%"),
                color="rate_pct",
                color_continuous_scale="RdYlGn_r",
                range_color=[0, 80],
                title="Cancellation Rate by Lead Time Bucket",
                labels={"lead_bucket": "Advance Booking Window", "rate_pct": "Cancel Rate (%)"},
            )
            fig_lb.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_lb, 370), width="stretch")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            cust = (
                df_filtered.groupby("customer_type")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            cust["rate_pct"] = cust["rate"] * 100
            fig_cu = px.bar(
                cust.sort_values("total", ascending=False),
                x="customer_type",
                y="total",
                color="rate_pct",
                color_continuous_scale="RdYlGn_r",
                range_color=[0, 60],
                title="Bookings & Cancellation Rate by Customer Type",
                labels={"customer_type": "Customer Type", "total": "Bookings", "rate_pct": "Cancel %"},
                text_auto=",",
            )
            st.plotly_chart(style_fig(fig_cu, 370), width="stretch")

        with c2:
            chan = (
                df_filtered.groupby("distribution_channel")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            chan["rate_pct"] = chan["rate"] * 100
            fig_ch = px.bar(
                chan.sort_values("rate_pct", ascending=False),
                x="distribution_channel",
                y="rate_pct",
                color="rate_pct",
                color_continuous_scale="Blues",
                title="Cancellation Rate by Distribution Channel",
                labels={"distribution_channel": "Channel", "rate_pct": "Cancel Rate (%)"},
                text=chan.sort_values("rate_pct", ascending=False)["rate_pct"].map(lambda v: f"{v:.1f}%"),
            )
            fig_ch.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_ch, 370), width="stretch")

        c3, c4 = st.columns([1.4, 1])
        with c3:
            top_c = (
                df_filtered.groupby("country")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
                .sort_values("total", ascending=False)
                .head(15)
            )
            top_c["rate_pct"] = top_c["rate"] * 100
            fig_co = px.bar(
                top_c.sort_values("total", ascending=True),
                x="total",
                y="country",
                orientation="h",
                color="rate_pct",
                color_continuous_scale="RdYlGn_r",
                range_color=[10, 65],
                title="Top 15 Countries by Volume (colored by Cancel %)",
                labels={"total": "Bookings", "country": "Country Code", "rate_pct": "Cancel %"},
            )
            st.plotly_chart(style_fig(fig_co, 420), width="stretch")

        with c4:
            iso = (
                df_filtered.loc[df_filtered["country"] != "Unknown"]
                .groupby("country")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            iso["rate_pct"] = (iso["rate"] * 100).round(1)
            fig_map = px.choropleth(
                iso,
                locations="country",
                locationmode="ISO-3",
                color="rate_pct",
                hover_data={"total": ":,", "rate_pct": True},
                color_continuous_scale="RdYlGn_r",
                range_color=[0, 70],
                title="Global Cancellation Rate Map",
                labels={"rate_pct": "Cancel %"},
            )
            fig_map.update_geos(showframe=False, showcoastlines=True, projection_type="natural earth")
            st.plotly_chart(style_fig(fig_map, 420), width="stretch")

        st.warning(
            "**Notable Dataset Pattern:** `deposit_type = Non Refund` exhibits a **99.36% cancellation rate** "
            "in the raw dataset (14,494 / 14,587 bookings). This is a well-known reporting quirk in this dataset "
            "and is worth explicitly highlighting in analytics and stakeholder reports."
        )

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            adr_plot = df_filtered.loc[(df_filtered["adr"] >= 0) & (df_filtered["adr"] <= 500)]
            fig_adr = px.box(
                adr_plot,
                x="hotel",
                y="adr",
                color="cancellation_label",
                title="Average Daily Rate (ADR) by Hotel & Outcome (0–€500)",
                labels={"adr": "ADR (€)", "hotel": "Hotel", "cancellation_label": "Status"},
                color_discrete_map={"Not Canceled": COLORS["kept"], "Canceled": COLORS["canceled"]},
            )
            st.plotly_chart(style_fig(fig_adr, 370), width="stretch")

        with c2:
            sr = (
                df_filtered.groupby("total_of_special_requests")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            sr["rate_pct"] = sr["rate"] * 100
            fig_sr = px.bar(
                sr,
                x="total_of_special_requests",
                y="rate_pct",
                text=sr["rate_pct"].map(lambda v: f"{v:.1f}%"),
                color="rate_pct",
                color_continuous_scale="Teal_r",
                title="Cancellation Rate by Special Requests",
                labels={"total_of_special_requests": "Number of Special Requests", "rate_pct": "Cancel Rate (%)"},
            )
            fig_sr.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_sr, 370), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            rep = (
                df_filtered.groupby("is_repeated_guest")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
            )
            rep["guest_type"] = rep["is_repeated_guest"].map({0: "First-Time Guest", 1: "Repeated Guest"})
            rep["rate_pct"] = rep["rate"] * 100
            fig_rep = px.bar(
                rep,
                x="guest_type",
                y="rate_pct",
                text=rep["rate_pct"].map(lambda v: f"{v:.1f}%"),
                color="guest_type",
                title="Repeated vs First-Time Guest Cancellation Rate",
                labels={"guest_type": "", "rate_pct": "Cancel Rate (%)"},
                color_discrete_map={"First-Time Guest": COLORS["canceled"], "Repeated Guest": COLORS["kept"]},
            )
            fig_rep.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_rep, 350), width="stretch")

        with c4:
            room = (
                df_filtered.groupby("reserved_room_type")
                .agg(total=(TARGET_COL, "count"), rate=(TARGET_COL, "mean"))
                .reset_index()
                .sort_values("total", ascending=False)
            )
            room["rate_pct"] = room["rate"] * 100
            fig_rm = px.bar(
                room,
                x="reserved_room_type",
                y="rate_pct",
                text=room["rate_pct"].map(lambda v: f"{v:.1f}%"),
                color="total",
                color_continuous_scale="Indigo" if "Indigo" in px.colors.named_colorscales() else "Purples",
                title="Cancellation Rate by Reserved Room Type",
                labels={"reserved_room_type": "Room Type", "rate_pct": "Cancel Rate (%)", "total": "Bookings"},
            )
            st.plotly_chart(style_fig(fig_rm, 350), width="stretch")

    with tab4:
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_kpi("Raw Rows", f"{dq_summary['total_rows']:,}", f"{dq_summary['total_columns']} columns")
        with q2:
            render_kpi("Exact Duplicates", f"{dq_summary['duplicate_rows']:,}", f"{dq_summary['duplicate_rows']/dq_summary['total_rows']*100:.2f}% of raw data", COLORS["amber"])
        with q3:
            render_kpi("Unique Rows", f"{dq_summary['unique_rows']:,}", "Used before ML split", COLORS["teal"])
        with q4:
            render_kpi(
                "Anomalies",
                f"{dq_summary['negative_adr_rows'] + dq_summary['extreme_adr_rows'] + dq_summary['zero_guest_rows']:,}",
                f"Neg ADR: {dq_summary['negative_adr_rows']} | ADR>1k: {dq_summary['extreme_adr_rows']} | 0 Guests: {dq_summary['zero_guest_rows']}",
                COLORS["canceled"],
            )

        miss_df = pd.DataFrame(
            [
                {"Column": k, "Missing Count": v, "Missing %": round(v / dq_summary["total_rows"] * 100, 3)}
                for k, v in dq_summary["missing_values"].items()
            ]
        ).sort_values("Missing Count", ascending=False)
        fig_miss = px.bar(
            miss_df,
            x="Column",
            y="Missing %",
            text=miss_df["Missing Count"].map(lambda v: f"{v:,}"),
            title="Missing Values in Original Dataset (NULL / NA)",
            color="Missing %",
            color_continuous_scale="OrRd",
        )
        fig_miss.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_miss, 320), width="stretch")

        st.markdown("### Interactive Data Preview")
        show_cols = [
            "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
            "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
            "country", "market_segment", "deposit_type", "customer_type", "adr",
            "total_of_special_requests", "required_car_parking_spaces",
        ]
        n_rows = st.slider("Rows to display", 20, 500, 100, step=20)
        st.dataframe(df_filtered[show_cols].head(n_rows), width="stretch", height=340)
        csv_bytes = df_filtered[show_cols].head(5000).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Sample (up to 5,000 rows CSV)",
            data=csv_bytes,
            file_name="filtered_hotel_bookings_sample.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# PAGE 3: PREDICT CANCELLATION
# ---------------------------------------------------------------------------
elif page == "Predict Cancellation":
    st.title("🤖 Predict Hotel Booking Cancellation")
    st.caption(
        "Enter pre-arrival booking details to compute real-time cancellation probability using the saved Scikit-learn ML pipeline."
    )

    if model_pipeline is None or model_metrics is None:
        st.error("Trained model not found. Run `python src/train_model.py` first.")
        st.stop()

    ui_meta = model_metrics["ui_metadata"]
    cat_opts = ui_meta["category_options"]
    top_countries = ui_meta["top_countries"] + ["Other"]

    with st.form("prediction_form"):
        st.markdown("#### 1. Property & Arrival Timing")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            hotel = st.selectbox("Hotel Type", cat_opts["hotel"])
        with c2:
            arrival_month = st.selectbox("Arrival Month", MONTH_ORDER, index=6)
        with c3:
            lead_time = st.number_input("Lead Time (days before arrival)", min_value=0, max_value=750, value=60, step=1)
        with c4:
            arrival_day = st.number_input("Arrival Day of Month", min_value=1, max_value=31, value=15, step=1)

        month_num = MONTH_ORDER.index(arrival_month) + 1
        default_week = int(date(2024, month_num, min(arrival_day, 28)).isocalendar().week)

        st.markdown("#### 2. Stay Duration & Party Size")
        c5, c6, c7, c8, c9 = st.columns(5)
        with c5:
            weekend_nights = st.number_input("Weekend Nights", min_value=0, max_value=20, value=1)
        with c6:
            week_nights = st.number_input("Week Nights", min_value=0, max_value=50, value=2)
        with c7:
            adults = st.number_input("Adults", min_value=1, max_value=20, value=2)
        with c8:
            children = st.number_input("Children", min_value=0, max_value=10, value=0)
        with c9:
            babies = st.number_input("Babies", min_value=0, max_value=10, value=0)

        st.markdown("#### 3. Channel, Guest Profile & Country")
        c10, c11, c12, c13 = st.columns(4)
        with c10:
            market_segment = st.selectbox("Market Segment", cat_opts["market_segment"], index=cat_opts["market_segment"].index("Online TA") if "Online TA" in cat_opts["market_segment"] else 0)
        with c11:
            distribution_channel = st.selectbox("Distribution Channel", cat_opts["distribution_channel"], index=cat_opts["distribution_channel"].index("TA/TO") if "TA/TO" in cat_opts["distribution_channel"] else 0)
        with c12:
            customer_type = st.selectbox("Customer Type", cat_opts["customer_type"], index=cat_opts["customer_type"].index("Transient") if "Transient" in cat_opts["customer_type"] else 0)
        with c13:
            country = st.selectbox("Country (Top 20 + Other)", top_countries, index=0)

        st.markdown("#### 4. Pricing, Deposit, History & Requests")
        c14, c15, c16, c17 = st.columns(4)
        with c14:
            adr = st.number_input("Average Daily Rate (€)", min_value=0.0, max_value=1000.0, value=105.0, step=5.0)
        with c15:
            deposit_type = st.selectbox("Deposit Type", cat_opts["deposit_type"])
        with c16:
            meal = st.selectbox("Meal Plan", cat_opts["meal"])
        with c17:
            reserved_room = st.selectbox("Reserved Room Type", cat_opts["reserved_room_type"])

        c18, c19, c20, c21 = st.columns(4)
        with c18:
            previous_cancellations = st.number_input("Previous Cancellations", min_value=0, max_value=30, value=0)
        with c19:
            previous_not_canceled = st.number_input("Previous Kept Bookings", min_value=0, max_value=75, value=0)
        with c20:
            booking_changes = st.number_input("Booking Changes", min_value=0, max_value=25, value=0)
        with c21:
            days_in_waiting = st.number_input("Days in Waiting List", min_value=0, max_value=400, value=0)

        c22, c23, c24, c25 = st.columns(4)
        with c22:
            special_requests = st.number_input("Special Requests", min_value=0, max_value=5, value=1)
        with c23:
            parking_spaces = st.number_input("Car Parking Spaces", min_value=0, max_value=5, value=0)
        with c24:
            is_repeated_label = st.selectbox("Repeated Guest?", ["No", "Yes"])
        with c25:
            has_agent_label = st.selectbox("Booked via Travel Agent?", ["Yes", "No"])

        has_company = st.checkbox("Corporate/Company booking ID present?", value=False)

        submitted = st.form_submit_button("🔮 Predict Cancellation Risk", type="primary", width="stretch")

    if submitted:
        input_row = {
            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_month": arrival_month,
            "arrival_date_week_number": default_week,
            "arrival_date_day_of_month": arrival_day,
            "stays_in_weekend_nights": weekend_nights,
            "stays_in_week_nights": week_nights,
            "adults": adults,
            "children": children,
            "babies": babies,
            "meal": meal,
            "country": "Unknown" if country == "Other" else country,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": 1 if is_repeated_label == "Yes" else 0,
            "previous_cancellations": previous_cancellations,
            "previous_bookings_not_canceled": previous_not_canceled,
            "reserved_room_type": reserved_room,
            "booking_changes": booking_changes,
            "deposit_type": deposit_type,
            "days_in_waiting_list": days_in_waiting,
            "customer_type": customer_type,
            "adr": adr,
            "required_car_parking_spaces": parking_spaces,
            "total_of_special_requests": special_requests,
            "has_agent": 1 if has_agent_label == "Yes" else 0,
            "has_company": 1 if has_company else 0,
        }

        df_input = engineer_features(pd.DataFrame([input_row]))
        feature_cols = model_metrics["numeric_features"] + model_metrics["categorical_features"]
        df_input = df_input[feature_cols]

        prob_cancel = float(model_pipeline.predict_proba(df_input)[0, 1])
        prob_pct = prob_cancel * 100.0
        stay_pct = 100.0 - prob_pct
        pred_class = 1 if prob_cancel >= 0.5 else 0
        pred_label = "Likely to Cancel" if pred_class == 1 else "Likely to Check In"
        risk_lbl, risk_color, risk_cls = risk_profile(prob_pct)

        # Save to persistent prediction history
        total_nights = weekend_nights + week_nights
        total_guests = adults + children + babies
        append_prediction({
            "hotel": hotel,
            "arrival_date_month": arrival_month,
            "lead_time": lead_time,
            "total_nights": total_nights,
            "total_guests": total_guests,
            "adr": round(adr, 2),
            "deposit_type": deposit_type,
            "market_segment": market_segment,
            "customer_type": customer_type,
            "previous_cancellations": previous_cancellations,
            "total_of_special_requests": special_requests,
            "required_car_parking_spaces": parking_spaces,
            "prediction": pred_label,
            "cancellation_probability_pct": round(prob_pct, 2),
            "risk_level": risk_lbl,
        })

        st.markdown("---")
        res_col, gauge_col = st.columns([1.15, 1])
        with res_col:
            st.markdown(
                f"""
                <div class="result-banner {risk_cls}">
                    <div style="font-size:0.82rem; text-transform:uppercase; font-weight:700; color:#64748B;">
                        ML Prediction ({model_metrics['best_model_name']})
                    </div>
                    <div style="font-size:1.75rem; font-weight:800; margin:0.25rem 0;">
                        {pred_label}
                        <span class="risk-pill" style="background:{risk_color};">{risk_lbl}</span>
                    </div>
                    <div style="font-size:1.05rem;">
                        Cancellation Probability: <strong>{prob_pct:.2f}%</strong> &nbsp;|&nbsp;
                        Retention Probability: <strong>{stay_pct:.2f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Data-grounded contextual observations
            st.markdown("#### Context vs Historical Dataset")
            notes = []
            avg_lt_can = float(df_all.loc[df_all[TARGET_COL] == 1, "lead_time"].mean())
            avg_lt_kept = float(df_all.loc[df_all[TARGET_COL] == 0, "lead_time"].mean())
            if lead_time >= avg_lt_can:
                notes.append(f"• **Lead time ({lead_time}d)** is at or above the historical canceled average (**{avg_lt_can:.0f}d**).")
            elif lead_time <= avg_lt_kept:
                notes.append(f"• **Lead time ({lead_time}d)** is below the historical kept-stay average (**{avg_lt_kept:.0f}d**).")
            if deposit_type == "Non Refund":
                notes.append("• **`Non Refund` deposit** carries a **99.36%** historical cancellation rate in this dataset (known dataset quirk).")
            if previous_cancellations > 0:
                notes.append(f"• Guest has **{previous_cancellations} previous cancellation(s)**, a strong historical risk indicator.")
            if special_requests >= 2:
                notes.append(f"• **{special_requests} special requests** historically correlates with lower cancellation rates.")
            if parking_spaces > 0:
                notes.append("• **Parking requested (`>0`):** in the raw dataset, 0 canceled bookings requested parking — treat low scores cautiously (see Model Performance ablation).")
            if is_repeated_label == "Yes":
                notes.append("• **Repeated guest** historically cancels far less often (**14.5%** vs **37.8%** for first-time guests).")
            if not notes:
                notes.append("• Inputs fall near the typical mid-range profile of historical bookings.")
            st.markdown("\n".join(notes))
            st.success("Prediction automatically saved to **Prediction History**.")

        with gauge_col:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_pct,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": "Cancellation Probability"},
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                        "bar": {"color": risk_color},
                        "steps": [
                            {"range": [0, 25], "color": "rgba(16, 185, 129, 0.18)"},
                            {"range": [25, 50], "color": "rgba(245, 158, 11, 0.20)"},
                            {"range": [50, 75], "color": "rgba(239, 68, 68, 0.18)"},
                            {"range": [75, 100], "color": "rgba(220, 38, 38, 0.28)"},
                        ],
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.8,
                            "value": 50,
                        },
                    },
                )
            )
            fig_g.update_layout(height=320, margin=dict(l=20, r=20, t=55, b=10))
            st.plotly_chart(fig_g, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("🧪 Model Evaluation & Leakage Prevention")
    st.caption("Real held-out test metrics from `src/train_model.py` after deduplicating exact rows before splitting.")

    if not model_metrics:
        st.warning("No model metrics found. Run `python src/train_model.py` first.")
        st.stop()

    best_name = model_metrics["best_model_name"]
    bm = model_metrics["models"][best_name]
    prep = model_metrics["preprocessing_stats"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Best Model", best_name, f"Train: {model_metrics['train_size']:,} | Test: {model_metrics['test_size']:,}", COLORS["primary"])
    with k2:
        render_kpi("ROC-AUC", f"{bm['roc_auc']:.4f}", "Primary selection metric", COLORS["teal"])
    with k3:
        render_kpi("Accuracy", f"{bm['accuracy']*100:.2f}%", "Held-out test set", COLORS["kept"])
    with k4:
        render_kpi("F1-Score", f"{bm['f1_score']:.4f}", f"Prec {bm['precision']:.3f} | Rec {bm['recall']:.3f}")
    with k5:
        render_kpi("Brier Score", f"{bm['brier_score']:.4f}", "Lower = better calibrated", COLORS["indigo"])

    st.markdown("### Model Comparison (Held-Out Test Set)")
    rows = []
    for name, m in model_metrics["models"].items():
        rows.append({
            "Model": f"⭐ {name}" if name == best_name else name,
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1-Score": round(m["f1_score"], 4),
            "ROC-AUC": round(m["roc_auc"], 4),
            "PR-AUC": round(m["pr_auc"], 4),
            "Brier Score": round(m["brier_score"], 4),
            "Train Time (s)": m["training_seconds"],
        })
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        for name, curve in model_metrics["curves"].items():
            auc_val = model_metrics["models"][name]["roc_auc"]
            fig_roc.add_scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=f"{name} (AUC={auc_val:.4f})",
                line=dict(width=3 if name == best_name else 2),
            )
        fig_roc.add_scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color=COLORS["slate"], width=1.5),
        )
        fig_roc.update_layout(
            title="ROC Curves (Held-Out Test Set)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(style_fig(fig_roc, 390), width="stretch")

    with c2:
        cm = np.array(bm["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=",",
            x=["Pred: Not Canceled", "Pred: Canceled"],
            y=["Actual: Not Canceled", "Actual: Canceled"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {best_name}",
            aspect="auto",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_cm, 390), width="stretch")

    c3, c4 = st.columns([1.25, 1])
    with c3:
        imp_df = pd.DataFrame(model_metrics["feature_importances"]).head(15)
        imp_df = imp_df.sort_values("importance_mean", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="importance_mean",
            y="feature",
            orientation="h",
            error_x="importance_std",
            title=f"Top 15 Permutation Feature Importances ({best_name})",
            labels={"importance_mean": "Mean ROC-AUC Drop When Shuffled", "feature": ""},
            color="importance_mean",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_imp, 430), width="stretch")

    with c4:
        st.markdown("### Leakage Prevention & Ablation")
        st.markdown(
            f"""
            **Data Hygiene Pipeline:**
            - Exact duplicates dropped *before* split: **{prep['duplicates_removed']:,}** (`{prep['raw_rows']:,}` → `{prep['after_dedup_rows']:,}`)
            - Corrupt/extreme rows dropped (`total_guests == 0` or `adr < 0` or `adr > 1000`): **{prep['anomalies_removed']:,}**
            - Final modeling dataset: **{prep['after_cleaning_rows']:,}** unique bookings (`{prep['cancellation_rate']:.2f}%` canceled)
            - Imputation, scaling, and `OneHotEncoder(min_frequency=100)` fit **only on the training fold** inside a `sklearn.Pipeline`.

            **Strictly Excluded Leakage Columns:**
            - `reservation_status` (100% direct target leakage)
            - `reservation_status_date` (post-outcome date)
            - `assigned_room_type` (finalized at check-in)

            **Excluded ID / Drift Columns:**
            - `agent`, `company` (replaced with binary `has_agent`, `has_company`)
            - `arrival_date_year` (avoids temporal overfitting)
            """
        )
        ab = model_metrics["ablation_without_parking"]
        st.info(
            f"**Parking Feature Ablation Check:** Because 0 canceled bookings in the raw dataset requested parking, "
            f"we also trained `HistGradientBoosting` *without* `required_car_parking_spaces`:\n"
            f"- With parking: ROC-AUC **{bm['roc_auc']:.4f}** | F1 **{bm['f1_score']:.4f}**\n"
            f"- Without parking: ROC-AUC **{ab['roc_auc']:.4f}** | F1 **{ab['f1_score']:.4f}**"
        )


# ---------------------------------------------------------------------------
# PAGE 5: PREDICTION HISTORY
# ---------------------------------------------------------------------------
elif page == "Prediction History":
    st.title("🕒 Prediction History")
    st.caption("All predictions submitted on the Predict Cancellation page are stored locally in `data/prediction_history.csv`.")

    hist_df = load_history()
    if hist_df.empty:
        st.info("No predictions saved yet. Head to **Predict Cancellation** and score a booking to populate this log.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Total Predictions", f"{len(hist_df):,}", "Saved locally")
    with k2:
        high_cnt = int((hist_df["cancellation_probability_pct"] >= 50).sum())
        render_kpi("Flagged High/Critical", f"{high_cnt:,}", "Probability ≥ 50%", COLORS["canceled"])
    with k3:
        avg_p = float(hist_df["cancellation_probability_pct"].mean())
        render_kpi("Avg Predicted Risk", f"{avg_p:.1f}%", "Mean cancellation probability", COLORS["amber"])
    with k4:
        latest_ts = str(hist_df["timestamp"].iloc[0])
        render_kpi("Latest Entry", latest_ts.split(" ")[1] if " " in latest_ts else latest_ts, latest_ts.split(" ")[0] if " " in latest_ts else "")

    f1, f2 = st.columns(2)
    with f1:
        h_opts = sorted(hist_df["hotel"].dropna().unique().tolist())
        sel_h = st.multiselect("Filter by Hotel", h_opts, default=h_opts)
    with f2:
        r_opts = sorted(hist_df["risk_level"].dropna().unique().tolist())
        sel_r = st.multiselect("Filter by Risk Level", r_opts, default=r_opts)

    view_df = hist_df.loc[hist_df["hotel"].isin(sel_h) & hist_df["risk_level"].isin(sel_r)]

    if not view_df.empty:
        plot_df = view_df.iloc[::-1].reset_index(drop=True)
        plot_df["entry"] = plot_df.index + 1
        fig_hist = px.bar(
            plot_df,
            x="entry",
            y="cancellation_probability_pct",
            color="risk_level",
            hover_data=["timestamp", "hotel", "deposit_type", "lead_time", "prediction"],
            title="Predicted Cancellation Probability Across Saved Bookings",
            labels={"entry": "Prediction #", "cancellation_probability_pct": "Cancellation Probability (%)", "risk_level": "Risk Level"},
            color_discrete_map={
                "Low Risk": COLORS["kept"],
                "Moderate Risk": COLORS["amber"],
                "High Risk": COLORS["canceled"],
                "Critical Risk": "#991B1B",
            },
        )
        fig_hist.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(style_fig(fig_hist, 300), width="stretch")

    st.dataframe(view_df, width="stretch", hide_index=True, height=340)

    b1, b2 = st.columns([1, 1])
    with b1:
        st.download_button(
            "Download Prediction History (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )
    with b2:
        if st.button("Clear All Prediction History", type="secondary", width="stretch"):
            clear_history()
            st.rerun()
