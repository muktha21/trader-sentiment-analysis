"""Interactive Streamlit Dashboard: Hyperliquid Trader Behavior vs. Bitcoin Market Sentiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analysis import (
    SENTIMENT_COLORS,
    SENTIMENT_ORDER,
    build_account_summary,
    compute_daily_metrics,
    compute_lagged_correlations,
    compute_regime_summary,
    load_and_prepare_data,
    run_statistical_tests,
)

st.set_page_config(
    page_title="Trader Sentiment Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading & aligning Hyperliquid trades with Bitcoin Fear & Greed Index...")
def get_data():
    df, fg_df, _ = load_and_prepare_data(data_dir="data", auto_download=True)
    return df, fg_df


def short_account(addr: str) -> str:
    return f"{addr[:6]}...{addr[-4:]}" if isinstance(addr, str) and len(addr) > 12 else str(addr)


df_raw, fg_raw = get_data()

# --- Sidebar Filters ---
st.sidebar.header("Dashboard Filters")

min_date, max_date = df_raw["Date"].min(), df_raw["Date"].max()
date_range = st.sidebar.date_input(
    "UTC Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

selected_sentiments = st.sidebar.multiselect(
    "Sentiment Regimes",
    options=SENTIMENT_ORDER,
    default=SENTIMENT_ORDER,
)

tier_options = ["Whale (Top 20%)", "Mid-Tier (50–80%)", "Retail / Small (Bottom 50%)"]
selected_tiers = st.sidebar.multiselect(
    "Trader Volume Tiers",
    options=tier_options,
    default=tier_options,
)

top_coins = df_raw.groupby("Coin")["Size USD"].sum().nlargest(15).index.tolist()
coin_filter = st.sidebar.multiselect(
    "Filter Coins (leave empty for all 246)",
    options=top_coins,
    default=[],
)

mask = (
    (df_raw["Date"] >= start_date)
    & (df_raw["Date"] <= end_date)
    & (df_raw["Sentiment"].isin(selected_sentiments))
    & (df_raw["Volume_Tier"].isin(selected_tiers))
)
if coin_filter:
    mask &= df_raw["Coin"].isin(coin_filter)

df = df_raw[mask].copy()

st.title("Trader Behavior vs. Bitcoin Market Sentiment")
st.caption(
    "Hyperliquid Historical Fills (UTC-aligned from IST) merged with the daily Bitcoin Fear & Greed Index | "
    f"Showing **{len(df):,}** fills across **{df['Account'].nunique()}** accounts and **{df['Date'].nunique()}** active days"
)

if df.empty:
    st.warning("No trades match the selected filters. Adjust sidebar filters to view analytics.")
    st.stop()

regime_df = compute_regime_summary(df)
daily_df = compute_daily_metrics(df)
acct_df = build_account_summary(df)
acct_df["Account Short"] = acct_df["Account"].map(short_account)

# --- Executive KPI Row ---
total_vol = df["Size USD"].sum()
active_days = df["Date"].nunique()
total_net_pnl = df["Net PnL"].sum()
closing_df = df[df["Is Closing"]]
win_rate = closing_df["Is Win"].mean() * 100.0 if not closing_df.empty else 0.0
taker_rate = df["Crossed"].mean() * 100.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Volume", f"${total_vol / 1e6:,.2f}M", f"${(total_vol / max(active_days, 1)) / 1e6:,.2f}M / day")
k2.metric("Total Net PnL", f"${total_net_pnl / 1e6:,.2f}M", f"Fees: ${df['Fee'].sum() / 1e3:,.1f}K")
k3.metric("Closing Win Rate", f"{win_rate:.1f}%", f"{len(closing_df):,} closing fills")
k4.metric("Median Trade Size", f"${df['Size USD'].median():,.2f}", f"Mean: ${df['Size USD'].mean():,.0f}")
k5.metric("Taker (Crossed) Rate", f"{taker_rate:.1f}%", f"{df['Order ID'].nunique():,} unique orders")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Regime Activity (Day-Normalized)",
        "2. Profitability & Execution",
        "3. Trader Segmentation & Pareto",
        "4. Time Series & Statistical Tests",
    ]
)

with tab1:
    st.subheader("Day-Normalized Trading Intensity by Sentiment Regime")
    st.info(
        "Raw trade counts are biased by how many calendar days fall in each regime (e.g., Greed has many more days than Extreme Fear). "
        "Normalizing by Active Days reveals true daily market intensity."
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_vol = px.bar(
            regime_df,
            x="Sentiment",
            y="Volume / Day ($M)",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text=regime_df["Volume / Day ($M)"].map(lambda v: f"${v:.2f}M"),
            title="Average Daily Volume ($M) by Sentiment Regime",
        )
        fig_vol.update_layout(showlegend=False, xaxis_title="", yaxis_title="USD Millions / Day")
        st.plotly_chart(fig_vol, width="stretch")

    with c2:
        fig_size = px.bar(
            regime_df,
            x="Sentiment",
            y="Median Size ($)",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text=regime_df["Median Size ($)"].map(lambda v: f"${v:,.0f}"),
            title="Median Trade Size ($) by Sentiment Regime",
        )
        fig_size.update_layout(showlegend=False, xaxis_title="", yaxis_title="Median Trade Size (USD)")
        st.plotly_chart(fig_size, width="stretch")

    st.markdown("#### Regime KPI Summary Table")
    display_cols = [
        "Sentiment",
        "Active Days",
        "Total Fills",
        "Fills / Day",
        "Volume / Day ($M)",
        "Median Size ($)",
        "Taker Rate (%)",
        "Win Rate (%)",
        "Total Net PnL ($M)",
        "PnL Efficiency (bps)",
    ]
    st.dataframe(
        regime_df[display_cols].style.format(
            {
                "Total Fills": "{:,}",
                "Fills / Day": "{:,.1f}",
                "Volume / Day ($M)": "${:,.2f}M",
                "Median Size ($)": "${:,.2f}",
                "Taker Rate (%)": "{:.2f}%",
                "Win Rate (%)": "{:.2f}%",
                "Total Net PnL ($M)": "${:,.3f}M",
                "PnL Efficiency (bps)": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

with tab2:
    st.subheader("Profitability, Taker Aggression & Directional Bias")
    c1, c2 = st.columns(2)

    with c1:
        fig_pnl = make_subplots(specs=[[{"secondary_y": True}]])
        fig_pnl.add_trace(
            go.Bar(
                x=regime_df["Sentiment"],
                y=regime_df["PnL Efficiency (bps)"],
                name="PnL Efficiency (bps)",
                marker_color=[SENTIMENT_COLORS[s] for s in regime_df["Sentiment"]],
            ),
            secondary_y=False,
        )
        fig_pnl.add_trace(
            go.Scatter(
                x=regime_df["Sentiment"],
                y=regime_df["Win Rate (%)"],
                name="Closing Win Rate (%)",
                mode="lines+markers+text",
                text=[f"{w:.1f}%" for w in regime_df["Win Rate (%)"]],
                textposition="top center",
                line=dict(color="#111111", width=2.5),
            ),
            secondary_y=True,
        )
        fig_pnl.update_layout(title="PnL Efficiency (bps of Volume) vs. Closing Win Rate (%)")
        fig_pnl.update_yaxes(title_text="Net PnL / Volume (bps)", secondary_y=False)
        fig_pnl.update_yaxes(title_text="Closing Win Rate (%)", range=[50, 100], secondary_y=True)
        st.plotly_chart(fig_pnl, width="stretch")

    with c2:
        exec_mix = (
            df.groupby(["Sentiment", "Execution Style"], observed=True)
            .size()
            .reset_index(name="Fills")
        )
        exec_mix["Share (%)"] = exec_mix.groupby("Sentiment", observed=True)["Fills"].transform(
            lambda x: x / x.sum() * 100
        )
        fig_exec = px.bar(
            exec_mix,
            x="Sentiment",
            y="Share (%)",
            color="Execution Style",
            barmode="stack",
            title="Maker vs. Taker (Spread-Crossing) Share by Sentiment",
            color_discrete_map={"Taker (Crossed)": "#E74C3C", "Maker (Passive)": "#2E86C1"},
        )
        fig_exec.update_layout(xaxis_title="", yaxis_title="Share of Fills (%)")
        st.plotly_chart(fig_exec, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_ls = px.bar(
            regime_df,
            x="Sentiment",
            y="Long/Short Open Ratio",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text=regime_df["Long/Short Open Ratio"].map(lambda v: f"{v:.2f}x"),
            title="Open Long / Open Short Ratio (>1 = Net Long Bias)",
        )
        fig_ls.add_hline(y=1.0, line_dash="dash", line_color="black")
        fig_ls.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_ls, width="stretch")

    with c4:
        top8_coins = df.groupby("Coin")["Size USD"].sum().nlargest(8).index
        coin_sent = (
            df[df["Coin"].isin(top8_coins)]
            .groupby(["Coin", "Sentiment"], observed=True)["Size USD"]
            .sum()
            .div(1e6)
            .reset_index(name="Volume ($M)")
        )
        fig_coin = px.bar(
            coin_sent,
            x="Coin",
            y="Volume ($M)",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Top 8 Coins Volume ($M) Breakdown by Sentiment",
        )
        st.plotly_chart(fig_coin, width="stretch")

with tab3:
    st.subheader("Account Segmentation & Pareto Concentration")
    c1, c2 = st.columns(2)

    with c1:
        tier_sent = (
            df.groupby(["Volume_Tier", "Sentiment_Macro"], observed=True)
            .agg(
                Fills=("Trade ID", "count"),
                Volume_M=("Size USD", lambda s: s.sum() / 1e6),
                Taker_Rate=("Crossed", lambda s: s.mean() * 100),
                Net_PnL_M=("Net PnL", lambda s: s.sum() / 1e6),
            )
            .reset_index()
        )
        tier_sent = tier_sent[tier_sent["Sentiment_Macro"].isin(["Fear-Side", "Greed-Side"])]
        fig_tier = px.bar(
            tier_sent,
            x="Volume_Tier",
            y="Taker_Rate",
            color="Sentiment_Macro",
            barmode="group",
            title="Taker Aggression (%) by Trader Tier: Fear-Side vs. Greed-Side",
            color_discrete_map={"Fear-Side": "#E67E22", "Greed-Side": "#27AE60"},
            text=tier_sent["Taker_Rate"].map(lambda v: f"{v:.1f}%"),
        )
        fig_tier.update_layout(xaxis_title="", yaxis_title="Taker Rate (%)")
        st.plotly_chart(fig_tier, width="stretch")

    with c2:
        acct_pareto = acct_df.copy()
        acct_pareto["Account Rank"] = np.arange(1, len(acct_pareto) + 1)
        fig_pareto = px.line(
            acct_pareto,
            x="Account Rank",
            y="Cumulative_Vol_Share_Pct",
            markers=True,
            hover_data=["Account Short", "Total_Volume_USD", "Net_PnL_USD"],
            title="Pareto Concentration: Cumulative Volume Share Across Accounts",
        )
        fig_pareto.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="80% Volume")
        fig_pareto.update_layout(yaxis_title="Cumulative Volume Share (%)", yaxis_range=[0, 105])
        st.plotly_chart(fig_pareto, width="stretch")

    st.markdown("#### Account Performance Leaderboard")
    lb_cols = [
        "Account Short",
        "Volume_Tier",
        "Profitability_Tier",
        "Active_Days",
        "Total_Fills",
        "Total_Volume_USD",
        "Net_PnL_USD",
        "Win_Rate_Pct",
        "Taker_Rate_Pct",
        "PnL_Efficiency_bps",
    ]
    st.dataframe(
        acct_df[lb_cols].style.format(
            {
                "Total_Fills": "{:,}",
                "Total_Volume_USD": "${:,.0f}",
                "Net_PnL_USD": "${:,.0f}",
                "Win_Rate_Pct": "{:.1f}%",
                "Taker_Rate_Pct": "{:.1f}%",
                "PnL_Efficiency_bps": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

with tab4:
    st.subheader("Daily Market Timeline & Non-Parametric Statistical Validation")

    fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ts.add_trace(
        go.Bar(
            x=daily_df["Date_dt"],
            y=daily_df["Volume_USD"] / 1e6,
            name="Daily Volume ($M)",
            marker_color="rgba(31, 97, 141, 0.55)",
        ),
        secondary_y=False,
    )
    fig_ts.add_trace(
        go.Scatter(
            x=daily_df["Date_dt"],
            y=daily_df["Sentiment_Score"],
            name="Fear & Greed Index (0–100)",
            line=dict(color="#E67E22", width=2),
        ),
        secondary_y=True,
    )
    fig_ts.update_layout(title="Daily Hyperliquid Volume ($M) vs. Bitcoin Fear & Greed Score")
    fig_ts.update_yaxes(title_text="Daily Volume ($M)", secondary_y=False)
    fig_ts.update_yaxes(title_text="Fear & Greed Score (0–100)", range=[0, 100], secondary_y=True)
    st.plotly_chart(fig_ts, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Hypothesis Tests (Kruskal–Wallis & Mann–Whitney U)")
        stat_df = run_statistical_tests(df, daily_df)
        st.dataframe(
            stat_df.style.format(
                {
                    "Fear-Side Median": "{:,.2f}",
                    "Greed-Side Median": "{:,.2f}",
                    "Kruskal H (5 Regimes)": "{:.2f}",
                    "Kruskal p-value": "{:.3e}",
                    "Mann-Whitney p (Fear vs Greed)": "{:.3e}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with c2:
        st.markdown("#### Same-Day & Lagged (t-1) Spearman Correlations")
        corr_df = compute_lagged_correlations(daily_df)
        st.dataframe(
            corr_df.style.format({"Spearman rho": "{:+.3f}", "p-value": "{:.3e}"}),
            width="stretch",
            hide_index=True,
        )
