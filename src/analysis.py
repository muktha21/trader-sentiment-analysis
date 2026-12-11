"""Core data pipeline, feature engineering, and statistical analysis for Trader Sentiment Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

SENTIMENT_COLORS = {
    "Extreme Fear": "#C0392B",
    "Fear": "#E67E22",
    "Neutral": "#7F8C8D",
    "Greed": "#27AE60",
    "Extreme Greed": "#1F618D",
}

GDRIVE_FILES = {
    "trader_data.csv": "1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs",
    "fear_greed_index.csv": "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf",
}

_POSITION_GROUP_MAP = {
    "Open Long": "Open Long",
    "Close Long": "Close Long",
    "Open Short": "Open Short",
    "Close Short": "Close Short",
    "Buy": "Spot",
    "Sell": "Spot",
}


def download_gdrive_file(file_id: str, dest: Path) -> None:
    """Download a publicly shared Google Drive file to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)


def ensure_datasets(data_dir: str | Path = "data", auto_download: bool = False) -> Tuple[Path, Path]:
    """Return paths to ``trader_data.csv`` and ``fear_greed_index.csv``, optionally downloading if absent."""
    base = Path(data_dir)
    trader_path = base / "trader_data.csv"
    fg_path = base / "fear_greed_index.csv"

    for fname, path in [("trader_data.csv", trader_path), ("fear_greed_index.csv", fg_path)]:
        if not path.exists():
            if not auto_download:
                raise FileNotFoundError(
                    f"Missing dataset at {path}. Run ensure_datasets(..., auto_download=True) or place {fname} in {base}."
                )
            download_gdrive_file(GDRIVE_FILES[fname], path)

    return trader_path, fg_path


def _clean_numeric_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_account_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trading performance and behavioral metrics at the account level."""
    closing = df[df["Is Closing"]].groupby("Account").agg(
        Closing_Trades=("Net PnL", "count"),
        Win_Rate_Pct=("Is Win", lambda s: s.mean() * 100.0),
    )

    acct = (
        df.groupby("Account")
        .agg(
            Active_Days=("Date", "nunique"),
            Total_Fills=("Trade ID", "count"),
            Unique_Orders=("Order ID", "nunique"),
            Coins_Traded=("Coin", "nunique"),
            Total_Volume_USD=("Size USD", "sum"),
            Median_Size_USD=("Size USD", "median"),
            Gross_PnL_USD=("Closed PnL", "sum"),
            Total_Fees_USD=("Fee", "sum"),
            Net_PnL_USD=("Net PnL", "sum"),
            Taker_Rate_Pct=("Crossed", lambda s: s.mean() * 100.0),
        )
        .join(closing, how="left")
        .fillna({"Closing_Trades": 0, "Win_Rate_Pct": 0.0})
    )

    acct["Fills_Per_Day"] = acct["Total_Fills"] / acct["Active_Days"].clip(lower=1)
    acct["PnL_Efficiency_bps"] = np.where(
        acct["Total_Volume_USD"] > 0,
        (acct["Net_PnL_USD"] / acct["Total_Volume_USD"]) * 10_000,
        0.0,
    )

    acct = acct.sort_values("Total_Volume_USD", ascending=False).reset_index()
    acct["Volume_Share_Pct"] = acct["Total_Volume_USD"] / acct["Total_Volume_USD"].sum() * 100.0
    acct["Cumulative_Vol_Share_Pct"] = acct["Volume_Share_Pct"].cumsum()

    # Segment accounts by volume rank: Top 20% = Whale, Middle 30% = Mid-Tier, Bottom 50% = Retail/Small
    q_80 = acct["Total_Volume_USD"].quantile(0.80)
    q_50 = acct["Total_Volume_USD"].quantile(0.50)
    acct["Volume_Tier"] = np.select(
        [acct["Total_Volume_USD"] >= q_80, acct["Total_Volume_USD"] >= q_50],
        ["Whale (Top 20%)", "Mid-Tier (50–80%)"],
        default="Retail / Small (Bottom 50%)",
    )
    acct["Profitability_Tier"] = np.where(acct["Net_PnL_USD"] >= 0, "Net Profitable", "Net Unprofitable")
    return acct


def load_and_prepare_data(
    data_dir: str | Path = "data", auto_download: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, align UTC timestamps, merge Fear & Greed Index, and engineer analyst features.

    Returns
    -------
    trades_merged : pd.DataFrame
        Row-level fills enriched with sentiment regime, PnL, execution style, and account tier.
    fg_df : pd.DataFrame
        Cleaned daily Fear & Greed Index table with previous-day values.
    account_summary : pd.DataFrame
        Per-account KPI summary and behavioral segments.
    """
    trader_path, fg_path = ensure_datasets(data_dir=data_dir, auto_download=auto_download)

    tr = pd.read_csv(trader_path)
    fg = pd.read_csv(fg_path)

    # Parse exact minute-level IST timestamp and convert to UTC (UTC+05:30 -> UTC)
    # Note: raw 'Timestamp' column in the CSV is Excel-rounded scientific notation (e.g., 1.73E+12).
    tr["Timestamp_IST"] = pd.to_datetime(tr["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce")
    tr["Timestamp_UTC"] = tr["Timestamp_IST"] - pd.Timedelta(hours=5, minutes=30)
    tr["Date"] = tr["Timestamp_UTC"].dt.date
    tr["Hour_UTC"] = tr["Timestamp_UTC"].dt.hour

    tr = _clean_numeric_columns(
        tr, ["Execution Price", "Size Tokens", "Size USD", "Closed PnL", "Fee", "Start Position"]
    )
    tr["Crossed"] = tr["Crossed"].astype(bool)

    fg["Date"] = pd.to_datetime(fg["date"], errors="coerce").dt.date
    fg = fg.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    fg["Prev_Value"] = fg["value"].shift(1)
    fg["Prev_Classification"] = fg["classification"].shift(1)
    fg["Sentiment_Change"] = fg["value"] - fg["Prev_Value"]

    df = tr.merge(
        fg[["Date", "value", "classification", "Prev_Value", "Prev_Classification", "Sentiment_Change"]],
        on="Date",
        how="left",
    )
    df = df.rename(columns={"value": "Sentiment_Score", "classification": "Sentiment"})
    df["Sentiment"] = pd.Categorical(df["Sentiment"], categories=SENTIMENT_ORDER, ordered=True)
    df["Sentiment_Macro"] = np.where(
        df["Sentiment"].isin(["Extreme Fear", "Fear"]),
        "Fear-Side",
        np.where(df["Sentiment"].isin(["Greed", "Extreme Greed"]), "Greed-Side", "Neutral"),
    )

    # Core financial & execution features
    df["Net PnL"] = df["Closed PnL"] - df["Fee"]
    df["Is Closing"] = df["Closed PnL"] != 0
    df["Is Win"] = df["Net PnL"] > 0
    df["Execution Style"] = np.where(df["Crossed"], "Taker (Crossed)", "Maker (Passive)")
    df["Position Action"] = df["Direction"].map(_POSITION_GROUP_MAP).fillna("Flip / Other")
    df["Fee_bps"] = np.where(df["Size USD"] > 0, (df["Fee"] / df["Size USD"]) * 10_000, np.nan)

    account_summary = build_account_summary(df)
    df = df.merge(
        account_summary[["Account", "Volume_Tier", "Profitability_Tier"]],
        on="Account",
        how="left",
    )
    return df, fg, account_summary


def compute_regime_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute day-normalized KPIs across all 5 Fear & Greed sentiment regimes."""
    rows = []
    for regime in SENTIMENT_ORDER:
        sub = df[df["Sentiment"] == regime]
        if sub.empty:
            continue
        active_days = sub["Date"].nunique()
        fills = len(sub)
        unique_orders = sub["Order ID"].nunique()
        vol_usd = sub["Size USD"].sum()
        gross_pnl = sub["Closed PnL"].sum()
        fees = sub["Fee"].sum()
        net_pnl = sub["Net PnL"].sum()

        closing = sub[sub["Is Closing"]]
        win_rate = closing["Is Win"].mean() * 100.0 if not closing.empty else np.nan
        gross_wins = closing.loc[closing["Net PnL"] > 0, "Net PnL"].sum()
        gross_losses = abs(closing.loc[closing["Net PnL"] < 0, "Net PnL"].sum())
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else np.nan

        open_longs = (sub["Direction"] == "Open Long").sum()
        open_shorts = (sub["Direction"] == "Open Short").sum()
        long_short_ratio = open_longs / open_shorts if open_shorts > 0 else np.nan

        q25, q50, q75 = sub["Size USD"].quantile([0.25, 0.50, 0.75])
        rows.append(
            {
                "Sentiment": regime,
                "Active Days": active_days,
                "Total Fills": fills,
                "Unique Orders": unique_orders,
                "Fills / Day": fills / active_days,
                "Orders / Day": unique_orders / active_days,
                "Total Volume ($M)": vol_usd / 1e6,
                "Volume / Day ($M)": (vol_usd / active_days) / 1e6,
                "Median Size ($)": q50,
                "IQR Size ($)": q75 - q25,
                "Mean Size ($)": sub["Size USD"].mean(),
                "Taker Rate (%)": sub["Crossed"].mean() * 100.0,
                "Long/Short Open Ratio": long_short_ratio,
                "Closing Trades": len(closing),
                "Win Rate (%)": win_rate,
                "Profit Factor": profit_factor,
                "Total Fees ($K)": fees / 1e3,
                "Total Net PnL ($M)": net_pnl / 1e6,
                "Net PnL / Day ($K)": (net_pnl / active_days) / 1e3,
                "PnL Efficiency (bps)": (net_pnl / vol_usd) * 10_000 if vol_usd > 0 else np.nan,
                "Avg Fee (bps)": (fees / vol_usd) * 10_000 if vol_usd > 0 else np.nan,
                "Gross PnL ($M)": gross_pnl / 1e6,
            }
        )
    return pd.DataFrame(rows)


def compute_daily_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trading activity and profitability to daily UTC granularity."""
    closing_daily = df[df["Is Closing"]].groupby("Date").agg(
        Closing_Trades=("Net PnL", "count"),
        Win_Rate_Pct=("Is Win", lambda s: s.mean() * 100.0),
    )
    daily = (
        df.groupby("Date")
        .agg(
            Sentiment=("Sentiment", "first"),
            Sentiment_Macro=("Sentiment_Macro", "first"),
            Sentiment_Score=("Sentiment_Score", "first"),
            Prev_Score=("Prev_Value", "first"),
            Active_Accounts=("Account", "nunique"),
            Fills=("Trade ID", "count"),
            Unique_Orders=("Order ID", "nunique"),
            Volume_USD=("Size USD", "sum"),
            Median_Size_USD=("Size USD", "median"),
            Net_PnL_USD=("Net PnL", "sum"),
            Fees_USD=("Fee", "sum"),
            Taker_Rate_Pct=("Crossed", lambda s: s.mean() * 100.0),
        )
        .join(closing_daily, how="left")
        .reset_index()
        .sort_values("Date")
    )
    daily["Date_dt"] = pd.to_datetime(daily["Date"])
    return daily


def run_statistical_tests(df: pd.DataFrame, daily_df: pd.DataFrame) -> pd.DataFrame:
    """Run non-parametric statistical tests across regimes and Fear-Side vs. Greed-Side."""
    from scipy import stats

    results = []

    def _add_test(metric_name: str, level: str, groups_all: list[np.ndarray], fear_vals: np.ndarray, greed_vals: np.ndarray):
        valid_groups = [g for g in groups_all if len(g) > 0]
        h_stat, kw_p = stats.kruskal(*valid_groups)
        u_stat, mw_p = stats.mannwhitneyu(fear_vals, greed_vals, alternative="two-sided")
        results.append(
            {
                "Metric": metric_name,
                "Granularity": level,
                "Fear-Side Median": float(np.median(fear_vals)),
                "Greed-Side Median": float(np.median(greed_vals)),
                "Kruskal H (5 Regimes)": float(h_stat),
                "Kruskal p-value": float(kw_p),
                "Mann-Whitney p (Fear vs Greed)": float(mw_p),
                "Significant (p < 0.05)": kw_p < 0.05 or mw_p < 0.05,
            }
        )

    # Daily granularity tests
    for col, label in [
        ("Volume_USD", "Daily Volume (USD)"),
        ("Fills", "Daily Fills"),
        ("Taker_Rate_Pct", "Daily Taker Rate (%)"),
        ("Net_PnL_USD", "Daily Net PnL (USD)"),
    ]:
        sub_daily = daily_df.dropna(subset=[col])
        groups = [sub_daily.loc[sub_daily["Sentiment"] == r, col].to_numpy() for r in SENTIMENT_ORDER]
        fear = sub_daily.loc[sub_daily["Sentiment_Macro"] == "Fear-Side", col].to_numpy()
        greed = sub_daily.loc[sub_daily["Sentiment_Macro"] == "Greed-Side", col].to_numpy()
        _add_test(label, "Daily", groups, fear, greed)

    # Trade-level granularity tests
    _add_test(
        "Trade Size (USD)",
        "Trade-Level",
        [df.loc[df["Sentiment"] == r, "Size USD"].dropna().to_numpy() for r in SENTIMENT_ORDER],
        df.loc[df["Sentiment_Macro"] == "Fear-Side", "Size USD"].dropna().to_numpy(),
        df.loc[df["Sentiment_Macro"] == "Greed-Side", "Size USD"].dropna().to_numpy(),
    )

    closing = df[df["Is Closing"]]
    _add_test(
        "Closing Trade Net PnL (USD)",
        "Closing Fills",
        [closing.loc[closing["Sentiment"] == r, "Net PnL"].dropna().to_numpy() for r in SENTIMENT_ORDER],
        closing.loc[closing["Sentiment_Macro"] == "Fear-Side", "Net PnL"].dropna().to_numpy(),
        closing.loc[closing["Sentiment_Macro"] == "Greed-Side", "Net PnL"].dropna().to_numpy(),
    )

    return pd.DataFrame(results)


def compute_lagged_correlations(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman rank correlations for same-day and 1-day lagged Fear & Greed score."""
    from scipy import stats

    rows = []
    for score_col, label in [
        ("Sentiment_Score", "Same-Day Fear & Greed Score"),
        ("Prev_Score", "Previous-Day (t-1) Score"),
    ]:
        for target_col, target_label in [
            ("Volume_USD", "Daily Volume (USD)"),
            ("Fills", "Daily Fills"),
            ("Median_Size_USD", "Daily Median Trade Size (USD)"),
            ("Taker_Rate_Pct", "Daily Taker Rate (%)"),
            ("Net_PnL_USD", "Daily Net PnL (USD)"),
        ]:
            sub = daily_df[[score_col, target_col]].dropna()
            rho, p_val = stats.spearmanr(sub[score_col], sub[target_col])
            rows.append(
                {
                    "Predictor": label,
                    "Target": target_label,
                    "Spearman rho": float(rho),
                    "p-value": float(p_val),
                    "Significant (p < 0.05)": bool(p_val < 0.05),
                }
            )
    return pd.DataFrame(rows)
