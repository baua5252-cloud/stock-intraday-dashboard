import glob
import os
import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def clean_column_name(col: str) -> str:
    return re.sub(r"\s+", " ", col.replace("\n", " ").strip())


def parse_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def infer_date_from_filename(file_path: str) -> Optional[pd.Timestamp]:
    name = os.path.basename(file_path)
    m = re.search(r"(\d{2}-[A-Za-z]{3}-\d{4})", name)
    if not m:
        return None
    return pd.to_datetime(m.group(1), format="%d-%b-%Y", errors="coerce")


def read_market_watch_file(file_path: str) -> pd.DataFrame:
    raw = pd.read_csv(file_path)
    raw.columns = [clean_column_name(c) for c in raw.columns]
    col_map = {c.upper(): c for c in raw.columns}

    symbol_col = col_map.get("SYMBOL")
    open_col = col_map.get("OPEN") or col_map.get("PREV. CLOSE") or col_map.get("PREV CLOSE")
    close_col = col_map.get("CLOSE") or col_map.get("FINAL") or col_map.get("IEP")
    volume_col = col_map.get("VOLUME") or col_map.get("FINAL QUANTITY")
    chg_col = col_map.get("CHNG")
    pct_col = col_map.get("%CHNG")
    value_col = col_map.get("VALUE (₹ CRORES)")
    high_52_col = col_map.get("NM 52W H")
    low_52_col = col_map.get("NM 52W L")
    date_col = col_map.get("DATE")

    if not (symbol_col and open_col and close_col):
        raise ValueError(f"Unrecognized schema in file: {file_path}")

    df = pd.DataFrame()
    df["Symbol"] = raw[symbol_col].astype(str).str.strip()
    df["Open"] = parse_number(raw[open_col])
    df["Close"] = parse_number(raw[close_col])
    df["Volume"] = parse_number(raw[volume_col]) if volume_col else np.nan

    df["Change"] = parse_number(raw[chg_col]) if chg_col else (df["Close"] - df["Open"])
    df["Pct_Change_File"] = parse_number(raw[pct_col]) if pct_col else np.nan
    df["Value_Cr"] = parse_number(raw[value_col]) if value_col else np.nan
    df["High_52W"] = parse_number(raw[high_52_col]) if high_52_col else np.nan
    df["Low_52W"] = parse_number(raw[low_52_col]) if low_52_col else np.nan

    if date_col:
        df["Date"] = pd.to_datetime(raw[date_col], errors="coerce")
    else:
        inferred = infer_date_from_filename(file_path)
        if inferred is None:
            inferred = pd.Timestamp.today().normalize()
        df["Date"] = inferred

    df = df.dropna(subset=["Symbol", "Open", "Close", "Date"]).copy()
    return df


@st.cache_data(show_spinner=False)
def load_all_stock_data(data_dir: str) -> pd.DataFrame:
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    frames = []

    for file_path in csv_files:
        try:
            frames.append(read_market_watch_file(file_path))
        except Exception:
            # Ignore unrelated CSV files that do not match expected schema.
            continue

    if not frames:
        raise ValueError("No supported market CSV files found in this folder.")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["Date", "Symbol"]).reset_index(drop=True)

    df["pct_change"] = ((df["Close"] - df["Open"]) / df["Open"]) * 100.0
    df["abs_move"] = df["pct_change"].abs()
    return df


def build_features(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    grp = out.groupby("Symbol", group_keys=False)
    out["lag_1"] = grp["pct_change"].shift(1)
    out["lag_2"] = grp["pct_change"].shift(2)
    out["lag_3"] = grp["pct_change"].shift(3)
    out["lag_5"] = grp["pct_change"].shift(5)

    out["ma_5"] = grp["Close"].transform(lambda x: x.rolling(5).mean())
    out["ma_10"] = grp["Close"].transform(lambda x: x.rolling(10).mean())
    out["ma_20"] = grp["Close"].transform(lambda x: x.rolling(20).mean())

    out["volatility_10"] = grp["pct_change"].transform(lambda x: x.rolling(10).std())
    out["volume_change"] = grp["Volume"].pct_change(fill_method=None) * 100.0

    out["dist_52w_high"] = ((out["Close"] - out["High_52W"]) / out["High_52W"]) * 100.0
    out["dist_52w_low"] = ((out["Close"] - out["Low_52W"]) / out["Low_52W"]) * 100.0

    out["large_move"] = (out["abs_move"] >= threshold).astype(int)
    out["target_next_large_move"] = (grp["pct_change"].shift(-1).abs() >= threshold).astype(int)
    out["target_next_return"] = grp["pct_change"].shift(-1)

    # Cross-sectional z-score per date.
    date_mean = out.groupby("Date")["pct_change"].transform("mean")
    date_std = out.groupby("Date")["pct_change"].transform("std").replace(0, np.nan)
    out["pct_zscore"] = (out["pct_change"] - date_mean) / date_std

    return out


def market_statistics(df: pd.DataFrame, threshold: float) -> Dict[str, float]:
    advancers = int((df["pct_change"] > 0).sum())
    decliners = int((df["pct_change"] < 0).sum())

    return {
        "total_stocks": int(df["Symbol"].nunique()),
        "rows": int(len(df)),
        "avg_return": float(df["pct_change"].mean()),
        "median_return": float(df["pct_change"].median()),
        "std_return": float(df["pct_change"].std(ddof=1)),
        "skew_return": float(df["pct_change"].skew()),
        "kurt_return": float(df["pct_change"].kurt()),
        "advancers": advancers,
        "decliners": decliners,
        "breadth_ratio": float(advancers / decliners) if decliners > 0 else np.nan,
        "large_move_count": int((df["abs_move"] >= threshold).sum()),
        "large_move_freq": float((df["abs_move"] >= threshold).mean()),
    }


def cluster_stock_groups(latest_df: pd.DataFrame) -> pd.DataFrame:
    X = latest_df[["pct_change", "Volume", "dist_52w_high", "dist_52w_low"]].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_clusters = 4 if len(latest_df) >= 40 else 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    out = latest_df.copy()
    out["cluster"] = labels

    group_names = {}
    cluster_summary = out.groupby("cluster")["pct_change"].mean().sort_values()
    ordered = list(cluster_summary.index)
    if len(ordered) == 3:
        group_names[ordered[0]] = "Weak / Mean Reversion"
        group_names[ordered[1]] = "Neutral"
        group_names[ordered[2]] = "Momentum Leaders"
    else:
        group_names[ordered[0]] = "High-Risk Shorts"
        group_names[ordered[1]] = "Weak / Mean Reversion"
        group_names[ordered[2]] = "Neutral"
        group_names[ordered[3]] = "Momentum Leaders"

    out["stock_group"] = out["cluster"].map(group_names)
    return out


def sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x))


def model_or_statistical_probability(feat_df: pd.DataFrame, threshold: float) -> Tuple[pd.DataFrame, Optional[float], str]:
    feature_cols = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_5",
        "ma_5",
        "ma_10",
        "ma_20",
        "volume_change",
        "volatility_10",
        "pct_zscore",
        "dist_52w_high",
        "dist_52w_low",
    ]

    mdl = feat_df.dropna(subset=feature_cols + ["target_next_large_move"]).copy()
    mdl = mdl.sort_values("Date")

    latest_date = feat_df["Date"].max()
    latest = feat_df[feat_df["Date"] == latest_date].copy()

    # If there is enough historical depth, use logistic regression.
    if len(mdl) >= 120 and mdl["target_next_large_move"].nunique() > 1:
        X = mdl[feature_cols]
        y = mdl["target_next_large_move"]

        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        model = LogisticRegression(max_iter=2000)
        model.fit(X_train, y_train)

        acc = accuracy_score(y_test, model.predict(X_test)) if len(X_test) > 0 else np.nan

        pred_ready = latest.dropna(subset=feature_cols).copy()
        if pred_ready.empty:
            latest["prob_large_move"] = np.nan
        else:
            pred_ready["prob_large_move"] = model.predict_proba(pred_ready[feature_cols])[:, 1]
            latest = latest.merge(pred_ready[["Symbol", "prob_large_move"]], on="Symbol", how="left")

        return latest, float(acc) if not np.isnan(acc) else None, "logistic"

    # Fallback: percentile-based statistical score when history is limited.
    move_rank = latest["abs_move"].rank(method="average", pct=True)
    vol_rank = latest["Volume"].fillna(0.0).rank(method="average", pct=True)
    noise_rank = latest["volatility_10"].fillna(0.0).rank(method="average", pct=True)

    score = 0.60 * move_rank + 0.25 * vol_rank + 0.15 * noise_rank
    latest["prob_large_move"] = (0.05 + 0.90 * score).clip(0.05, 0.95)

    return latest, None, "statistical"


def create_trade_plan(latest_scored: pd.DataFrame) -> pd.DataFrame:
    out = latest_scored.copy()

    conditions = [
        (out["pct_change"] >= 2.5) & (out["prob_large_move"] >= 0.65),
        (out["pct_change"] <= -2.5) & (out["prob_large_move"] >= 0.65),
        (out["prob_large_move"] >= 0.55),
    ]
    choices = ["Long Momentum", "Short Momentum", "Watchlist"]
    out["intraday_signal"] = np.select(conditions, choices, default="Avoid")

    out["signal_strength"] = (
        0.6 * out["prob_large_move"]
        + 0.25 * (out["abs_move"] / (out["abs_move"].max() if out["abs_move"].max() else 1.0))
        + 0.15 * (out["Volume"].fillna(0) / (out["Volume"].fillna(0).max() if out["Volume"].fillna(0).max() else 1.0))
    )

    return out.sort_values(["signal_strength", "prob_large_move"], ascending=False)


def build_intraday_timing_plan(plan_df: pd.DataFrame, market_stats: Dict[str, float]) -> pd.DataFrame:
    out = plan_df.copy()

    market_vol = float(market_stats.get("std_return", 0.0))
    if market_vol >= 2.5:
        regime = "high"
    elif market_vol >= 1.5:
        regime = "medium"
    else:
        regime = "low"

    out["entry_time"] = "Wait"
    out["sell_time"] = "Avoid"
    out["holding_type"] = "No Trade"
    out["stop_loss_pct"] = np.nan
    out["target_pct"] = np.nan

    long_mask = out["intraday_signal"] == "Long Momentum"
    short_mask = out["intraday_signal"] == "Short Momentum"
    watch_mask = out["intraday_signal"] == "Watchlist"

    if regime == "high":
        out.loc[long_mask, "entry_time"] = "09:25-09:40 (ORB breakout)"
        out.loc[short_mask, "entry_time"] = "09:25-09:40 (ORB breakdown)"
        out.loc[watch_mask, "entry_time"] = "10:15-11:00 (pullback setup)"
        out.loc[long_mask | short_mask, "sell_time"] = "14:45-15:20 (scale out)"
        out.loc[watch_mask, "sell_time"] = "15:10-15:20 (intraday exit)"
        out.loc[long_mask | short_mask, "holding_type"] = "Fast Momentum"
        base_stop = 1.8
        base_target = 3.2
    elif regime == "medium":
        out.loc[long_mask, "entry_time"] = "09:35-10:00 (confirmation)"
        out.loc[short_mask, "entry_time"] = "09:35-10:00 (confirmation)"
        out.loc[watch_mask, "entry_time"] = "11:00-12:00 (trend continuation)"
        out.loc[long_mask | short_mask, "sell_time"] = "14:30-15:15 (partial + close)"
        out.loc[watch_mask, "sell_time"] = "15:00-15:20 (close intraday)"
        out.loc[long_mask | short_mask, "holding_type"] = "Trend Follow"
        base_stop = 1.4
        base_target = 2.6
    else:
        out.loc[long_mask, "entry_time"] = "10:15-11:15 (range breakout)"
        out.loc[short_mask, "entry_time"] = "10:15-11:15 (range breakdown)"
        out.loc[watch_mask, "entry_time"] = "13:00-14:00 (late breakout)"
        out.loc[long_mask | short_mask, "sell_time"] = "15:00-15:20 (close position)"
        out.loc[watch_mask, "sell_time"] = "15:10-15:20 (close position)"
        out.loc[long_mask | short_mask, "holding_type"] = "Measured Move"
        base_stop = 1.0
        base_target = 1.9

    # Scale stop/target by probability and realized move to keep it data-driven.
    prob_boost = 0.6 + 0.8 * out["prob_large_move"].fillna(0.5)
    move_factor = 0.8 + 0.4 * (
        out["abs_move"].fillna(0.0) / (out["abs_move"].fillna(0.0).median() if out["abs_move"].fillna(0.0).median() else 1.0)
    ).clip(0.5, 2.0)

    out.loc[long_mask | short_mask, "stop_loss_pct"] = (base_stop * move_factor[long_mask | short_mask]).round(2)
    out.loc[long_mask | short_mask, "target_pct"] = (base_target * prob_boost[long_mask | short_mask]).round(2)

    out["risk_reward"] = (out["target_pct"] / out["stop_loss_pct"]).round(2)
    return out


def main() -> None:
    st.set_page_config(page_title="Intraday Stock Dashboard", layout="wide")

    st.markdown(
        """
        <style>
        .hero-wrap {
            padding: 1.1rem 1.2rem;
            border-radius: 14px;
            background: linear-gradient(120deg, #ffecd2 0%, #fcb69f 32%, #a1c4fd 66%, #c2ffd8 100%);
            border: 1px solid rgba(30, 41, 59, 0.15);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.12);
            margin-bottom: 0.9rem;
        }
        .hero-title {
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            color: #0b1f3a;
            letter-spacing: 0.2px;
        }
        .hero-sub {
            margin-top: 0.35rem;
            color: #102a43;
            font-size: 1rem;
            font-weight: 600;
        }
        </style>
        <div class="hero-wrap">
            <h1 class="hero-title">Intraday Stock Dashboard</h1>
            <div class="hero-sub">Color-coded market intelligence for all stocks: momentum groups, probability scores, and statistical buy/sell timing.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Controls")
        data_dir = st.text_input("Data Folder", value=".")
        threshold = st.slider("Large Move Threshold (%)", min_value=3.0, max_value=15.0, value=6.0, step=0.5)
        min_prob = st.slider("Minimum Probability Filter", min_value=0.0, max_value=1.0, value=0.55, step=0.01)
        min_qty = st.number_input("Min Pre-open Quantity", min_value=0, value=1000, step=500)
        min_value = st.number_input("Min Traded Value (Crores)", min_value=0.0, value=0.05, step=0.05)

    try:
        raw = load_all_stock_data(data_dir)
    except Exception as err:
        st.error(f"Data loading failed: {err}")
        return

    feat = build_features(raw, threshold=threshold)
    latest_date = feat["Date"].max()
    latest = feat[feat["Date"] == latest_date].copy()

    latest_grouped = cluster_stock_groups(latest)

    prob_df, model_acc, mode = model_or_statistical_probability(feat, threshold=threshold)
    latest_scored = latest_grouped.merge(
        prob_df[["Symbol", "prob_large_move"]],
        on="Symbol",
        how="left",
    )

    plan = create_trade_plan(latest_scored)
    filtered_plan = plan[plan["prob_large_move"] >= min_prob].copy()

    stats = market_statistics(latest, threshold=threshold)
    timing_plan = build_intraday_timing_plan(filtered_plan, stats)

    movers_threshold = latest_scored[latest_scored["abs_move"] >= threshold].copy()
    movers_liquid = movers_threshold[
        (movers_threshold["Volume"].fillna(0) >= float(min_qty))
        | (movers_threshold["Value_Cr"].fillna(0) >= float(min_value))
    ].copy()
    movers_liquid = movers_liquid.sort_values(["prob_large_move", "abs_move", "Volume"], ascending=False)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Stocks", f"{stats['total_stocks']}")
    c2.metric("Average Return", f"{stats['avg_return']:.2f}%")
    c3.metric("Large Move Frequency", f"{stats['large_move_freq']:.2%}")
    c4.metric("Breadth (Adv/Dec)", f"{stats['breadth_ratio']:.2f}" if not np.isnan(stats["breadth_ratio"]) else "NA")

    st.subheader("Market Performance Snapshot")
    st.write(
        {
            "Latest Date": str(latest_date.date()),
            "Advancers": stats["advancers"],
            "Decliners": stats["decliners"],
            "Std Return": round(stats["std_return"], 4),
            "Skew": round(stats["skew_return"], 4),
            "Kurtosis": round(stats["kurt_return"], 4),
            "Model Mode": "Logistic Regression" if mode == "logistic" else "Statistical Score",
            "Model Accuracy": round(model_acc, 4) if model_acc is not None else "Not enough history",
        }
    )

    left, right = st.columns(2)

    with left:
        fig_hist = px.histogram(latest, x="pct_change", nbins=50, title="Distribution of Daily Percentage Changes")
        fig_hist.add_vline(x=threshold, line_dash="dash", line_color="red")
        fig_hist.add_vline(x=-threshold, line_dash="dash", line_color="red")
        st.plotly_chart(fig_hist, width="stretch")

        group_perf = filtered_plan.groupby("stock_group", dropna=False)["pct_change"].mean().reset_index()
        fig_group = px.bar(group_perf, x="stock_group", y="pct_change", title="Average Return by Stock Group")
        st.plotly_chart(fig_group, width="stretch")

    with right:
        fig_scatter = px.scatter(
            latest,
            x="pct_change",
            y="Volume",
            hover_data=["Symbol", "Close", "High_52W", "Low_52W"],
            title="Return vs Volume (All Stocks)",
            color="pct_change",
            color_continuous_scale="RdYlGn",
        )
        st.plotly_chart(fig_scatter, width="stretch")

        top_moves = latest.nlargest(20, "abs_move").copy()
        fig_top = px.bar(
            top_moves.sort_values("pct_change"),
            x="pct_change",
            y="Symbol",
            orientation="h",
            title="Top 20 Absolute Movers",
            color="pct_change",
            color_continuous_scale="RdYlGn",
        )
        st.plotly_chart(fig_top, width="stretch")

    st.subheader("Intraday Stock Group & Prediction Table")
    st.caption("Signals are statistical estimates for screening, not guaranteed outcomes.")

    show_cols = [
        "Symbol",
        "stock_group",
        "Open",
        "Close",
        "pct_change",
        "Volume",
        "prob_large_move",
        "intraday_signal",
        "signal_strength",
        "High_52W",
        "Low_52W",
    ]

    st.dataframe(
        timing_plan[show_cols].rename(
            columns={
                "pct_change": "PctChange(%)",
                "prob_large_move": "ProbLargeMove",
                "signal_strength": "SignalStrength",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Top Intraday Candidates")
    long_cands = timing_plan[timing_plan["intraday_signal"] == "Long Momentum"].head(10)
    short_cands = timing_plan[timing_plan["intraday_signal"] == "Short Momentum"].head(10)

    cl, cs = st.columns(2)
    cl.write("Long Momentum (Top 10)")
    cl.dataframe(
        long_cands[[
            "Symbol",
            "Pct_Change_File",
            "pct_change",
            "prob_large_move",
            "entry_time",
            "sell_time",
            "stop_loss_pct",
            "target_pct",
            "risk_reward",
            "stock_group",
        ]],
        hide_index=True,
    )

    cs.write("Short Momentum (Top 10)")
    cs.dataframe(
        short_cands[[
            "Symbol",
            "Pct_Change_File",
            "pct_change",
            "prob_large_move",
            "entry_time",
            "sell_time",
            "stop_loss_pct",
            "target_pct",
            "risk_reward",
            "stock_group",
        ]],
        hide_index=True,
    )

    st.subheader("Buy/Sell Timing Model (Statistical)")
    st.caption(
        "Entry windows are selected from market volatility regime. Stop/target levels are scaled by probability and move strength."
    )
    timing_cols = [
        "Symbol",
        "intraday_signal",
        "entry_time",
        "sell_time",
        "holding_type",
        "prob_large_move",
        "stop_loss_pct",
        "target_pct",
        "risk_reward",
        "stock_group",
    ]
    st.dataframe(timing_plan[timing_cols], width="stretch", hide_index=True)

    st.subheader(f"Pre-open Movers >= {threshold:.1f}% (Today)")
    st.caption("Intraday setup shortlist from pre-open momentum filtered by liquidity. Use with strict risk control.")

    if movers_liquid.empty:
        st.info("No liquid stocks meet the current threshold and liquidity filters.")
    else:
        movers_liquid = create_trade_plan(movers_liquid)
        movers_liquid = build_intraday_timing_plan(movers_liquid, stats)
        movers_liquid["bias"] = np.where(
            movers_liquid["pct_change"] >= 0,
            "Long Bias",
            "Short Bias",
        )

        preopen_cols = [
            "Symbol",
            "bias",
            "Pct_Change_File",
            "pct_change",
            "Volume",
            "Value_Cr",
            "prob_large_move",
            "intraday_signal",
            "entry_time",
            "sell_time",
            "stop_loss_pct",
            "target_pct",
            "risk_reward",
        ]
        st.dataframe(
            movers_liquid[preopen_cols].rename(
                columns={
                    "Pct_Change_File": "PreOpen %Chg",
                    "pct_change": "Model %Chg",
                    "prob_large_move": "ProbLargeMove",
                    "Value_Cr": "ValueCr",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Intraday Terminology Guide")
    st.markdown(
        """
        - `ORB (Opening Range Breakout)`: Trade after price breaks first 15-minute range high/low.
        - `Momentum Continuation`: Enter in trend direction after first pullback and volume support.
        - `VWAP Reclaim/Reject`: Bullish if price reclaims VWAP and holds; bearish if it rejects VWAP repeatedly.
        - `SL (Stop Loss)`: Exit level to cap risk if setup fails.
        - `Target`: Planned profit booking level based on move strength and probability.
        - `Square-off`: Close all intraday positions before market close.
        """
    )

    if feat["Date"].nunique() > 1:
        st.subheader("Market Regime Over Time")
        daily = (
            feat.groupby("Date", as_index=False)
            .agg(
                avg_return=("pct_change", "mean"),
                large_move_freq=("large_move", "mean"),
                cross_section_vol=("pct_change", "std"),
            )
            .sort_values("Date")
        )
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(x=daily["Date"], y=daily["avg_return"], mode="lines+markers", name="Avg Return"))
        fig_line.add_trace(go.Scatter(x=daily["Date"], y=100 * daily["large_move_freq"], mode="lines+markers", name="Large Move Freq (%)"))
        fig_line.add_trace(go.Scatter(x=daily["Date"], y=daily["cross_section_vol"], mode="lines+markers", name="Cross-section Volatility"))
        fig_line.update_layout(title="Market Performance Timeline")
        st.plotly_chart(fig_line, width="stretch")


if __name__ == "__main__":
    main()
