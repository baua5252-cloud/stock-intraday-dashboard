import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = "MW-Pre-Open-Market-11-Mar-2026 nift 50.csv"
THRESHOLD = 3.0
OUT_DIR = "output"
OUT_IMAGE = os.path.join(OUT_DIR, "nifty50_preopen_dashboard_3pct.png")
OUT_SUMMARY = os.path.join(OUT_DIR, "nifty50_preopen_summary_3pct.txt")


def clean_col(col: str) -> str:
    return re.sub(r"\s+", " ", col.replace("\n", " ").strip()).upper()


def to_num(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_nifty50(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [clean_col(c) for c in df.columns]
    cols = {c: c for c in df.columns}

    symbol_col = cols.get("SYMBOL")
    pct_col = cols.get("%CHNG")
    chg_col = cols.get("CHNG")
    qty_col = cols.get("FINAL QUANTITY")
    value_col = cols.get("VALUE ( CRORES)")
    if value_col is None:
        for c in df.columns:
            if c.startswith("VALUE"):
                value_col = c
                break

    iep_col = cols.get("IEP")
    prev_col = cols.get("PREV. CLOSE")
    high52_col = cols.get("NM 52W H")
    low52_col = cols.get("NM 52W L")

    if symbol_col is None or pct_col is None:
        raise ValueError("Missing SYMBOL or %CHNG columns in Nifty 50 file.")

    out = pd.DataFrame()
    out["Symbol"] = df[symbol_col].astype(str).str.strip()
    out["PctChg"] = to_num(df[pct_col])
    out["Chg"] = to_num(df[chg_col]) if chg_col else np.nan
    out["Qty"] = to_num(df[qty_col]) if qty_col else np.nan
    out["ValueCr"] = to_num(df[value_col]) if value_col else np.nan
    out["IEP"] = to_num(df[iep_col]) if iep_col else np.nan
    out["PrevClose"] = to_num(df[prev_col]) if prev_col else np.nan
    out["High52W"] = to_num(df[high52_col]) if high52_col else np.nan
    out["Low52W"] = to_num(df[low52_col]) if low52_col else np.nan

    out = out.dropna(subset=["Symbol", "PctChg"]).copy()
    out["DistFrom52WHighPct"] = ((out["IEP"] - out["High52W"]) / out["High52W"]) * 100.0
    out["DistFrom52WLowPct"] = ((out["IEP"] - out["Low52W"]) / out["Low52W"]) * 100.0
    out["LiquidityScore"] = out["ValueCr"].fillna(0) * 100 + np.log1p(out["Qty"].fillna(0))
    return out


def market_bias(df: pd.DataFrame) -> str:
    adv = int((df["PctChg"] > 0).sum())
    dec = int((df["PctChg"] < 0).sum())
    mean_ret = float(df["PctChg"].mean())
    breadth = (adv / dec) if dec > 0 else np.inf

    if mean_ret > 0.5 and breadth >= 2.0:
        return "BULLISH"
    if mean_ret < -0.5 and breadth <= 0.8:
        return "BEARISH"
    return "SIDEWAYS"


def timing_plan(std_ret: float, bias: str) -> str:
    if std_ret >= 2.0:
        return "High volatility: Enter only after 09:30 ORB confirmation; scale out 14:45-15:15"
    if std_ret >= 1.2:
        return "Medium volatility: Enter 09:35-10:00 after VWAP/ORB confirmation; partial exit 14:30+"

    if bias == "BULLISH":
        return "Low volatility bullish day: Buy on dip near VWAP 10:00-11:30; exit 14:45-15:20"
    if bias == "BEARISH":
        return "Low volatility bearish day: Short on pullback to VWAP 10:00-11:30; cover 14:45-15:20"
    return "Low volatility sideways: Trade range break only after 10:30 with tight stop loss"


def top_buy_sell(df: pd.DataFrame):
    buys = df[df["PctChg"] >= THRESHOLD].sort_values(["LiquidityScore", "PctChg"], ascending=False).copy()
    sells = df[df["PctChg"] <= -THRESHOLD].sort_values(["LiquidityScore", "PctChg"], ascending=[False, True]).copy()

    buy_cols = ["Symbol", "PctChg", "Qty", "ValueCr", "IEP", "DistFrom52WHighPct"]
    sell_cols = ["Symbol", "PctChg", "Qty", "ValueCr", "IEP", "DistFrom52WLowPct"]

    buys = buys[buy_cols].head(10)
    sells = sells[sell_cols].head(10)

    for col in ["PctChg", "ValueCr", "IEP", "DistFrom52WHighPct", "DistFrom52WLowPct"]:
        if col in buys.columns:
            buys[col] = buys[col].round(2)
        if col in sells.columns:
            sells[col] = sells[col].round(2)

    return buys, sells


def create_dashboard(df: pd.DataFrame, buys: pd.DataFrame, sells: pd.DataFrame):
    os.makedirs(OUT_DIR, exist_ok=True)

    n = len(df)
    adv = int((df["PctChg"] > 0).sum())
    dec = int((df["PctChg"] < 0).sum())
    mean_ret = float(df["PctChg"].mean())
    med_ret = float(df["PctChg"].median())
    std_ret = float(df["PctChg"].std(ddof=1))
    skew = float(df["PctChg"].skew())
    threshold_count = int((df["PctChg"].abs() >= THRESHOLD).sum())
    up_count = int((df["PctChg"] >= THRESHOLD).sum())
    down_count = int((df["PctChg"] <= -THRESHOLD).sum())

    bias = market_bias(df)
    entry_text = timing_plan(std_ret, bias)

    fig = plt.figure(figsize=(18, 11), dpi=140)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.28, 0.36, 0.36], width_ratios=[1, 1])

    ax_head = fig.add_subplot(gs[0, :])
    ax_hist = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1])
    ax_buy = fig.add_subplot(gs[2, 0])
    ax_sell = fig.add_subplot(gs[2, 1])

    fig.patch.set_facecolor("#f4f7fb")

    ax_head.axis("off")
    ax_buy.axis("off")
    ax_sell.axis("off")

    ax_head.text(0.01, 0.80, "NIFTY 50 PRE-OPEN DASHBOARD (|%CHNG| >= 3%)", fontsize=20, fontweight="bold", color="#0b2239")
    ax_head.text(0.01, 0.58, f"Date Source: {INPUT_FILE}", fontsize=11, color="#274c77")

    stats_line = (
        f"Bias: {bias} | Stocks: {n} | Adv/Dec: {adv}/{dec} | Mean: {mean_ret:.2f}% | Median: {med_ret:.2f}% | "
        f"Std: {std_ret:.2f} | Skew: {skew:.2f} | Movers>=3%: {threshold_count} (Up:{up_count}, Down:{down_count})"
    )
    ax_head.text(0.01, 0.36, stats_line, fontsize=11.2, color="#1d3557")
    ax_head.text(0.01, 0.14, f"Entry Timing: {entry_text}", fontsize=11, color="#1d3557")

    ax_hist.hist(df["PctChg"], bins=12, color="#4e79a7", edgecolor="white")
    ax_hist.axvline(THRESHOLD, color="#2a9d8f", linestyle="--", linewidth=2, label=f"+{THRESHOLD}%")
    ax_hist.axvline(-THRESHOLD, color="#e63946", linestyle="--", linewidth=2, label=f"-{THRESHOLD}%")
    ax_hist.set_title("Distribution of Nifty 50 % Change", fontsize=12, fontweight="bold")
    ax_hist.set_xlabel("% Change")
    ax_hist.set_ylabel("Count")
    ax_hist.legend(loc="upper left")

    top_gainers = df.nlargest(10, "PctChg")[ ["Symbol", "PctChg"] ].sort_values("PctChg")
    colors = ["#2a9d8f" if x >= 0 else "#e63946" for x in top_gainers["PctChg"]]
    ax_bar.barh(top_gainers["Symbol"], top_gainers["PctChg"], color=colors)
    ax_bar.set_title("Top 10 Gainers by % Change", fontsize=12, fontweight="bold")
    ax_bar.set_xlabel("% Change")

    ax_buy.set_title("Buy Candidates (%CHNG >= 3)", fontsize=12, fontweight="bold", color="#0f5132")
    if buys.empty:
        ax_buy.text(0.02, 0.5, "No buy candidates above threshold", fontsize=11)
    else:
        tb = ax_buy.table(cellText=buys.values, colLabels=buys.columns, loc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        tb.scale(1, 1.25)

    ax_sell.set_title("Sell Candidates (%CHNG <= -3)", fontsize=12, fontweight="bold", color="#842029")
    if sells.empty:
        ax_sell.text(0.02, 0.5, "No sell candidates below threshold", fontsize=11)
    else:
        ts = ax_sell.table(cellText=sells.values, colLabels=sells.columns, loc="center")
        ts.auto_set_font_size(False)
        ts.set_fontsize(9)
        ts.scale(1, 1.25)

    plt.tight_layout()
    plt.savefig(OUT_IMAGE, bbox_inches="tight")
    plt.close(fig)

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write("NIFTY 50 PRE-OPEN ANALYSIS (3% THRESHOLD)\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(stats_line + "\n")
        f.write("Entry Timing: " + entry_text + "\n\n")
        f.write("Top Buy Candidates:\n")
        f.write(buys.to_string(index=False) + "\n\n")
        f.write("Top Sell Candidates:\n")
        f.write(sells.to_string(index=False) + "\n")

    print(f"Dashboard image created: {OUT_IMAGE}")
    print(f"Summary file created: {OUT_SUMMARY}")
    print(f"Market Bias: {bias}")


def main():
    data = load_nifty50(INPUT_FILE)
    buys, sells = top_buy_sell(data)
    create_dashboard(data, buys, sells)


if __name__ == "__main__":
    main()
