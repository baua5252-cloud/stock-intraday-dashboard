import glob
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


THRESHOLD = 6.0
DATA_PATTERN = "MW-Pre-Open-Market-*.csv"
OUT_DIR = "output"
OUT_IMAGE = os.path.join(OUT_DIR, "today_preopen_dashboard.png")
OUT_SUMMARY = os.path.join(OUT_DIR, "today_market_summary.txt")


def clean_col(col: str) -> str:
    return re.sub(r"\s+", " ", col.replace("\n", " ").strip()).upper()


def to_num(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def infer_date(path: str):
    m = re.search(r"(\d{2}-[A-Za-z]{3}-\d{4})", os.path.basename(path))
    if not m:
        return None
    return datetime.strptime(m.group(1), "%d-%b-%Y")


def latest_file() -> str:
    files = glob.glob(DATA_PATTERN)
    if not files:
        raise FileNotFoundError("No pre-open market CSV file found.")

    files_with_date = []
    for f in files:
        d = infer_date(f)
        files_with_date.append((f, d if d is not None else datetime.min))

    files_with_date.sort(key=lambda x: x[1])
    return files_with_date[-1][0]


def load_data(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [clean_col(c) for c in raw.columns]
    cmap = {c: c for c in raw.columns}

    symbol_col = cmap.get("SYMBOL")
    pct_col = cmap.get("%CHNG")
    qty_col = cmap.get("FINAL QUANTITY")
    value_col = cmap.get("VALUE (₹ CRORES)")
    iep_col = cmap.get("IEP")

    if not symbol_col or not pct_col:
        raise ValueError("Expected columns SYMBOL and %CHNG are missing.")

    df = pd.DataFrame()
    df["Symbol"] = raw[symbol_col].astype(str).str.strip()
    df["PctChg"] = to_num(raw[pct_col])
    df["Qty"] = to_num(raw[qty_col]) if qty_col else np.nan
    df["ValueCr"] = to_num(raw[value_col]) if value_col else np.nan
    df["IEP"] = to_num(raw[iep_col]) if iep_col else np.nan

    return df.dropna(subset=["Symbol", "PctChg"]).copy()


def choose_market_bias(df: pd.DataFrame) -> str:
    adv = int((df["PctChg"] > 0).sum())
    dec = int((df["PctChg"] < 0).sum())
    mean_ret = float(df["PctChg"].mean())
    breadth = (adv / dec) if dec > 0 else np.inf

    if mean_ret > 0 and breadth >= 1.2:
        return "BULLISH"
    if mean_ret < 0 and breadth <= 0.9:
        return "BEARISH"
    return "SIDEWAYS / MIXED"


def top_table(df: pd.DataFrame, side: str, n: int = 10) -> pd.DataFrame:
    if side == "buy":
        subset = df[df["PctChg"] >= THRESHOLD].copy()
        subset["Liquidity"] = subset["ValueCr"].fillna(0) * 100 + np.log1p(subset["Qty"].fillna(0))
        subset = subset.sort_values(["Liquidity", "PctChg"], ascending=False)
    else:
        subset = df[df["PctChg"] <= -THRESHOLD].copy()
        subset["Liquidity"] = subset["ValueCr"].fillna(0) * 100 + np.log1p(subset["Qty"].fillna(0))
        subset = subset.sort_values(["Liquidity", "PctChg"], ascending=[False, True])

    cols = ["Symbol", "PctChg", "Qty", "ValueCr", "IEP"]
    out = subset[cols].head(n).copy()
    out["PctChg"] = out["PctChg"].round(2)
    out["ValueCr"] = out["ValueCr"].round(2)
    return out


def render_dashboard(df: pd.DataFrame, buy_df: pd.DataFrame, sell_df: pd.DataFrame, source_file: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    adv = int((df["PctChg"] > 0).sum())
    dec = int((df["PctChg"] < 0).sum())
    mean_ret = float(df["PctChg"].mean())
    std_ret = float(df["PctChg"].std(ddof=1))
    gt6 = int((df["PctChg"].abs() >= THRESHOLD).sum())
    up6 = int((df["PctChg"] >= THRESHOLD).sum())
    dn6 = int((df["PctChg"] <= -THRESHOLD).sum())
    bias = choose_market_bias(df)

    fig = plt.figure(figsize=(16, 10), dpi=140)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.45, 0.55], width_ratios=[1, 1])

    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    fig.patch.set_facecolor("#f7fbff")
    ax0.axis("off")
    ax1.axis("off")
    ax2.axis("off")

    title = "INTRADAY PRE-OPEN DASHBOARD (|%CHNG| >= 6%)"
    subtitle = f"Source: {os.path.basename(source_file)}"
    summary = (
        f"Market Bias: {bias} | Advancers: {adv} | Decliners: {dec} | "
        f"Mean %Chg: {mean_ret:.2f} | Std %Chg: {std_ret:.2f} | Movers >=6%: {gt6} (Up: {up6}, Down: {dn6})"
    )
    timing = (
        "Intraday Timing (medium volatility): Entry 09:35-10:00 after ORB/VWAP confirmation, "
        "risk control with SL, scale-out 14:30-15:15, square-off by close."
    )

    ax0.text(0.01, 0.83, title, fontsize=18, fontweight="bold", color="#0f2744")
    ax0.text(0.01, 0.66, subtitle, fontsize=11, color="#30475e")
    ax0.text(0.01, 0.46, summary, fontsize=12, color="#1f3b57")
    ax0.text(0.01, 0.27, timing, fontsize=11, color="#1f3b57")

    notes = [
        "Buy Logic: %CHNG >= 6 with higher ValueCr/Qty liquidity",
        "Sell Logic: %CHNG <= -6 with higher ValueCr/Qty liquidity",
        "Use ORB breakout/breakdown and VWAP reclaim/reject for entries",
        "Do not trade illiquid symbols despite high % move",
    ]
    for i, txt in enumerate(notes):
        ax0.text(0.02, 0.11 - (i * 0.07), f"- {txt}", fontsize=10, color="#3b4f63")

    ax1.set_title("Top Buy Candidates", fontsize=13, fontweight="bold", color="#0f5132")
    if buy_df.empty:
        ax1.text(0.02, 0.5, "No buy candidates >= 6%", fontsize=11)
    else:
        t1 = ax1.table(cellText=buy_df.values, colLabels=buy_df.columns, loc="center")
        t1.auto_set_font_size(False)
        t1.set_fontsize(9)
        t1.scale(1, 1.3)

    ax2.set_title("Top Sell Candidates", fontsize=13, fontweight="bold", color="#842029")
    if sell_df.empty:
        ax2.text(0.02, 0.5, "No sell candidates <= -6%", fontsize=11)
    else:
        t2 = ax2.table(cellText=sell_df.values, colLabels=sell_df.columns, loc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(9)
        t2.scale(1, 1.3)

    plt.tight_layout()
    plt.savefig(OUT_IMAGE, bbox_inches="tight")
    plt.close(fig)

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(title + "\n")
        f.write(subtitle + "\n\n")
        f.write(summary + "\n")
        f.write("\nTop Buy Candidates:\n")
        f.write(buy_df.to_string(index=False) + "\n")
        f.write("\nTop Sell Candidates:\n")
        f.write(sell_df.to_string(index=False) + "\n")


def main() -> None:
    src = latest_file()
    df = load_data(src)
    buy_df = top_table(df, "buy", n=10)
    sell_df = top_table(df, "sell", n=10)
    render_dashboard(df, buy_df, sell_df, src)
    print(f"Dashboard image created: {OUT_IMAGE}")
    print(f"Summary created: {OUT_SUMMARY}")
    print(f"Market bias today: {choose_market_bias(df)}")


if __name__ == "__main__":
    main()
