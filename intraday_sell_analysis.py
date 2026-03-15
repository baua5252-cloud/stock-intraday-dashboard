"""
Intraday Sell-Side Analysis — 13-Mar-2026 Pre-Open Market Data
Statistical analysis to identify Nifty 50 stocks with highest probability
of further price decline during today's trading session.
"""

import os
import re
import numpy as np
import pandas as pd
from scipy import stats

# ── Config ───────────────────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(DATA_DIR, "MW-Pre-Open-Market-13-Mar-2026.csv")

# ── Helpers ──────────────────────────────────────────────────────────────
def clean_col(c):
    return re.sub(r"\s+", " ", c.replace("\n", " ").strip())

def parse_num(s):
    cleaned = (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")

# ── Load Data ────────────────────────────────────────────────────────────
raw = pd.read_csv(FILE)
raw.columns = [clean_col(c) for c in raw.columns]
cmap = {c.upper(): c for c in raw.columns}

df = pd.DataFrame()
df["Symbol"]       = raw[cmap["SYMBOL"]].str.strip()
df["Prev_Close"]   = parse_num(raw[cmap["PREV. CLOSE"]])
df["IEP"]          = parse_num(raw[cmap["IEP"]])
df["Change"]       = parse_num(raw[cmap["CHNG"]])
df["Pct_Change"]   = parse_num(raw[cmap["%CHNG"]])
df["Final"]        = parse_num(raw[cmap["FINAL"]])
df["Volume"]       = parse_num(raw[cmap["FINAL QUANTITY"]])
df["Value_Cr"]     = parse_num(raw[cmap["VALUE (₹ CRORES)"]])
df["FFM_Cap_Cr"]   = parse_num(raw[cmap["FFM CAP (₹ CRORES)"]])
df["High_52W"]     = parse_num(raw[cmap["NM 52W H"]])
df["Low_52W"]      = parse_num(raw[cmap["NM 52W L"]])

# ── Derived Metrics ──────────────────────────────────────────────────────
df["Pct_Change"]   = df["Pct_Change"].fillna(0)
df["Gap_Pct"]      = ((df["IEP"] - df["Prev_Close"]) / df["Prev_Close"] * 100)

# Distance from 52-week high/low (normalised 0-100 range)
df["Range_52W"]    = df["High_52W"] - df["Low_52W"]
df["Dist_From_High_Pct"] = ((df["High_52W"] - df["IEP"]) / df["Range_52W"] * 100)
df["Dist_From_Low_Pct"]  = ((df["IEP"] - df["Low_52W"]) / df["Range_52W"] * 100)

# Volume-weighted value intensity (proxy for selling pressure)
median_val = df["Value_Cr"].median()
df["Value_Intensity"] = df["Value_Cr"] / median_val

# Relative Strength proxy: where the stock sits in its 52-week range
df["RS_52W"] = df["Dist_From_Low_Pct"]  # 0 = at 52W low, 100 = at 52W high

# ── Statistical Analysis ─────────────────────────────────────────────────
print("=" * 80)
print("  INTRADAY SELL-SIDE STATISTICAL ANALYSIS — 13 Mar 2026 (Pre-Open Data)")
print("=" * 80)

# 1. Market-wide summary
total_stocks = len(df)
gainers = (df["Pct_Change"] > 0).sum()
losers  = (df["Pct_Change"] < 0).sum()
unchanged = (df["Pct_Change"] == 0).sum()

mean_chg = df["Pct_Change"].mean()
median_chg = df["Pct_Change"].median()
std_chg = df["Pct_Change"].std()
skew_chg = df["Pct_Change"].skew()
kurt_chg = df["Pct_Change"].kurtosis()

# One-sample t-test: is mean change significantly different from 0?
t_stat, p_value = stats.ttest_1samp(df["Pct_Change"].dropna(), 0)

print("\n📊  MARKET OVERVIEW")
print("-" * 50)
print(f"  Total Stocks:   {total_stocks}")
print(f"  Gainers:        {gainers}  ({gainers/total_stocks*100:.1f}%)")
print(f"  Losers:         {losers}  ({losers/total_stocks*100:.1f}%)")
print(f"  Unchanged:      {unchanged}")
print(f"\n  Mean  % Change: {mean_chg:+.3f}%")
print(f"  Median % Chng:  {median_chg:+.3f}%")
print(f"  Std Dev:        {std_chg:.3f}%")
print(f"  Skewness:       {skew_chg:+.3f}  {'(negative = more stocks falling)' if skew_chg < 0 else '(positive = mixed)'}")
print(f"  Kurtosis:       {kurt_chg:+.3f}")
print(f"\n  T-test (H0: mean=0): t={t_stat:.3f},  p={p_value:.4f}")
if p_value < 0.05:
    direction = "BEARISH" if mean_chg < 0 else "BULLISH"
    print(f"  ⚠  Statistically significant {direction} bias (p<0.05)")
else:
    print(f"  ➡  No statistically significant directional bias")

# Advance-Decline ratio
ad_ratio = gainers / losers if losers > 0 else float("inf")
print(f"\n  Advance/Decline: {ad_ratio:.2f}  {'(bearish <1)' if ad_ratio < 1 else '(bullish >1)'}")

# ── Bearish Sentiment Score ──────────────────────────────────────────────
# Composite score (higher = more likely to fall further during the day)
# Factors:
#   1) Gap-down magnitude (larger gap-down → momentum selling)
#   2) High value/volume (institutional selling pressure)
#   3) Near 52-week low (weak stock, support break risk)
#   4) Far from 52-week high (downtrend confirmation)

# Z-score normalise each factor
def zscore(s):
    return (s - s.mean()) / s.std() if s.std() > 0 else s * 0

df["Z_Gap"]       = zscore(-df["Pct_Change"])       # more negative change → higher score
df["Z_Volume"]    = zscore(df["Value_Intensity"])    # higher value → higher selling pressure
df["Z_Weakness"]  = zscore(100 - df["RS_52W"])       # closer to 52W low → weaker
df["Z_DistHigh"]  = zscore(df["Dist_From_High_Pct"])  # farther from high → downtrend

# Weighted composite
df["Sell_Score"] = (
    0.40 * df["Z_Gap"] +
    0.25 * df["Z_Volume"] +
    0.20 * df["Z_Weakness"] +
    0.15 * df["Z_DistHigh"]
)

# Rank
df["Sell_Rank"] = df["Sell_Score"].rank(ascending=False).astype(int)

# ── Top Sell Candidates ──────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  🔴 TOP SELL / SHORT CANDIDATES (Highest probability of further decline)")
print("=" * 80)

top_sell = df.nsmallest(15, "Sell_Rank")[
    ["Sell_Rank", "Symbol", "Prev_Close", "IEP", "Pct_Change",
     "Value_Cr", "RS_52W", "Dist_From_High_Pct", "Sell_Score"]
].reset_index(drop=True)

print(f"\n{'Rank':<5} {'Symbol':<14} {'Prev Cl':>10} {'IEP':>10} {'%Chg':>8} "
      f"{'Val(Cr)':>9} {'52W Pos%':>9} {'FromHi%':>9} {'Score':>8}")
print("-" * 90)
for _, r in top_sell.iterrows():
    print(f"{int(r['Sell_Rank']):<5} {r['Symbol']:<14} {r['Prev_Close']:>10.2f} "
          f"{r['IEP']:>10.2f} {r['Pct_Change']:>+8.2f} {r['Value_Cr']:>9.2f} "
          f"{r['RS_52W']:>9.1f} {r['Dist_From_High_Pct']:>9.1f} {r['Sell_Score']:>8.2f}")

# ── Stocks Near 52-Week Low (Support Break Risk) ────────────────────────
print("\n\n" + "=" * 80)
print("  ⚠  STOCKS NEAR 52-WEEK LOW (Support Break Risk — High Sell Priority)")
print("=" * 80)
near_low = df[df["RS_52W"] < 15].sort_values("RS_52W")
if len(near_low):
    for _, r in near_low.iterrows():
        gap = r["IEP"] - r["Low_52W"]
        print(f"  {r['Symbol']:<14}  IEP: ₹{r['IEP']:>10.2f}  |  52W Low: ₹{r['Low_52W']:>10.2f}  "
              f"|  Gap: ₹{gap:>8.2f}  |  Range%: {r['RS_52W']:.1f}%")
else:
    print("  No stocks currently within 15% of their 52-week low range.")

# ── Large Gap-Down with High Volume (Selling Pressure) ──────────────────
print("\n\n" + "=" * 80)
print("  📉 GAP-DOWN + HIGH VOLUME (Institutional Selling Pressure)")
print("=" * 80)
high_vol_threshold = df["Value_Cr"].quantile(0.75)
gap_down_vol = df[(df["Pct_Change"] < -0.5) & (df["Value_Cr"] > high_vol_threshold)].sort_values("Pct_Change")
if len(gap_down_vol):
    for _, r in gap_down_vol.iterrows():
        print(f"  {r['Symbol']:<14}  %Chg: {r['Pct_Change']:>+6.2f}%  |  "
              f"Value: ₹{r['Value_Cr']:>8.2f} Cr  |  Volume: {r['Volume']:>12,.0f}")
else:
    print("  No stocks matching criteria.")

# ── Stocks in Downtrend (Far From 52-Week High) ─────────────────────────
print("\n\n" + "=" * 80)
print("  📉 STOCKS IN STRONG DOWNTREND (>40% below 52-week high)")
print("=" * 80)
downtrend = df[df["Dist_From_High_Pct"] > 40].sort_values("Dist_From_High_Pct", ascending=False)
if len(downtrend):
    for _, r in downtrend.iterrows():
        print(f"  {r['Symbol']:<14}  IEP: ₹{r['IEP']:>10.2f}  |  52W High: ₹{r['High_52W']:>10.2f}  "
              f"|  Down: {r['Dist_From_High_Pct']:.1f}%  |  Today: {r['Pct_Change']:>+.2f}%")
else:
    print("  No stocks >40% below 52W high.")

# ── Gainers to Avoid Selling ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  🟢 STOCKS SHOWING STRENGTH (Avoid Selling / Potential Buy)")
print("=" * 80)
strong = df[df["Pct_Change"] > 0].sort_values("Pct_Change", ascending=False)
for _, r in strong.iterrows():
    print(f"  {r['Symbol']:<14}  %Chg: {r['Pct_Change']:>+6.2f}%  |  "
          f"IEP: ₹{r['IEP']:>10.2f}  |  52W Pos: {r['RS_52W']:.1f}%")

# ── Sector Analysis (Approximation) ─────────────────────────────────────
sector_map = {
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "SBIN": "Banking",
    "KOTAKBANK": "Banking", "AXISBANK": "Banking",
    "BAJFINANCE": "NBFC", "BAJAJFINSV": "NBFC", "SHRIRAMFIN": "NBFC",
    "JIOFIN": "NBFC", "HDFCLIFE": "Insurance", "SBILIFE": "Insurance",
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT", "TECHM": "IT",
    "RELIANCE": "Oil & Gas", "ONGC": "Oil & Gas",
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "DRREDDY": "Pharma",
    "APOLLOHOSP": "Healthcare", "MAXHEALTH": "Healthcare",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "LT": "Infra", "ADANIPORTS": "Infra", "ADANIENT": "Conglomerate",
    "BHARTIARTL": "Telecom", "ITC": "FMCG", "HINDUNILVR": "FMCG",
    "NESTLEIND": "FMCG", "TATACONSUM": "FMCG",
    "MARUTI": "Auto", "BAJAJ-AUTO": "Auto", "EICHERMOT": "Auto",
    "M&M": "Auto", "TMPV": "Auto",
    "ASIANPAINT": "Paints", "TITAN": "Consumer", "TRENT": "Retail",
    "NTPC": "Power", "POWERGRID": "Power", "COALINDIA": "Mining",
    "BEL": "Defence", "GRASIM": "Cement", "ULTRACEMCO": "Cement",
    "ETERNAL": "Internet", "INDIGO": "Aviation",
}
df["Sector"] = df["Symbol"].map(sector_map).fillna("Other")

print("\n\n" + "=" * 80)
print("  🏭 SECTOR-WISE ANALYSIS")
print("=" * 80)
sector_stats = df.groupby("Sector").agg(
    Stocks=("Symbol", "count"),
    Avg_Chg=("Pct_Change", "mean"),
    Med_Chg=("Pct_Change", "median"),
    Total_Val=("Value_Cr", "sum"),
).sort_values("Avg_Chg")

print(f"\n{'Sector':<16} {'Stocks':>6} {'Avg %Chg':>10} {'Med %Chg':>10} {'Total Val':>12}")
print("-" * 60)
for sec, r in sector_stats.iterrows():
    marker = "🔴" if r["Avg_Chg"] < -0.5 else ("🟢" if r["Avg_Chg"] > 0 else "⚪")
    print(f"  {marker} {sec:<14} {int(r['Stocks']):>4} {r['Avg_Chg']:>+10.2f}% "
          f"{r['Med_Chg']:>+10.2f}% {r['Total_Val']:>12.2f} Cr")

# ── Correlation Analysis ─────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  📈 KEY CORRELATIONS")
print("=" * 80)
corr_pairs = [
    ("Pct_Change", "Value_Cr", "% Change vs Value Traded"),
    ("Pct_Change", "Volume", "% Change vs Volume"),
    ("Pct_Change", "RS_52W", "% Change vs 52W Position"),
    ("Pct_Change", "FFM_Cap_Cr", "% Change vs Free-Float Mkt Cap"),
]
for c1, c2, label in corr_pairs:
    valid = df[[c1, c2]].dropna()
    if len(valid) > 2:
        r_val, p_val = stats.pearsonr(valid[c1], valid[c2])
        sig = "***" if p_val < 0.01 else ("**" if p_val < 0.05 else ("*" if p_val < 0.1 else ""))
        print(f"  {label:<40}  r={r_val:+.3f}  p={p_val:.4f} {sig}")

# ── Percentile Analysis ──────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  📊 DISTRIBUTION OF PRE-OPEN % CHANGES")
print("=" * 80)
pctiles = [5, 10, 25, 50, 75, 90, 95]
for p in pctiles:
    val = np.percentile(df["Pct_Change"].dropna(), p)
    print(f"  P{p:>2}: {val:>+8.3f}%")

# ── Final Verdict ────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  🎯 FINAL VERDICT & ACTIONABLE SUMMARY")
print("=" * 80)

if mean_chg < -0.5 and ad_ratio < 0.5:
    outlook = "STRONGLY BEARISH"
elif mean_chg < -0.3 and ad_ratio < 0.7:
    outlook = "BEARISH"
elif mean_chg < 0 and ad_ratio < 1:
    outlook = "MODERATELY BEARISH"
elif abs(mean_chg) < 0.2:
    outlook = "NEUTRAL / RANGE-BOUND"
else:
    outlook = "CAUTIOUSLY BULLISH"

print(f"\n  Market Outlook: {outlook}")
print(f"  Advance/Decline: {ad_ratio:.2f} | Mean Change: {mean_chg:+.2f}% | Losers: {losers}/{total_stocks}")

print(f"\n  ── TOP 5 SELL RECOMMENDATIONS (Intraday Short) ──")
top5 = df.nsmallest(5, "Sell_Rank")
for _, r in top5.iterrows():
    # Estimate potential target: if gap-down continues with similar momentum
    target_low = r["IEP"] * (1 + r["Pct_Change"]/100)  # simple momentum extension
    sl = r["Prev_Close"]  # stop loss at previous close
    print(f"  #{int(r['Sell_Rank'])}  {r['Symbol']:<14}  "
          f"Entry ≈ ₹{r['IEP']:.2f}  |  SL: ₹{sl:.2f}  |  Target: ₹{target_low:.2f}  "
          f"|  Risk/Reward Note: {r['Pct_Change']:+.2f}% gap")

print(f"\n  ── SECTORS TO SELL ──")
weak_sectors = sector_stats[sector_stats["Avg_Chg"] < -0.8]
for sec, r in weak_sectors.iterrows():
    print(f"    🔴 {sec}: Avg {r['Avg_Chg']:+.2f}%")

print(f"\n  ── SECTORS TO AVOID SELLING (Show Strength) ──")
strong_sectors = sector_stats[sector_stats["Avg_Chg"] > 0]
for sec, r in strong_sectors.iterrows():
    print(f"    🟢 {sec}: Avg {r['Avg_Chg']:+.2f}%")

print("\n\n  ⚠  DISCLAIMER: This is statistical analysis based on pre-open data only.")
print("  Pre-open trends do NOT guarantee intraday direction.")
print("  Always use stop-losses and manage risk. Not financial advice.")
print("=" * 80)

# ── Save detailed report ─────────────────────────────────────────────────
output_dir = os.path.join(DATA_DIR, "output")
os.makedirs(output_dir, exist_ok=True)

report_df = df[["Sell_Rank", "Symbol", "Sector", "Prev_Close", "IEP", "Pct_Change",
                "Volume", "Value_Cr", "FFM_Cap_Cr", "RS_52W", "Dist_From_High_Pct",
                "Sell_Score"]].sort_values("Sell_Rank")
report_df.to_csv(os.path.join(output_dir, "intraday_sell_analysis_13Mar2026.csv"), index=False)
print(f"\n  Detailed report saved to: output/intraday_sell_analysis_13Mar2026.csv")
