"""
Full Intraday Sell-Side Dashboard — 13-Mar-2026
Generates a multi-panel PNG dashboard with statistical & financial analysis
to identify which Nifty 50 shares to SELL (short) for intraday profit.
"""

import os
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

# ── Config ───────────────────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(DATA_DIR, "MW-Pre-Open-Market-13-Mar-2026.csv")
OUT_DIR = os.path.join(DATA_DIR, "output")
OUT_IMAGE = os.path.join(OUT_DIR, "intraday_sell_dashboard_13Mar2026.png")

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
df["Symbol"]     = raw[cmap["SYMBOL"]].str.strip()
df["Prev_Close"] = parse_num(raw[cmap["PREV. CLOSE"]])
df["IEP"]        = parse_num(raw[cmap["IEP"]])
df["Change"]     = parse_num(raw[cmap["CHNG"]])
df["Pct_Change"] = parse_num(raw[cmap["%CHNG"]])
df["Final"]      = parse_num(raw[cmap["FINAL"]])
df["Volume"]     = parse_num(raw[cmap["FINAL QUANTITY"]])
df["Value_Cr"]   = parse_num(raw[cmap["VALUE (₹ CRORES)"]])
df["FFM_Cap_Cr"] = parse_num(raw[cmap["FFM CAP (₹ CRORES)"]])
df["High_52W"]   = parse_num(raw[cmap["NM 52W H"]])
df["Low_52W"]    = parse_num(raw[cmap["NM 52W L"]])

df["Pct_Change"] = df["Pct_Change"].fillna(0)

# ── Derived Metrics ──────────────────────────────────────────────────────
df["Range_52W"]          = df["High_52W"] - df["Low_52W"]
df["Dist_From_High_Pct"] = ((df["High_52W"] - df["IEP"]) / df["Range_52W"] * 100)
df["Dist_From_Low_Pct"]  = ((df["IEP"] - df["Low_52W"]) / df["Range_52W"] * 100)
df["RS_52W"]             = df["Dist_From_Low_Pct"]
median_val               = df["Value_Cr"].median()
df["Value_Intensity"]    = df["Value_Cr"] / median_val

# Sector map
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

# ── Sell Score (composite) ───────────────────────────────────────────────
def zscore(s):
    return (s - s.mean()) / s.std() if s.std() > 0 else s * 0

df["Z_Gap"]      = zscore(-df["Pct_Change"])
df["Z_Volume"]   = zscore(df["Value_Intensity"])
df["Z_Weakness"] = zscore(100 - df["RS_52W"])
df["Z_DistHigh"] = zscore(df["Dist_From_High_Pct"])

df["Sell_Score"] = (0.40 * df["Z_Gap"] + 0.25 * df["Z_Volume"]
                    + 0.20 * df["Z_Weakness"] + 0.15 * df["Z_DistHigh"])
df["Sell_Rank"]  = df["Sell_Score"].rank(ascending=False).astype(int)

# ── Stats ────────────────────────────────────────────────────────────────
total   = len(df)
gainers = int((df["Pct_Change"] > 0).sum())
losers  = int((df["Pct_Change"] < 0).sum())
unch    = int((df["Pct_Change"] == 0).sum())
mean_c  = df["Pct_Change"].mean()
med_c   = df["Pct_Change"].median()
std_c   = df["Pct_Change"].std()
skew_c  = df["Pct_Change"].skew()
t_stat, p_val = stats.ttest_1samp(df["Pct_Change"].dropna(), 0)
ad_ratio = gainers / losers if losers > 0 else float("inf")

if mean_c < -0.5 and ad_ratio < 0.5:
    outlook = "STRONGLY BEARISH"
elif mean_c < -0.3 and ad_ratio < 0.7:
    outlook = "BEARISH"
elif mean_c < 0 and ad_ratio < 1:
    outlook = "MODERATELY BEARISH"
elif abs(mean_c) < 0.2:
    outlook = "NEUTRAL"
else:
    outlook = "BULLISH"

outlook_color = {"STRONGLY BEARISH": "#b71c1c", "BEARISH": "#c62828",
                 "MODERATELY BEARISH": "#d84315", "NEUTRAL": "#f9a825",
                 "BULLISH": "#2e7d32"}.get(outlook, "#333")

# ── Sector stats ─────────────────────────────────────────────────────────
sector_stats = df.groupby("Sector").agg(
    Avg_Chg=("Pct_Change", "mean"),
    Count=("Symbol", "count"),
    Total_Val=("Value_Cr", "sum"),
).sort_values("Avg_Chg")

# ── Top sell candidates ──────────────────────────────────────────────────
top_sell = df.nsmallest(10, "Sell_Rank").copy()
top_sell["Target"] = (top_sell["IEP"] * (1 + top_sell["Pct_Change"] / 100)).round(2)
top_sell["SL"]     = top_sell["Prev_Close"]
top_sell["Risk"]   = ((top_sell["SL"] - top_sell["IEP"]) / top_sell["IEP"] * 100).round(2)
top_sell["Reward"] = ((top_sell["IEP"] - top_sell["Target"]) / top_sell["IEP"] * 100).round(2)
top_sell["RR"]     = (top_sell["Reward"] / top_sell["Risk"]).round(2)

# =====================================================================
#  BUILD THE DASHBOARD IMAGE
# =====================================================================
os.makedirs(OUT_DIR, exist_ok=True)

fig = plt.figure(figsize=(26, 34), dpi=150, facecolor="#0d1117")
outer = gridspec.GridSpec(6, 1, figure=fig, hspace=0.30,
                          height_ratios=[0.08, 0.12, 0.18, 0.22, 0.22, 0.18])

# ── Colour palette ───────────────────────────────────────────────────────
BG       = "#0d1117"
CARD_BG  = "#161b22"
WHITE    = "#e6edf3"
GREEN    = "#3fb950"
RED      = "#f85149"
YELLOW   = "#d29922"
BLUE     = "#58a6ff"
GRAY     = "#8b949e"
HEADER   = "#58a6ff"

def card_bg(ax):
    ax.set_facecolor(CARD_BG)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
        spine.set_linewidth(0.8)

# ═══════════════════════════════════════════════════════════════════════
# ROW 0: TITLE BAR
# ═══════════════════════════════════════════════════════════════════════
ax_title = fig.add_subplot(outer[0])
ax_title.set_facecolor(BG)
ax_title.axis("off")

ax_title.text(0.50, 0.80,
    "NIFTY 50  INTRADAY SELL-SIDE DASHBOARD",
    fontsize=28, fontweight="bold", color=HEADER,
    ha="center", va="top", transform=ax_title.transAxes)
ax_title.text(0.50, 0.35,
    f"13-Mar-2026  |  Pre-Open Statistical & Financial Analysis  |  Generated {datetime.now():%H:%M}",
    fontsize=14, color=GRAY, ha="center", va="top", transform=ax_title.transAxes)

# ═══════════════════════════════════════════════════════════════════════
# ROW 1: KPI CARDS
# ═══════════════════════════════════════════════════════════════════════
inner1 = outer[1].subgridspec(1, 7, wspace=0.25)

kpis = [
    ("OUTLOOK",        outlook,            outlook_color),
    ("ADV / DEC",      f"{gainers} / {losers}", RED if losers > gainers else GREEN),
    ("MEAN %CHG",      f"{mean_c:+.2f}%",  RED if mean_c < 0 else GREEN),
    ("MEDIAN %CHG",    f"{med_c:+.2f}%",   RED if med_c < 0 else GREEN),
    ("T-TEST p",       f"{p_val:.4f}",     RED if p_val < 0.05 else GRAY),
    ("SKEWNESS",       f"{skew_c:+.2f}",   RED if skew_c < 0 else GREEN),
    ("A/D RATIO",      f"{ad_ratio:.2f}",  RED if ad_ratio < 1 else GREEN),
]

for i, (label, value, color) in enumerate(kpis):
    ax = fig.add_subplot(inner1[i])
    card_bg(ax)
    ax.axis("off")
    ax.text(0.50, 0.75, label, fontsize=11, fontweight="bold", color=GRAY,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, 0.35, str(value), fontsize=16, fontweight="bold", color=color,
            ha="center", va="center", transform=ax.transAxes)

# ═══════════════════════════════════════════════════════════════════════
# ROW 2: HISTOGRAM + WATERFALL BAR CHART (all 50 stocks)
# ═══════════════════════════════════════════════════════════════════════
inner2 = outer[2].subgridspec(1, 2, wspace=0.15)

# -- Histogram --
ax_hist = fig.add_subplot(inner2[0])
card_bg(ax_hist)
bins = np.linspace(df["Pct_Change"].min() - 0.1, df["Pct_Change"].max() + 0.1, 18)
n_vals, _, patches = ax_hist.hist(df["Pct_Change"], bins=bins, edgecolor="#30363d", linewidth=0.6)
for patch, left_edge in zip(patches, bins):
    patch.set_facecolor(GREEN if left_edge >= 0 else RED)
    patch.set_alpha(0.85)

ax_hist.axvline(0, color=YELLOW, linestyle="--", linewidth=1.5, alpha=0.7)
ax_hist.axvline(mean_c, color=BLUE, linestyle="-", linewidth=2, label=f"Mean {mean_c:+.2f}%")
ax_hist.set_title("Distribution of Pre-Open % Changes", fontsize=14,
                  fontweight="bold", color=WHITE, pad=10)
ax_hist.set_xlabel("% Change", fontsize=11, color=GRAY)
ax_hist.set_ylabel("Number of Stocks", fontsize=11, color=GRAY)
ax_hist.legend(fontsize=10, facecolor=CARD_BG, edgecolor="#30363d", labelcolor=WHITE)
ax_hist.tick_params(colors=GRAY)

# -- Waterfall: All 50 stocks sorted by % change --
ax_water = fig.add_subplot(inner2[1])
card_bg(ax_water)
sorted_df = df.sort_values("Pct_Change")
colors_bar = [GREEN if x > 0 else (YELLOW if x == 0 else RED) for x in sorted_df["Pct_Change"]]
ax_water.barh(range(len(sorted_df)), sorted_df["Pct_Change"], color=colors_bar, height=0.7, alpha=0.85)
ax_water.set_yticks(range(len(sorted_df)))
ax_water.set_yticklabels(sorted_df["Symbol"], fontsize=7, color=GRAY)
ax_water.axvline(0, color=YELLOW, linestyle="--", linewidth=1, alpha=0.5)
ax_water.set_title("All 50 Stocks: Pre-Open % Change (Sorted)", fontsize=14,
                   fontweight="bold", color=WHITE, pad=10)
ax_water.set_xlabel("% Change", fontsize=11, color=GRAY)
ax_water.tick_params(colors=GRAY)

# ═══════════════════════════════════════════════════════════════════════
# ROW 3: SELL TABLE + SECTOR HEATMAP
# ═══════════════════════════════════════════════════════════════════════
inner3 = outer[3].subgridspec(1, 2, wspace=0.12)

# -- Sell Recommendations Table --
ax_table = fig.add_subplot(inner3[0])
ax_table.set_facecolor(CARD_BG)
ax_table.axis("off")
ax_table.set_title("TOP 10 SELL RECOMMENDATIONS (Short for Intraday Profit)",
                   fontsize=15, fontweight="bold", color=RED, pad=14, loc="left")

table_data = top_sell[["Sell_Rank", "Symbol", "IEP", "Pct_Change", "SL",
                        "Target", "Risk", "Reward", "Value_Cr", "RS_52W"]].values.tolist()
col_labels = ["Rank", "Symbol", "Entry ₹", "%Chg", "SL ₹",
              "Target ₹", "Risk%", "Reward%", "Val(Cr)", "52W Pos%"]

tbl = ax_table.table(cellText=table_data, colLabels=col_labels, loc="center",
                     cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.0, 1.65)

# Style header
for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor("#30363d")
    if row == 0:
        cell.set_facecolor("#21262d")
        cell.set_text_props(color=HEADER, fontweight="bold", fontsize=9.5)
    else:
        cell.set_facecolor(CARD_BG)
        cell.set_text_props(color=WHITE, fontsize=9)
        # Highlight % change red
        if col == 3:
            cell.set_text_props(color=RED, fontweight="bold")
        if col == 1:
            cell.set_text_props(color=YELLOW, fontweight="bold")

# -- Sector Heatmap --
ax_sec = fig.add_subplot(inner3[1])
card_bg(ax_sec)

sec_sorted = sector_stats.sort_values("Avg_Chg")
sec_colors = [GREEN if v > 0 else (RED if v < -0.5 else "#d29922") for v in sec_sorted["Avg_Chg"]]
bars = ax_sec.barh(sec_sorted.index, sec_sorted["Avg_Chg"], color=sec_colors, height=0.65, alpha=0.88)
ax_sec.axvline(0, color=GRAY, linestyle="--", linewidth=1, alpha=0.5)

# Add count labels
for bar, (sec, row) in zip(bars, sec_sorted.iterrows()):
    width = bar.get_width()
    label_x = width - 0.05 if width < 0 else width + 0.02
    ax_sec.text(label_x, bar.get_y() + bar.get_height()/2,
                f"(n={int(row['Count'])})", fontsize=8, color=GRAY, va="center")

ax_sec.set_title("Sector-Wise Avg % Change (Sell Weak Sectors)", fontsize=14,
                 fontweight="bold", color=WHITE, pad=10)
ax_sec.set_xlabel("Average % Change", fontsize=11, color=GRAY)
ax_sec.tick_params(colors=GRAY, labelsize=10)
for label in ax_sec.get_yticklabels():
    label.set_color(WHITE)

# ═══════════════════════════════════════════════════════════════════════
# ROW 4: SCATTER PLOTS (Financial Analysis)
# ═══════════════════════════════════════════════════════════════════════
inner4 = outer[4].subgridspec(1, 3, wspace=0.20)

# -- Scatter 1: % Change vs Value Traded (selling pressure) --
ax_s1 = fig.add_subplot(inner4[0])
card_bg(ax_s1)
sc1_colors = [RED if p < 0 else GREEN for p in df["Pct_Change"]]
ax_s1.scatter(df["Value_Cr"], df["Pct_Change"], c=sc1_colors, s=50, alpha=0.75, edgecolors="#30363d", linewidth=0.5)
# Label top sell candidates
for _, r in top_sell.head(5).iterrows():
    ax_s1.annotate(r["Symbol"], (r["Value_Cr"], r["Pct_Change"]),
                   fontsize=7, color=YELLOW, fontweight="bold",
                   xytext=(5, 5), textcoords="offset points")
# Regression line
valid = df[["Value_Cr", "Pct_Change"]].dropna()
if len(valid) > 2:
    z = np.polyfit(valid["Value_Cr"], valid["Pct_Change"], 1)
    x_line = np.linspace(valid["Value_Cr"].min(), valid["Value_Cr"].max(), 50)
    ax_s1.plot(x_line, np.polyval(z, x_line), color=BLUE, linewidth=1.5, linestyle="--", alpha=0.7)
r_val, r_p = stats.pearsonr(valid["Value_Cr"], valid["Pct_Change"])
ax_s1.set_title(f"Selling Pressure: %Chg vs Value\nr={r_val:+.3f}, p={r_p:.3f}",
                fontsize=12, fontweight="bold", color=WHITE, pad=8)
ax_s1.set_xlabel("Value Traded (₹ Cr)", fontsize=10, color=GRAY)
ax_s1.set_ylabel("% Change", fontsize=10, color=GRAY)
ax_s1.axhline(0, color=GRAY, linestyle=":", linewidth=0.7, alpha=0.5)
ax_s1.tick_params(colors=GRAY)

# -- Scatter 2: % Change vs 52W Position (weakness analysis) --
ax_s2 = fig.add_subplot(inner4[1])
card_bg(ax_s2)
sc2_colors = [RED if p < 0 else GREEN for p in df["Pct_Change"]]
ax_s2.scatter(df["RS_52W"], df["Pct_Change"], c=sc2_colors, s=50, alpha=0.75, edgecolors="#30363d", linewidth=0.5)
for _, r in top_sell.head(5).iterrows():
    ax_s2.annotate(r["Symbol"], (r["RS_52W"], r["Pct_Change"]),
                   fontsize=7, color=YELLOW, fontweight="bold",
                   xytext=(5, -10), textcoords="offset points")
valid2 = df[["RS_52W", "Pct_Change"]].dropna()
if len(valid2) > 2:
    z2 = np.polyfit(valid2["RS_52W"], valid2["Pct_Change"], 1)
    x_line2 = np.linspace(valid2["RS_52W"].min(), valid2["RS_52W"].max(), 50)
    ax_s2.plot(x_line2, np.polyval(z2, x_line2), color=BLUE, linewidth=1.5, linestyle="--", alpha=0.7)
r2, p2 = stats.pearsonr(valid2["RS_52W"], valid2["Pct_Change"])
ax_s2.set_title(f"52W Weakness: %Chg vs 52W Position\nr={r2:+.3f}, p={p2:.3f}",
                fontsize=12, fontweight="bold", color=WHITE, pad=8)
ax_s2.set_xlabel("52-Week Range Position (%)", fontsize=10, color=GRAY)
ax_s2.set_ylabel("% Change", fontsize=10, color=GRAY)
ax_s2.axhline(0, color=GRAY, linestyle=":", linewidth=0.7, alpha=0.5)
ax_s2.tick_params(colors=GRAY)

# -- Scatter 3: % Change vs Free-Float Market Cap --
ax_s3 = fig.add_subplot(inner4[2])
card_bg(ax_s3)
sc3_colors = [RED if p < 0 else GREEN for p in df["Pct_Change"]]
ax_s3.scatter(df["FFM_Cap_Cr"] / 1000, df["Pct_Change"], c=sc3_colors, s=50, alpha=0.75, edgecolors="#30363d", linewidth=0.5)
for _, r in top_sell.head(5).iterrows():
    ax_s3.annotate(r["Symbol"], (r["FFM_Cap_Cr"] / 1000, r["Pct_Change"]),
                   fontsize=7, color=YELLOW, fontweight="bold",
                   xytext=(5, 5), textcoords="offset points")
valid3 = df[["FFM_Cap_Cr", "Pct_Change"]].dropna()
if len(valid3) > 2:
    r3, p3 = stats.pearsonr(valid3["FFM_Cap_Cr"], valid3["Pct_Change"])
else:
    r3, p3 = 0, 1
ax_s3.set_title(f"Size Effect: %Chg vs Market Cap\nr={r3:+.3f}, p={p3:.3f}",
                fontsize=12, fontweight="bold", color=WHITE, pad=8)
ax_s3.set_xlabel("Free-Float Market Cap (₹ '000 Cr)", fontsize=10, color=GRAY)
ax_s3.set_ylabel("% Change", fontsize=10, color=GRAY)
ax_s3.axhline(0, color=GRAY, linestyle=":", linewidth=0.7, alpha=0.5)
ax_s3.tick_params(colors=GRAY)

# ═══════════════════════════════════════════════════════════════════════
# ROW 5: FINAL VERDICT + NEAR 52W LOW + STRATEGY NOTES
# ═══════════════════════════════════════════════════════════════════════
inner5 = outer[5].subgridspec(1, 3, wspace=0.15)

# -- Final Verdict Panel --
ax_v = fig.add_subplot(inner5[0])
ax_v.set_facecolor(CARD_BG)
ax_v.axis("off")
for spine in ax_v.spines.values():
    spine.set_color("#30363d")

verdict_lines = [
    ("MARKET VERDICT", 0.92, 16, HEADER, "bold"),
    (f"Outlook: {outlook}", 0.80, 15, outlook_color, "bold"),
    (f"Advance/Decline: {gainers}/{losers}", 0.70, 12, WHITE, "normal"),
    (f"Mean: {mean_c:+.2f}%  |  Median: {med_c:+.2f}%", 0.61, 12, WHITE, "normal"),
    (f"T-test: t={t_stat:.2f}, p={p_val:.4f}", 0.52, 12, WHITE, "normal"),
    ("Statistically Significant Bearish Bias" if p_val < 0.05 else "No significant bias",
         0.43, 12, RED if p_val < 0.05 else GRAY, "bold"),
    ("", 0.36, 10, GRAY, "normal"),
    ("TOP 5 SELL TARGETS:", 0.30, 12, YELLOW, "bold"),
]
for txt, y, fs, clr, wt in verdict_lines:
    ax_v.text(0.05, y, txt, fontsize=fs, fontweight=wt, color=clr,
              transform=ax_v.transAxes, va="top")

for i, (_, r) in enumerate(top_sell.head(5).iterrows()):
    y_pos = 0.22 - i * 0.05
    ax_v.text(0.05, y_pos,
              f"#{int(r['Sell_Rank'])}  {r['Symbol']}  Entry ₹{r['IEP']:.0f}  →  Target ₹{r['Target']:.0f}  (SL ₹{r['SL']:.0f})",
              fontsize=10, color=WHITE, transform=ax_v.transAxes, va="top",
              fontfamily="monospace")

# -- Near 52W Low Panel --
ax_low = fig.add_subplot(inner5[1])
card_bg(ax_low)

near_low = df[df["RS_52W"] < 15].sort_values("RS_52W").head(10)
if len(near_low):
    y_positions = range(len(near_low))
    bar_colors = [RED if r < 5 else "#d29922" for r in near_low["RS_52W"]]
    ax_low.barh(range(len(near_low)), near_low["RS_52W"], color=bar_colors, height=0.6, alpha=0.85)
    ax_low.set_yticks(range(len(near_low)))
    ax_low.set_yticklabels(near_low["Symbol"], fontsize=9, color=WHITE)
    # Add gap-to-low labels
    for j, (_, r) in enumerate(near_low.iterrows()):
        gap = r["IEP"] - r["Low_52W"]
        ax_low.text(r["RS_52W"] + 0.3, j, f"₹{gap:.0f} above low", fontsize=8, color=GRAY, va="center")

ax_low.axvline(5, color=RED, linestyle="--", linewidth=1, alpha=0.6)
ax_low.set_title("Stocks Near 52-Week Low\n(Support Break = Sell More)", fontsize=13,
                 fontweight="bold", color=RED, pad=10)
ax_low.set_xlabel("Position in 52W Range (%)", fontsize=10, color=GRAY)
ax_low.tick_params(colors=GRAY)

# -- Strategy Notes --
ax_notes = fig.add_subplot(inner5[2])
ax_notes.set_facecolor(CARD_BG)
ax_notes.axis("off")
for spine in ax_notes.spines.values():
    spine.set_color("#30363d")

notes = [
    ("INTRADAY SELL STRATEGY", 0.94, 14, HEADER, "bold"),
    ("", 0.90, 8, GRAY, "normal"),
    ("1. ENTRY: Short at market open (09:15)", 0.84, 11, WHITE, "normal"),
    ("   or after 09:30 ORB breakdown", 0.78, 11, GRAY, "normal"),
    ("", 0.74, 8, GRAY, "normal"),
    ("2. STOP LOSS: Previous close (strict)", 0.68, 11, WHITE, "normal"),
    ("   If price crosses prev close, EXIT", 0.62, 11, RED, "bold"),
    ("", 0.58, 8, GRAY, "normal"),
    ("3. TARGET: Momentum extension", 0.52, 11, WHITE, "normal"),
    ("   (IEP × (1 + gap%))", 0.46, 11, GRAY, "normal"),
    ("", 0.42, 8, GRAY, "normal"),
    ("4. SECTORS TO SHORT:", 0.36, 11, YELLOW, "bold"),
    ("   Banking, Auto, NBFC, Aviation", 0.30, 11, RED, "normal"),
    ("", 0.26, 8, GRAY, "normal"),
    ("5. AVOID: Metals, Oil & Gas, Pharma", 0.20, 11, GREEN, "normal"),
    ("", 0.16, 8, GRAY, "normal"),
    ("⚠ DISCLAIMER: Statistical analysis only.", 0.10, 9, GRAY, "normal"),
    ("  Not financial advice. Use stop-losses.", 0.05, 9, GRAY, "normal"),
]
for txt, y, fs, clr, wt in notes:
    ax_notes.text(0.05, y, txt, fontsize=fs, fontweight=wt, color=clr,
                  transform=ax_notes.transAxes, va="top")

# ── Save ─────────────────────────────────────────────────────────────────
plt.savefig(OUT_IMAGE, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=150)
plt.close(fig)
print(f"\n✅ Dashboard saved: {OUT_IMAGE}")
print(f"   Resolution: 26×34 inches @ 150 DPI = ~3900×5100 px")
