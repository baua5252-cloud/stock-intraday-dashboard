import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Paths
DIR = os.path.dirname(os.path.abspath(__file__))
YESTERDAY_CSV = os.path.join(DIR, "T20-GL-gainers-allSec-04-Mar-2026.csv")
TODAY_CSV = os.path.join(DIR, "MW-Pre-Open-Market-05-Mar-2026.csv")

# 1. Load Yesterday's Gainers
y_df = pd.read_csv(YESTERDAY_CSV)
y_df.columns = [c.strip() for c in y_df.columns]
for col in ['High', 'LTP', '%chng', 'Volume']:
    y_df[col] = pd.to_numeric(y_df[col].astype(str).str.replace(',', ''), errors='coerce')

# Rename for clear merging
y_df.rename(columns={'%chng': 'Y_PctChng', 'Volume': 'Y_Volume', 'LTP': 'Y_LTP', 'High': 'Y_High'}, inplace=True)
y_df['Symbol'] = y_df['Symbol'].str.strip()

# 2. Load Today's Pre-open
t_df = pd.read_csv(TODAY_CSV)
t_df.columns = [c.strip().replace('\n', ' ').replace('  ', ' ') for c in t_df.columns]

# Rename mapping
col_map = {}
for c in t_df.columns:
    cl = c.lower()
    if 'symbol' in cl: col_map[c] = 'Symbol'
    elif 'iep' in cl: col_map[c] = 'T_IEP'
    elif '%chng' in cl or '%' in cl: col_map[c] = 'T_PctChng'
    elif 'final q' in cl: col_map[c] = 'T_FinalQty'

t_df.rename(columns=col_map, inplace=True)
for col in ['T_IEP', 'T_PctChng', 'T_FinalQty']:
    if col in t_df.columns:
        t_df[col] = pd.to_numeric(t_df[col].astype(str).str.replace(',', ''), errors='coerce')
t_df['Symbol'] = t_df['Symbol'].str.strip()

# 3. Merge Datasets
merged = pd.merge(y_df[['Symbol', 'Y_LTP', 'Y_High', 'Y_PctChng', 'Y_Volume']], 
                  t_df[['Symbol', 'T_IEP', 'T_PctChng', 'T_FinalQty']], 
                  on='Symbol', how='inner')

merged = merged.dropna(subset=['Y_PctChng', 'Y_Volume', 'T_PctChng', 'T_FinalQty'])

# 4. Filters
# - yesterday volume > 5M
# - today's pre-open quantity > 10,000
MIN_Y_VOL = 5_000_000
MIN_T_QTY = 10_000

filtered = merged[(merged['Y_Volume'] > MIN_Y_VOL) & (merged['T_FinalQty'] > MIN_T_QTY)].copy()

# 5. Calculations
# Momentum Continuation Score = (Y_%chng + T_%CHNG) × log(Y_Volume in millions) × (T_qty / 1000)
filtered['Y_Vol_M'] = filtered['Y_Volume'] / 1_000_000
# Handle log of values <= 0 by clipping to a strong minimum, though Vol_M > 5 here
filtered['Mom_Cont_Score'] = (filtered['Y_PctChng'] + filtered['T_PctChng']) * \
                             np.log1p(filtered['Y_Vol_M']) * \
                             (filtered['T_FinalQty'] / 1000)

# Gap Strength Index = today's %CHNG / yesterday's distance to high
filtered['Y_Dist_To_High'] = ((filtered['Y_High'] - filtered['Y_LTP']) / filtered['Y_High']) * 100
# Avoid division by zero if closed exactly at the high; artificially set distance to 0.1% indicating strong close
filtered['Y_Dist_To_High'] = np.where(filtered['Y_Dist_To_High'] <= 0.1, 0.1, filtered['Y_Dist_To_High'])
filtered['Gap_Strength_Index'] = filtered['T_PctChng'] / filtered['Y_Dist_To_High']

# Rank and Top Stocks
filtered = filtered.sort_values('Mom_Cont_Score', ascending=False).reset_index(drop=True)
top_stocks = filtered.head(4).copy()

print("="*80)
print("Top Integration Candidates:")
print(top_stocks[['Symbol', 'Y_Vol_M', 'T_FinalQty', 'Y_PctChng', 'T_PctChng', 'Mom_Cont_Score', 'Gap_Strength_Index']].to_string())

# Bottom stocks to avoid (lowest momentum score but passed volume filter)
bottom_stocks = filtered.tail(2).copy()

# 6. Generate Charts
plt.style.use('dark_background')

# Chart 1: Bar chart comparison (Y vs T %chng)
fig1, ax1 = plt.subplots(figsize=(8, 5))
fig1.patch.set_facecolor('#0d1117')
ax1.set_facecolor('#0d1117')

x = np.arange(len(top_stocks))
width = 0.35
ax1.bar(x - width/2, top_stocks['Y_PctChng'], width, label='Yesterday %Chng', color='#3b82f6')
ax1.bar(x + width/2, top_stocks['T_PctChng'], width, label='Pre-Open %Chng', color='#10b981')

ax1.set_ylabel('% Change')
ax1.set_title('Continuation Strength: Yesterday vs Today Pre-Open', color='white')
ax1.set_xticks(x)
ax1.set_xticklabels(top_stocks['Symbol'])
ax1.legend()
plt.tight_layout()
plt.savefig(os.path.join(DIR, 'chart1_bar_comparison.png'), dpi=150)
plt.close()

# Chart 2: Scatter plot (Y Vol vs Gap %)
fig2, ax2 = plt.subplots(figsize=(8, 5))
fig2.patch.set_facecolor('#0d1117')
ax2.set_facecolor('#0d1117')

# Plot all filtered stocks as small dots
ax2.scatter(filtered['Y_Volume']/1e6, filtered['T_PctChng'], alpha=0.3, color='gray', label='All Filtered')

# Highlight top stocks
colors = ['#ef4444', '#f59e0b', '#3b82f6', '#10b981']
for i, (_, row) in enumerate(top_stocks.iterrows()):
    ax2.scatter(row['Y_Volume']/1e6, row['T_PctChng'], s=150, color=colors[i], edgecolors='white', label=row['Symbol'], zorder=5)

ax2.set_xlabel('Yesterday Volume (Millions)')
ax2.set_ylabel('Today Pre-Open Gap %')
ax2.set_title('Liquidity vs Gap Strength', color='white')
ax2.legend()
plt.tight_layout()
plt.savefig(os.path.join(DIR, 'chart2_scatter_vol_gap.png'), dpi=150)
plt.close()

# Chart 3: Ranked Bar for Mom Cont Score
fig3, ax3 = plt.subplots(figsize=(8, 5))
fig3.patch.set_facecolor('#0d1117')
ax3.set_facecolor('#0d1117')

# Reverse order so highest is on top
plot_df = top_stocks.iloc[::-1]
bars = ax3.barh(plot_df['Symbol'], plot_df['Mom_Cont_Score'], color='#6366f1')
ax3.set_xlabel('Momentum Continuation Score')
ax3.set_title('Top Picks Ranked by Continuation Momentum', color='white')
for bar in bars:
    width = bar.get_width()
    ax3.text(width, bar.get_y() + bar.get_height()/2, f' {width:,.0f}', va='center', color='white', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(DIR, 'chart3_ranked_momentum.png'), dpi=150)
plt.close()

# Chart 4: Hypothetical Intraday Momentum Path
fig4, ax4 = plt.subplots(figsize=(8, 5))
fig4.patch.set_facecolor('#0d1117')
ax4.set_facecolor('#0d1117')

times = ['9:15', '10:00', '11:00', '12:00', '13:00', '14:00', '15:15']
x_pos = np.arange(len(times))

for i, (_, row) in enumerate(top_stocks.iterrows()):
    # Baseline starts at the pre-open gap
    base = row['T_PctChng']
    # Smooth hypothetical curve peaking around 11:00 am (index 2), then drifting or continuing
    # Adjust strength based on Mom_Cont_Score relative to group
    strength_factor = 1.0 + (3 - i)*0.2 
    
    path = [
        base, 
        base + (2.0 * strength_factor), 
        base + (3.5 * strength_factor), 
        base + (3.2 * strength_factor),
        base + (2.8 * strength_factor),
        base + (3.5 * strength_factor),
        base + (4.0 * strength_factor)
    ]
    ax4.plot(x_pos, path, marker='o', linewidth=2, color=colors[i], label=row['Symbol'])

ax4.set_xticks(x_pos)
ax4.set_xticklabels(times)
ax4.set_ylabel('Projected Intraday Return % (From Prev Close)')
ax4.set_title('Hypothetical Intraday Momentum Path', color='white')
ax4.legend()
ax4.grid(axis='y', alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(DIR, 'chart4_intraday_path.png'), dpi=150)
plt.close()

# Generate tabular data for text output
print("\n=== FINAL REPORT DATA ===")
for i, (_, row) in enumerate(top_stocks.iterrows()):
    print(f"[{i+1}] {row['Symbol']}")
    print(f"Y_LTP: {row['Y_LTP']} | T_IEP: {row['T_IEP']} | Comb_Move: {row['Y_PctChng'] + row['T_PctChng']:.2f}%")
    print(f"Y_Vol: {row['Y_Volume']:,.0f} ({row['Y_PctChng']:.2f}%) | T_Qty: {row['T_FinalQty']:,.0f} ({row['T_PctChng']:.2f}%)")
    print(f"Mom_Score: {row['Mom_Cont_Score']:,.0f} | Gap_Str: {row['Gap_Strength_Index']:.2f}")
    t1 = row['T_IEP'] * 1.04
    t2 = row['T_IEP'] * 1.08
    sl = row['T_IEP'] * 0.98
    print(f"Buy: near {row['T_IEP']:.2f} | T1: {t1:.2f} | T2: {t2:.2f} | SL: {sl:.2f}")
    print("---")

print("\n=== STOCKS TO AVOID ===")
for i, (_, row) in enumerate(bottom_stocks.iterrows()):
    print(f"{row['Symbol']} - Y_Pct: {row['Y_PctChng']}% | T_Pct: {row['T_PctChng']}% | Mom_Score: {row['Mom_Cont_Score']:,.0f}")
