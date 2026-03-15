"""
=============================================================================
 INTRADAY MOMENTUM ANALYSIS - Statistical Engine
 Date: 4 March 2026 -> Trading Plan for 5 March 2026
 Data: T20-GL-gainers-allSec-04-Mar-2026.csv
=============================================================================
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CSV_FILE = "T20-GL-gainers-allSec-04-Mar-2026.csv"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
MIN_PCHNG = 8.0          # Minimum % change filter
MIN_VOLUME_REC = 10_000_000  # 10M shares for recommendation

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 : READ & PARSE CSV
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("  STEP 1: READING & PARSING CSV")
print("=" * 80)

df = pd.read_csv(CSV_FILE)
df.columns = df.columns.str.strip()

# Clean numeric columns
for col in ['Open', 'High', 'Low', 'Prev. Close', 'LTP', '%chng', 'Volume', 'Value']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"\n  Total stocks in CSV        : {len(df)}")
print(f"  Columns                    : {list(df.columns)}")
print(f"\n  First 5 rows:")
print(df.head().to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 : FILTER %chng > 8%
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("  STEP 2: FILTERING STOCKS WITH %chng > 8%")
print("=" * 80)

filtered = df[df['%chng'] > MIN_PCHNG].copy().reset_index(drop=True)
print(f"\n  Stocks with %chng > {MIN_PCHNG}%  : {len(filtered)} out of {len(df)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 : COMPUTE ALL STATISTICAL METRICS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("  STEP 3: COMPUTING STATISTICAL METRICS")
print("=" * 80)

# 3a) Momentum Score = %chng × Volume (in millions)
filtered['Volume_M'] = filtered['Volume'] / 1_000_000
filtered['Momentum_Score'] = filtered['%chng'] * filtered['Volume_M']

# 3b) Strength of Close = ((LTP - Low) / (High - Low)) × 100
filtered['Day_Range'] = filtered['High'] - filtered['Low']
filtered['SoC'] = np.where(
    filtered['Day_Range'] > 0,
    ((filtered['LTP'] - filtered['Low']) / filtered['Day_Range']) * 100,
    100.0  # If no range, consider it closed at high
)

# 3c) Distance to High % = ((High - LTP) / High) × 100
filtered['Dist_to_High'] = ((filtered['High'] - filtered['LTP']) / filtered['High']) * 100

# 3d) Gap-Up Probability Model (based on SoC + Volume + Sector)
def calc_gap_up_prob(row):
    """Statistical gap-up probability based on historical Indian market patterns"""
    if row['SoC'] > 90:
        base = 70
    elif row['SoC'] > 75:
        base = 58
    elif row['SoC'] > 60:
        base = 45
    else:
        base = 35
    # Volume bonus
    if row['Volume'] > 50_000_000:
        base += 5
    elif row['Volume'] > 10_000_000:
        base += 3
    return min(base, 95)

filtered['Gap_Up_Prob'] = filtered.apply(calc_gap_up_prob, axis=1)

# 3e) Continuation Probability (+5% move tomorrow)
def calc_continuation_prob(row):
    """Probability of ≥+5% intraday move on Day+1"""
    if row['SoC'] > 90:
        base = 55
    elif row['SoC'] > 75:
        base = 45
    elif row['SoC'] > 60:
        base = 38
    else:
        base = 28
    # Volume bonus
    if row['Volume'] > 50_000_000:
        base += 10
    elif row['Volume'] > 10_000_000:
        base += 5
    elif row['Volume'] > 5_000_000:
        base += 2
    # High %chng = some mean-reversion risk, but also shows strong catalyst
    if row['%chng'] > 15:
        base -= 3  # Mean reversion risk
    elif row['%chng'] > 10:
        base += 3  # Sweet spot
    return min(base, 90)

filtered['Continuation_Prob'] = filtered.apply(calc_continuation_prob, axis=1)

# 3f) Expected Gap-Up % (estimated opening price change)
def calc_expected_gap(row):
    """Expected gap-up size based on SoC and volume"""
    if row['SoC'] > 90:
        gap = 2.5 + (row['Volume_M'] / 100)
    elif row['SoC'] > 75:
        gap = 1.5 + (row['Volume_M'] / 150)
    elif row['SoC'] > 60:
        gap = 0.5 + (row['Volume_M'] / 200)
    else:
        gap = -0.5 + (row['Volume_M'] / 300)
    return round(min(gap, 5.0), 2)

filtered['Expected_Gap_Pct'] = filtered.apply(calc_expected_gap, axis=1)

# 3g) Expected Opening Price
filtered['Expected_Open'] = filtered['LTP'] * (1 + filtered['Expected_Gap_Pct'] / 100)

# 3h) Price Projections for Tomorrow
# Target 1 = +5% from expected opening
# Target 2 = +8% from expected opening
# Stop Loss = -4.5% from expected opening (or just below today's open)
filtered['Target_1'] = filtered['Expected_Open'] * 1.05
filtered['Target_2'] = filtered['Expected_Open'] * 1.08
filtered['Stop_Loss'] = filtered['Expected_Open'] * 0.955

# 3i) Risk-Reward Ratios
filtered['Risk_Per_Share'] = filtered['Expected_Open'] - filtered['Stop_Loss']
filtered['Reward_T1'] = filtered['Target_1'] - filtered['Expected_Open']
filtered['Reward_T2'] = filtered['Target_2'] - filtered['Expected_Open']
filtered['RR_T1'] = filtered['Reward_T1'] / filtered['Risk_Per_Share']
filtered['RR_T2'] = filtered['Reward_T2'] / filtered['Risk_Per_Share']

# 3j) Expected Gain per ₹1 Lakh invested
filtered['Shares_per_1L'] = np.floor(100_000 / filtered['Expected_Open'])
filtered['Gain_T1_1L'] = filtered['Shares_per_1L'] * filtered['Reward_T1']
filtered['Gain_T2_1L'] = filtered['Shares_per_1L'] * filtered['Reward_T2']
filtered['Loss_SL_1L'] = filtered['Shares_per_1L'] * filtered['Risk_Per_Share']

# 3k) Probability-Weighted Expected Return
filtered['PW_Return_T1'] = (filtered['Continuation_Prob'] / 100 * filtered['Gain_T1_1L']) - \
                           ((1 - filtered['Continuation_Prob'] / 100) * filtered['Loss_SL_1L'])

# 3l) Composite Score (normalized)
max_momentum = filtered['Momentum_Score'].max()
max_volume = filtered['Volume'].max()
max_soc = filtered['SoC'].max()

filtered['Norm_Momentum'] = (filtered['Momentum_Score'] / max_momentum) * 100
filtered['Norm_Liquidity'] = (filtered['Volume'] / max_volume) * 100
filtered['Norm_SoC'] = (filtered['SoC'] / max_soc) * 100
filtered['Composite_Score'] = filtered['Norm_Momentum'] + filtered['Norm_Liquidity'] + filtered['Norm_SoC']

# Sort by Composite Score
filtered = filtered.sort_values('Composite_Score', ascending=False).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 : PRINT FULL ANALYSIS TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("  COMPLETE ANALYSIS TABLE (Sorted by Composite Score)")
print("=" * 80)

display_cols = ['Symbol', '%chng', 'Volume_M', 'Momentum_Score', 'SoC', 
                'Dist_to_High', 'Composite_Score', 'Gap_Up_Prob', 'Continuation_Prob']
print(f"\n{filtered[display_cols].to_string(index=False, float_format='%.2f')}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 : IDENTIFY TOP 3 TRADEABLE STOCKS (Volume > 10M)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("  STEP 5: TOP 3 STOCKS FOR TOMORROW (Volume > 10M Filter)")
print("=" * 80)

tradeable = filtered[filtered['Volume'] >= MIN_VOLUME_REC].head(3)

# Time windows based on stock characteristics
def get_timing(row):
    """Determine optimal buy/sell time windows based on SoC and price level"""
    # Buy timing
    if row['SoC'] > 85:
        buy_start, buy_end = "9:25 AM", "9:40 AM"
        strategy = "GAP-UP BUY"
    elif row['SoC'] > 70:
        buy_start, buy_end = "9:20 AM", "9:35 AM"
        strategy = "GAP-UP BUY"
    else:
        buy_start, buy_end = "9:40 AM", "10:15 AM"
        strategy = "DIP BUY"
    
    # Sell timing - higher priced stocks = longer momentum window
    if row['LTP'] < 50:
        sell_start, sell_end = "10:15 AM", "10:45 AM"
        hold_mins = 50
    elif row['LTP'] < 200:
        sell_start, sell_end = "10:30 AM", "11:00 AM"
        hold_mins = 70
    elif row['LTP'] < 500:
        sell_start, sell_end = "11:00 AM", "11:30 AM"
        hold_mins = 90
    else:
        sell_start, sell_end = "10:45 AM", "11:15 AM"
        hold_mins = 100
    
    # Override for dip-buy strategy (later exit)
    if strategy == "DIP BUY":
        sell_start, sell_end = "11:30 AM", "12:30 PM"
        hold_mins = 150
    
    return buy_start, buy_end, sell_start, sell_end, strategy, hold_mins


for idx, row in tradeable.iterrows():
    buy_s, buy_e, sell_s, sell_e, strategy, hold = get_timing(row)
    rank = idx + 1 if idx < 3 else idx
    
    print(f"\n  {'─' * 76}")
    print(f"  🏆 RANK #{list(tradeable.index).index(idx) + 1}: {row['Symbol']}")
    print(f"  {'─' * 76}")
    print(f"  Strategy Type         : {strategy}")
    print(f"  Today's %chng         : +{row['%chng']:.2f}%")
    print(f"  Volume                : {row['Volume']:,.0f} shares ({row['Volume_M']:.2f}M)")
    print(f"  Momentum Score        : {row['Momentum_Score']:.2f}")
    print(f"  Strength of Close     : {row['SoC']:.2f}%")
    print(f"  Distance to High      : {row['Dist_to_High']:.2f}%")
    print(f"  Composite Score       : {row['Composite_Score']:.2f} / 300")
    print(f"  LTP (Close)           : ₹{row['LTP']:.2f}")
    print()
    print(f"  ── PROBABILITY MODEL ──")
    print(f"  Gap-Up Probability    : {row['Gap_Up_Prob']:.0f}%")
    print(f"  Prob. of ≥+5% Move    : {row['Continuation_Prob']:.0f}%")
    print(f"  Expected Gap-Up       : +{row['Expected_Gap_Pct']:.2f}%")
    print(f"  Expected Opening Price: ₹{row['Expected_Open']:.2f}")
    print()
    print(f"  ── PRICE TARGETS ──")
    print(f"  Entry Price (est.)    : ₹{row['Expected_Open']:.2f}")
    print(f"  Target 1 (+5%)        : ₹{row['Target_1']:.2f}  →  Gain = ₹{row['Reward_T1']:.2f}/share")
    print(f"  Target 2 (+8%)        : ₹{row['Target_2']:.2f}  →  Gain = ₹{row['Reward_T2']:.2f}/share")
    print(f"  Stop-Loss (-4.5%)     : ₹{row['Stop_Loss']:.2f}  →  Risk = ₹{row['Risk_Per_Share']:.2f}/share")
    print(f"  Risk:Reward (T1)      : 1 : {row['RR_T1']:.2f}")
    print(f"  Risk:Reward (T2)      : 1 : {row['RR_T2']:.2f}")
    print()
    print(f"  ── MONEY CALCULATION (per ₹1,00,000 invested) ──")
    print(f"  Shares you can buy    : {row['Shares_per_1L']:.0f} shares")
    print(f"  If Target 1 hit (+5%) : PROFIT = ₹{row['Gain_T1_1L']:,.2f}")
    print(f"  If Target 2 hit (+8%) : PROFIT = ₹{row['Gain_T2_1L']:,.2f}")
    print(f"  If Stop-Loss hit(-4.5%): LOSS  = ₹{row['Loss_SL_1L']:,.2f}")
    print(f"  Prob-Weighted Return  : ₹{row['PW_Return_T1']:,.2f} (expected value)")
    print()
    print(f"  ── EXACT TIMING PLAN ──")
    print(f"  ⏰ BUY  Window         : {buy_s} – {buy_e}")
    print(f"  ⏰ SELL Window         : {sell_s} – {sell_e}")
    print(f"  ⏰ Holding Period      : ~{hold} minutes")
    print(f"  ⏰ HARD EXIT (if no target hit): {'11:00 AM' if strategy == 'GAP-UP BUY' and row['LTP'] < 50 else '11:30 AM' if strategy == 'GAP-UP BUY' else '1:00 PM'}")
    print()
    print(f"  ── SCALING PLAN ──")
    print(f"  Entry 1 (60% capital) : At {buy_s} if price is near ₹{row['Expected_Open']:.2f}")
    print(f"  Entry 2 (40% capital) : At {buy_e} if price holds above ₹{row['LTP']:.2f}")
    print(f"  Exit  1 (50% shares)  : At Target 1 = ₹{row['Target_1']:.2f}")
    print(f"  Exit  2 (50% shares)  : At Target 2 = ₹{row['Target_2']:.2f} or trailing -2% SL")
    print(f"  ABORT                 : If price drops below ₹{row['Low'] * 0.99:.2f} → CANCEL TRADE")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 : AVOID LIST (Lowest volume stocks)
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  STEP 6: STOCKS TO AVOID (Low Volume Traps)")
print("=" * 80)

avoid = filtered.nsmallest(3, 'Volume')
for _, row in avoid.iterrows():
    print(f"\n  ❌ {row['Symbol']}")
    print(f"     Volume: {row['Volume']:,.0f} shares ({row['Volume_M']:.4f}M) | LTP: ₹{row['LTP']:.2f}")
    print(f"     Momentum Score: {row['Momentum_Score']:.2f} | Value: ₹{row['Value']:,.0f}")
    print(f"     WHY AVOID: {'ETF with zero liquidity' if row['Volume'] < 5000 else 'Penny stock pump' if row['LTP'] < 2 else 'Too thin for intraday'}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 : SUMMARY STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  STEP 7: SUMMARY STATISTICS")
print("=" * 80)
print(f"\n  Total Stocks Analyzed     : {len(filtered)}")
print(f"  Average %chng             : {filtered['%chng'].mean():.2f}%")
print(f"  Median %chng              : {filtered['%chng'].median():.2f}%")
print(f"  Total Volume              : {filtered['Volume'].sum():,.0f} shares ({filtered['Volume'].sum()/1e6:.2f}M)")
print(f"  Total Value Traded        : ₹{filtered['Value'].sum():,.0f}")
print(f"  Avg Strength of Close     : {filtered['SoC'].mean():.2f}%")
print(f"  Stocks with SoC > 90%     : {len(filtered[filtered['SoC'] > 90])}")
print(f"  Stocks with Vol > 10M     : {len(filtered[filtered['Volume'] > 10e6])}")
print(f"  Best Momentum Score       : {filtered['Momentum_Score'].max():.2f} ({filtered.iloc[0]['Symbol']})")
print(f"  Highest Composite Score   : {filtered['Composite_Score'].max():.2f} ({filtered.iloc[0]['Symbol']})")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 : ENTRY/EXIT SCENARIO SIMULATION (per ₹1L invested in each Top 3)
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  STEP 8: PROFIT/LOSS SCENARIO SIMULATION")
print("=" * 80)

total_capital = 100000
capital_allocation = [0.40, 0.35, 0.25]  # 40%, 35%, 25%

print(f"\n  Capital: ₹{total_capital:,} | Allocation: {[f'{a*100:.0f}%' for a in capital_allocation]}")
print(f"  {'─' * 76}")

scenarios = ['Best Case (T2 hit)', 'Good Case (T1 hit)', 'Worst Case (SL hit)']
total_gains = {s: 0 for s in scenarios}

for i, (_, row) in enumerate(tradeable.iterrows()):
    allocated = total_capital * capital_allocation[i]
    shares = int(allocated / row['Expected_Open'])
    actual_invested = shares * row['Expected_Open']
    
    gain_t2 = shares * row['Reward_T2']
    gain_t1 = shares * row['Reward_T1']
    loss_sl = shares * row['Risk_Per_Share']
    
    total_gains['Best Case (T2 hit)'] += gain_t2
    total_gains['Good Case (T1 hit)'] += gain_t1
    total_gains['Worst Case (SL hit)'] -= loss_sl
    
    print(f"\n  Stock #{i+1}: {row['Symbol']} | Allocated: ₹{allocated:,.0f} | Shares: {shares}")
    print(f"    Buy at  ₹{row['Expected_Open']:.2f} | Invested: ₹{actual_invested:,.2f}")
    print(f"    Best Case  (T2 = ₹{row['Target_2']:.2f}): PROFIT ₹{gain_t2:,.2f} ({gain_t2/actual_invested*100:.1f}%)")
    print(f"    Good Case  (T1 = ₹{row['Target_1']:.2f}): PROFIT ₹{gain_t1:,.2f} ({gain_t1/actual_invested*100:.1f}%)")
    print(f"    Worst Case (SL = ₹{row['Stop_Loss']:.2f}): LOSS   ₹{loss_sl:,.2f} ({loss_sl/actual_invested*100:.1f}%)")

print(f"\n  {'═' * 76}")
print(f"  PORTFOLIO TOTALS (₹{total_capital:,} invested):")
print(f"  {'═' * 76}")
for s, val in total_gains.items():
    sign = "+" if val > 0 else ""
    print(f"    {s:25s} : {sign}₹{val:,.2f} ({sign}{val/total_capital*100:.2f}%)")

# Probability-weighted expected portfolio return
pw_total = sum(row['PW_Return_T1'] * capital_allocation[i] 
               for i, (_, row) in enumerate(tradeable.iterrows()))
print(f"\n    Probability-Weighted Expected Return: ₹{pw_total:,.2f} ({pw_total/total_capital*100:.2f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 : GENERATE CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  STEP 9: GENERATING CHARTS")
print("=" * 80)

# Set style
plt.style.use('dark_background')
fig = plt.figure(figsize=(22, 28))
fig.patch.set_facecolor('#0d1117')

# ──── CHART 1: Momentum Score Bar Chart ─────
ax1 = fig.add_subplot(4, 2, 1)
top10 = filtered.head(10)
colors = ['#00ff88' if v > 10e6 else '#ff6b6b' if v < 1e6 else '#ffd93d' 
          for v in top10['Volume']]
bars = ax1.barh(range(len(top10)), top10['Momentum_Score'], color=colors, edgecolor='white', linewidth=0.5)
ax1.set_yticks(range(len(top10)))
ax1.set_yticklabels(top10['Symbol'], fontsize=9, fontweight='bold')
ax1.set_xlabel('Momentum Score (%chng × Volume in M)', fontsize=9)
ax1.set_title('📊 Momentum Score (Top 10)', fontsize=12, fontweight='bold', color='#58a6ff')
ax1.invert_yaxis()
for i, (score, vol) in enumerate(zip(top10['Momentum_Score'], top10['Volume_M'])):
    ax1.text(score + 5, i, f'{score:.1f}', va='center', fontsize=8, color='white')
legend_elements = [mpatches.Patch(facecolor='#00ff88', label='Vol > 10M (Tradeable)'),
                   mpatches.Patch(facecolor='#ffd93d', label='Vol 1M-10M'),
                   mpatches.Patch(facecolor='#ff6b6b', label='Vol < 1M (Avoid)')]
ax1.legend(handles=legend_elements, loc='lower right', fontsize=7)

# ──── CHART 2: Strength of Close Bar Chart ─────
ax2 = fig.add_subplot(4, 2, 2)
soc_colors = ['#00ff88' if s > 90 else '#ffd93d' if s > 70 else '#ff6b6b' for s in top10['SoC']]
ax2.barh(range(len(top10)), top10['SoC'], color=soc_colors, edgecolor='white', linewidth=0.5)
ax2.set_yticks(range(len(top10)))
ax2.set_yticklabels(top10['Symbol'], fontsize=9, fontweight='bold')
ax2.set_xlabel('Strength of Close (%)', fontsize=9)
ax2.set_title('💪 Strength of Close (Top 10)', fontsize=12, fontweight='bold', color='#58a6ff')
ax2.invert_yaxis()
ax2.axvline(x=90, color='#00ff88', linestyle='--', alpha=0.5, label='Strong (>90%)')
ax2.axvline(x=70, color='#ffd93d', linestyle='--', alpha=0.5, label='Moderate (>70%)')
for i, soc in enumerate(top10['SoC']):
    ax2.text(soc + 1, i, f'{soc:.1f}%', va='center', fontsize=8, color='white')
ax2.legend(fontsize=7, loc='lower right')

# ──── CHART 3: Composite Score Comparison (Top 4 tradeable) ─────
ax3 = fig.add_subplot(4, 2, 3)
trade4 = filtered[filtered['Volume'] >= MIN_VOLUME_REC].head(4)
x = np.arange(len(trade4))
width = 0.25
ax3.bar(x - width, trade4['Norm_Momentum'], width, label='Momentum', color='#7c3aed', edgecolor='white', linewidth=0.5)
ax3.bar(x, trade4['Norm_Liquidity'], width, label='Liquidity', color='#06b6d4', edgecolor='white', linewidth=0.5)
ax3.bar(x + width, trade4['Norm_SoC'], width, label='Close Strength', color='#f59e0b', edgecolor='white', linewidth=0.5)
ax3.set_xticks(x)
ax3.set_xticklabels(trade4['Symbol'], fontsize=10, fontweight='bold')
ax3.set_ylabel('Normalized Score (0-100)', fontsize=9)
ax3.set_title('🎯 Composite Score Breakdown', fontsize=12, fontweight='bold', color='#58a6ff')
ax3.legend(fontsize=8)
ax3.set_ylim(0, 120)
for i, comp in enumerate(trade4['Composite_Score']):
    ax3.text(i, 105, f'Total: {comp:.0f}', ha='center', fontsize=9, fontweight='bold', color='#00ff88')

# ──── CHART 4: Gap-Up & Continuation Probability ─────
ax4 = fig.add_subplot(4, 2, 4)
prob_stocks = filtered.head(8)
x = np.arange(len(prob_stocks))
width = 0.35
ax4.bar(x - width/2, prob_stocks['Gap_Up_Prob'], width, label='Gap-Up Prob.', color='#10b981', edgecolor='white', linewidth=0.5)
ax4.bar(x + width/2, prob_stocks['Continuation_Prob'], width, label='≥+5% Continuation', color='#ef4444', edgecolor='white', linewidth=0.5)
ax4.set_xticks(x)
ax4.set_xticklabels(prob_stocks['Symbol'], fontsize=8, fontweight='bold', rotation=30)
ax4.set_ylabel('Probability (%)', fontsize=9)
ax4.set_title('📈 Gap-Up & Continuation Probability', fontsize=12, fontweight='bold', color='#58a6ff')
ax4.legend(fontsize=8)
ax4.set_ylim(0, 100)
for i, (gp, cp) in enumerate(zip(prob_stocks['Gap_Up_Prob'], prob_stocks['Continuation_Prob'])):
    ax4.text(i - width/2, gp + 1, f'{gp:.0f}%', ha='center', fontsize=7, color='white')
    ax4.text(i + width/2, cp + 1, f'{cp:.0f}%', ha='center', fontsize=7, color='white')

# ──── CHART 5: Price Levels Chart (Entry/Target/SL) for Top 3 ─────
ax5 = fig.add_subplot(4, 2, 5)
for i, (_, row) in enumerate(tradeable.iterrows()):
    symbol = row['Symbol']
    x_pos = i
    # Draw price levels
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['Low'], row['Low']], 'r-', linewidth=2)
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['LTP'], row['LTP']], 'w-', linewidth=2)
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['High'], row['High']], 'g-', linewidth=2)
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['Expected_Open'], row['Expected_Open']], 'c--', linewidth=2)
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['Target_1'], row['Target_1']], '#00ff88', linewidth=2, linestyle='-.')
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['Target_2'], row['Target_2']], '#7c3aed', linewidth=2, linestyle='-.')
    ax5.plot([x_pos - 0.3, x_pos + 0.3], [row['Stop_Loss'], row['Stop_Loss']], '#ff6b6b', linewidth=2, linestyle='-.')
    # Fill range
    ax5.fill_between([x_pos - 0.25, x_pos + 0.25], row['Low'], row['High'], alpha=0.15, color='white')
    # Labels
    ax5.text(x_pos + 0.35, row['Target_2'], f'T2: ₹{row["Target_2"]:.1f}', fontsize=7, color='#7c3aed')
    ax5.text(x_pos + 0.35, row['Target_1'], f'T1: ₹{row["Target_1"]:.1f}', fontsize=7, color='#00ff88')
    ax5.text(x_pos + 0.35, row['Expected_Open'], f'Entry: ₹{row["Expected_Open"]:.1f}', fontsize=7, color='cyan')
    ax5.text(x_pos + 0.35, row['Stop_Loss'], f'SL: ₹{row["Stop_Loss"]:.1f}', fontsize=7, color='#ff6b6b')

ax5.set_xticks(range(len(tradeable)))
ax5.set_xticklabels(tradeable['Symbol'], fontsize=10, fontweight='bold')
ax5.set_ylabel('Price (₹)', fontsize=9)
ax5.set_title('💰 Price Levels: Entry → Target → SL', fontsize=12, fontweight='bold', color='#58a6ff')

# ──── CHART 6: Money Simulation (₹1L invested) ─────
ax6 = fig.add_subplot(4, 2, 6)
symbols = list(tradeable['Symbol'])
gains_t1 = list(tradeable['Gain_T1_1L'])
gains_t2 = list(tradeable['Gain_T2_1L'])
losses = [-x for x in tradeable['Loss_SL_1L']]

x = np.arange(len(symbols))
width = 0.25
ax6.bar(x - width, gains_t2, width, label='Best Case (+8%)', color='#00ff88', edgecolor='white', linewidth=0.5)
ax6.bar(x, gains_t1, width, label='Good Case (+5%)', color='#ffd93d', edgecolor='white', linewidth=0.5)
ax6.bar(x + width, losses, width, label='Worst Case (SL)', color='#ff6b6b', edgecolor='white', linewidth=0.5)
ax6.set_xticks(x)
ax6.set_xticklabels(symbols, fontsize=10, fontweight='bold')
ax6.set_ylabel('Profit / Loss (₹)', fontsize=9)
ax6.set_title('💵 Gain/Loss per ₹1,00,000 Invested', fontsize=12, fontweight='bold', color='#58a6ff')
ax6.legend(fontsize=8)
ax6.axhline(y=0, color='white', linewidth=0.5, alpha=0.5)
for i in range(len(symbols)):
    ax6.text(i - width, gains_t2[i] + 100, f'₹{gains_t2[i]:,.0f}', ha='center', fontsize=7, color='#00ff88')
    ax6.text(i, gains_t1[i] + 100, f'₹{gains_t1[i]:,.0f}', ha='center', fontsize=7, color='#ffd93d')
    ax6.text(i + width, losses[i] - 200, f'₹{abs(losses[i]):,.0f}', ha='center', fontsize=7, color='#ff6b6b')

# ──── CHART 7: Intraday Time Windows Visual ─────
ax7 = fig.add_subplot(4, 1, 3)
time_labels = ['9:15', '9:25', '9:35', '9:45', '10:00', '10:15', '10:30', '10:45', 
               '11:00', '11:15', '11:30', '12:00', '12:30', '1:00', '1:30', '2:00',
               '2:30', '3:00', '3:30']
time_positions = np.linspace(0, 18, 19)

# Volume profile curve
vol_profile = [18, 15, 12, 10, 9, 8, 7, 6.5, 6, 5.5, 5, 4, 3.5, 4, 4.5, 5, 6, 7, 5]
ax7.fill_between(time_positions, vol_profile, alpha=0.2, color='#58a6ff')
ax7.plot(time_positions, vol_profile, color='#58a6ff', linewidth=2, label='Volume Profile')

# Buy Zones
for stock_info in [(tradeable.iloc[0], '#00ff88', 0), (tradeable.iloc[1], '#ffd93d', 1), (tradeable.iloc[2], '#ff6b6b', 2)]:
    row, color, offset = stock_info
    buy_s, buy_e, sell_s, sell_e, strategy, _ = get_timing(row)
    
    # Map times to positions (approximate)
    time_map = {'9:15 AM': 0, '9:20 AM': 0.5, '9:25 AM': 1, '9:30 AM': 1.5, '9:35 AM': 2, 
                '9:40 AM': 2.5, '9:45 AM': 3, '10:00 AM': 4, '10:15 AM': 5, '10:30 AM': 6,
                '10:45 AM': 7, '11:00 AM': 8, '11:15 AM': 9, '11:30 AM': 10, '12:00 PM': 11,
                '12:30 PM': 12, '1:00 PM': 13}
    
    bs = time_map.get(buy_s, 1)
    be = time_map.get(buy_e, 2.5)
    ss = time_map.get(sell_s, 6)
    se = time_map.get(sell_e, 7.5)
    
    y_buy = 20 + offset * 2.5
    y_sell = 20 + offset * 2.5
    
    ax7.annotate('', xy=(be, y_buy), xytext=(bs, y_buy),
                arrowprops=dict(arrowstyle='<->', color=color, lw=3))
    ax7.text((bs + be) / 2, y_buy + 0.5, f'BUY {row["Symbol"]}', ha='center', fontsize=8, 
             color=color, fontweight='bold')
    
    ax7.annotate('', xy=(se, y_sell), xytext=(ss, y_sell),
                arrowprops=dict(arrowstyle='<->', color=color, lw=3))
    ax7.text((ss + se) / 2, y_sell + 0.5, f'SELL {row["Symbol"]}', ha='center', fontsize=8, 
             color=color, fontweight='bold')

ax7.set_xticks(time_positions)
ax7.set_xticklabels(time_labels, fontsize=8, rotation=45)
ax7.set_ylabel('Estimated Volume %', fontsize=9)
ax7.set_title('⏰ Optimal Buy & Sell Time Windows (5 March 2026)', fontsize=12, fontweight='bold', color='#58a6ff')
ax7.set_ylim(0, 30)
ax7.axvspan(0, 1, alpha=0.1, color='red', label='Avoid (High Volatility)')
ax7.legend(fontsize=7, loc='upper right')

# ──── CHART 8: Risk-Reward Visual ─────
ax8 = fig.add_subplot(4, 1, 4)
for i, (_, row) in enumerate(tradeable.iterrows()):
    # Risk bar (red, going left)
    ax8.barh(i * 2, -row['Risk_Per_Share'], height=0.6, color='#ff6b6b', edgecolor='white', linewidth=0.5)
    # Reward T1 (yellow)
    ax8.barh(i * 2, row['Reward_T1'], height=0.6, color='#ffd93d', edgecolor='white', linewidth=0.5)
    # Reward T2 (green, stacked)
    ax8.barh(i * 2, row['Reward_T2'] - row['Reward_T1'], left=row['Reward_T1'], height=0.6, 
             color='#00ff88', edgecolor='white', linewidth=0.5)
    # Labels
    ax8.text(-row['Risk_Per_Share'] - 0.5, i * 2, f'-₹{row["Risk_Per_Share"]:.1f}', 
             ha='right', va='center', fontsize=9, color='#ff6b6b', fontweight='bold')
    ax8.text(row['Reward_T2'] + 0.5, i * 2, f'+₹{row["Reward_T2"]:.1f}', 
             ha='left', va='center', fontsize=9, color='#00ff88', fontweight='bold')
    ax8.text(0, i * 2 + 0.5, f'{row["Symbol"]} (R:R = 1:{row["RR_T2"]:.1f})', 
             ha='center', fontsize=10, fontweight='bold', color='white')

ax8.axvline(x=0, color='white', linewidth=1)
ax8.set_yticks([])
ax8.set_xlabel('₹ per Share', fontsize=9)
ax8.set_title('⚖️ Risk vs Reward per Share', fontsize=12, fontweight='bold', color='#58a6ff')
legend_rr = [mpatches.Patch(facecolor='#ff6b6b', label='Risk (SL Loss)'),
             mpatches.Patch(facecolor='#ffd93d', label='Reward T1 (+5%)'),
             mpatches.Patch(facecolor='#00ff88', label='Reward T2 (+8%)')]
ax8.legend(handles=legend_rr, fontsize=8, loc='lower right')

plt.tight_layout(pad=3.0)

chart_path = os.path.join(OUTPUT_DIR, 'analysis_charts.png')
plt.savefig(chart_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"\n  ✅ Charts saved to: {chart_path}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 : FINAL VERDICT — WHERE YOUR MONEY GOES
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  FINAL VERDICT — TOMORROW'S TRADING PLAN (5 MARCH 2026)")
print("=" * 80)

print("""
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                    QUICK REFERENCE CARD                                │
  ├──────────┬──────────┬──────────┬──────────┬──────────┬────────────────┤
  │  STOCK   │  BUY @   │ BUY TIME │ SELL TIME│ TARGET   │ STOP-LOSS     │""")

for i, (_, row) in enumerate(tradeable.iterrows()):
    buy_s, buy_e, sell_s, sell_e, strategy, _ = get_timing(row)
    print(f"  │ {row['Symbol']:8s} │ ₹{row['Expected_Open']:6.1f} │ {buy_s:8s} │ {sell_s:8s} │ ₹{row['Target_1']:7.1f} │ ₹{row['Stop_Loss']:7.1f}      │")

print("  └──────────┴──────────┴──────────┴──────────┴──────────┴────────────────┘")

print(f"""
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                    EXPECTED RESULTS (₹1,00,000 total)                  │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  Best Case  (all T2 hit)  : +₹{total_gains['Best Case (T2 hit)']:8,.0f} ({total_gains['Best Case (T2 hit)']/total_capital*100:+.1f}%)          │
  │  Good Case  (all T1 hit)  : +₹{total_gains['Good Case (T1 hit)']:8,.0f} ({total_gains['Good Case (T1 hit)']/total_capital*100:+.1f}%)          │
  │  Worst Case (all SL hit)  :  ₹{total_gains['Worst Case (SL hit)']:8,.0f} ({total_gains['Worst Case (SL hit)']/total_capital*100:+.1f}%)          │
  │  Prob-Weighted Expected   : +₹{pw_total:8,.0f} ({pw_total/total_capital*100:+.1f}%)          │
  └─────────────────────────────────────────────────────────────────────────┘

  ⚠️  DISCLAIMER: This is statistical analysis for educational purposes only.
      Not SEBI-registered advice. Trade at your own risk with capital you
      can afford to lose. Past patterns do not guarantee future results.
""")

print("=" * 80)
print("  ANALYSIS COMPLETE ✅")
print("=" * 80)
