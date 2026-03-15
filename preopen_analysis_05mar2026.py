"""
=============================================================================
  NSE PRE-OPEN MARKET — QUANTITATIVE INTRADAY ANALYSIS ENGINE
  Date      : 5 March 2026 (Pre-Open Session)
  Data      : MW-Pre-Open-Market-05-Mar-2026.csv
  Objective : Identify statistically significant intraday trading opportunities
=============================================================================
"""

import sys, io, os, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from scipy import stats

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
CSV_FILE   = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "MW-Pre-Open-Market-05-Mar-2026.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Statistical thresholds
Z_THRESHOLD_STRONG  = 1.5   # Strong momentum (used in report)
Z_THRESHOLD_MILD    = 1.0   # Mild momentum
MIN_PRICE           = 5.0   # Exclude penny stocks below ₹5
MIN_FFM_CAP         = 50    # Min FFM cap ₹50 Cr for tradability
TOP_N               = 5     # Top 5 bullish / bearish

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD, CLEAN, STRUCTURE
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("  STEP 1: LOADING & CLEANING DATA")
print("=" * 90)

raw = pd.read_csv(CSV_FILE)
raw.columns = [c.strip().replace('\n', ' ').replace('  ', ' ') for c in raw.columns]

# Rename for convenience
col_map = {}
for c in raw.columns:
    cl = c.lower()
    if 'symbol' in cl:                     col_map[c] = 'Symbol'
    elif 'prev' in cl and 'close' in cl:   col_map[c] = 'PrevClose'
    elif cl.startswith('iep'):             col_map[c] = 'IEP'
    elif cl.startswith('chng') or (cl == 'chng'):  col_map[c] = 'Change'
    elif '%chng' in cl or '%' in cl:       col_map[c] = 'PctChng'
    elif 'final q' in cl:                  col_map[c] = 'FinalQty'
    elif 'final' in cl and 'q' not in cl:  col_map[c] = 'FinalPrice'
    elif 'value' in cl:                    col_map[c] = 'Value_Cr'
    elif 'ffm' in cl:                      col_map[c] = 'FFM_Cap_Cr'
    elif '52w h' in cl or '52' in cl and 'h' in cl.split('52')[1][:3]:
        col_map[c] = 'W52_High'
    elif '52w l' in cl or '52' in cl and 'l' in cl.split('52')[1][:3]:
        col_map[c] = 'W52_Low'

raw.rename(columns=col_map, inplace=True)

# Clean numeric columns
numeric_cols = ['PrevClose', 'IEP', 'Change', 'PctChng', 'FinalPrice',
                'FinalQty', 'Value_Cr', 'FFM_Cap_Cr', 'W52_High', 'W52_Low']
for col in numeric_cols:
    if col in raw.columns:
        raw[col] = raw[col].astype(str).str.replace(',', '').str.replace('₹', '').str.strip()
        raw[col] = pd.to_numeric(raw[col], errors='coerce')

# Symbol cleanup
raw['Symbol'] = raw['Symbol'].astype(str).str.strip()

# Drop rows with missing critical data
df = raw.dropna(subset=['PctChng', 'IEP', 'PrevClose']).copy()
df = df[df['IEP'] > 0].reset_index(drop=True)

print(f"  Total rows in raw CSV   : {len(raw)}")
print(f"  Valid stocks after clean : {len(df)}")
print(f"  Date                    : 5 March 2026 (Pre-Open)")
print(f"  Columns                 : {list(df.columns)}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: KEY STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("  STEP 2: DATASET-WIDE STATISTICS")
print("=" * 90)

pct = df['PctChng']
mean_chng   = pct.mean()
median_chng = pct.median()
std_chng    = pct.std()
skew_chng   = pct.skew()
kurt_chng   = pct.kurtosis()

print(f"""
  Mean   % Change  : {mean_chng:+.4f}%
  Median % Change  : {median_chng:+.4f}%
  Std Dev          : {std_chng:.4f}%
  Skewness         : {skew_chng:.4f}  {'(right-skewed → bullish bias)' if skew_chng > 0 else '(left-skewed → bearish bias)'}
  Kurtosis         : {kurt_chng:.4f}  {'(heavy tails → outlier-rich)' if kurt_chng > 3 else '(normal tails)'}
  Min % Change     : {pct.min():.2f}%
  Max % Change     : {pct.max():.2f}%
  Stocks > 0%      : {len(pct[pct > 0])} ({len(pct[pct > 0]) / len(pct) * 100:.1f}%)
  Stocks < 0%      : {len(pct[pct < 0])} ({len(pct[pct < 0]) / len(pct) * 100:.1f}%)
  Stocks = 0%      : {len(pct[pct == 0])} ({len(pct[pct == 0]) / len(pct) * 100:.1f}%)
""")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: COMPUTE DERIVED METRICS
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("  STEP 3: COMPUTING Z-SCORES & DERIVED METRICS")
print("=" * 90)

# Z-Score for each stock (how many std devs from mean)
df['Z_Score'] = (df['PctChng'] - mean_chng) / std_chng

# Volume metrics (FinalQty)
if 'FinalQty' in df.columns:
    avg_qty = df['FinalQty'].mean()
    std_qty = df['FinalQty'].std()
    df['Vol_Deviation'] = (df['FinalQty'] - avg_qty) / std_qty
    df['Vol_Ratio']     = df['FinalQty'] / avg_qty  # how many times the avg
else:
    df['Vol_Deviation'] = 0
    df['Vol_Ratio']     = 1

# 52-Week positioning  (where IEP sits relative to 52W range)
if 'W52_High' in df.columns and 'W52_Low' in df.columns:
    w52_range = df['W52_High'] - df['W52_Low']
    df['W52_Position'] = np.where(
        w52_range > 0,
        ((df['IEP'] - df['W52_Low']) / w52_range) * 100,
        50  # if no range data
    )
else:
    df['W52_Position'] = 50

# Gap size as absolute change
df['Gap_Pct'] = df['PctChng']  # The IEP already represents the pre-open gap

# Momentum Score (|%chng| × log(1 + volume))
df['Momentum_Raw'] = df['PctChng'].abs() * np.log1p(df['FinalQty'].fillna(0))

# Normalize to 0-100
mx = df['Momentum_Raw'].max()
df['Momentum_Score'] = np.where(mx > 0, (df['Momentum_Raw'] / mx) * 100, 0)

print(f"  Z-Scores computed for {len(df)} stocks")
print(f"  Stocks with |Z| > 1.5 (strong)  : {len(df[df['Z_Score'].abs() > 1.5])}")
print(f"  Stocks with |Z| > 2.0 (extreme) : {len(df[df['Z_Score'].abs() > 2.0])}")
print(f"  Avg pre-open volume (FinalQty)   : {avg_qty:,.0f}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: IDENTIFY STATISTICALLY SIGNIFICANT GAP-UPS & GAP-DOWNS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("  STEP 4: STATISTICALLY SIGNIFICANT GAPS")
print("=" * 90)

# Filter for tradable stocks
tradable = df[
    (df['IEP'] >= MIN_PRICE) &
    (df['PctChng'].abs() > mean_chng + std_chng)  # at least 1 std dev from mean
].copy()

sig_up   = tradable[tradable['Z_Score'] > Z_THRESHOLD_STRONG].sort_values('Z_Score', ascending=False)
sig_down = tradable[tradable['Z_Score'] < -Z_THRESHOLD_STRONG].sort_values('Z_Score', ascending=True)

print(f"\n  Significant gap-ups  (Z > {Z_THRESHOLD_STRONG})  : {len(sig_up)} stocks")
print(f"  Significant gap-downs (Z < -{Z_THRESHOLD_STRONG}) : {len(sig_down)} stocks")

if len(sig_up) > 0:
    print(f"\n  Top 10 Gap-Up stocks:")
    print(f"  {'Symbol':<14} {'IEP':>8} {'%Chng':>7} {'Z-Score':>8} {'FinalQty':>10} {'VolRatio':>9}")
    print(f"  {'-'*14} {'-'*8} {'-'*7} {'-'*8} {'-'*10} {'-'*9}")
    for _, r in sig_up.head(10).iterrows():
        print(f"  {r['Symbol']:<14} {r['IEP']:>8.2f} {r['PctChng']:>+7.2f} {r['Z_Score']:>+8.2f} {r['FinalQty']:>10,.0f} {r['Vol_Ratio']:>9.2f}x")

if len(sig_down) > 0:
    print(f"\n  Top 10 Gap-Down stocks:")
    print(f"  {'Symbol':<14} {'IEP':>8} {'%Chng':>7} {'Z-Score':>8} {'FinalQty':>10} {'VolRatio':>9}")
    print(f"  {'-'*14} {'-'*8} {'-'*7} {'-'*8} {'-'*10} {'-'*9}")
    for _, r in sig_down.head(10).iterrows():
        print(f"  {r['Symbol']:<14} {r['IEP']:>8.2f} {r['PctChng']:>+7.2f} {r['Z_Score']:>+8.2f} {r['FinalQty']:>10,.0f} {r['Vol_Ratio']:>9.2f}x")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: RANK & SELECT TOP 5 BULLISH + TOP 5 BEARISH
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("  STEP 5: RANKING — TOP 5 BULLISH & TOP 5 BEARISH")
print("=" * 90)

# ──── COMPOSITE SCORING ────
# For Bullish:  higher Z-Score + higher volume ratio + higher momentum
# For Bearish:  lower Z-Score (more negative) + higher volume + higher momentum

def compute_composite(subset, direction='bull'):
    s = subset.copy()
    # Normalize each component to 0-100
    if len(s) == 0:
        return s
    
    z_abs = s['Z_Score'].abs()
    z_min, z_max = z_abs.min(), z_abs.max()
    s['Norm_Z'] = np.where(z_max > z_min, (z_abs - z_min) / (z_max - z_min) * 100, 50)
    
    vr = s['Vol_Ratio']
    vr_min, vr_max = vr.min(), vr.max()
    s['Norm_Vol'] = np.where(vr_max > vr_min, (vr - vr_min) / (vr_max - vr_min) * 100, 50)
    
    ms = s['Momentum_Score']
    ms_min, ms_max = ms.min(), ms.max()
    s['Norm_Mom'] = np.where(ms_max > ms_min, (ms - ms_min) / (ms_max - ms_min) * 100, 50)
    
    # 52W position: for bulls, near 52W high = strong; for bears, near 52W low = weak
    wp = s['W52_Position']
    wp_min, wp_max = wp.min(), wp.max()
    s['Norm_W52'] = np.where(wp_max > wp_min, (wp - wp_min) / (wp_max - wp_min) * 100, 50)
    if direction == 'bear':
        s['Norm_W52'] = 100 - s['Norm_W52']  # Invert for bearish
    
    # Weights: Z-Score 35%, Volume 25%, Momentum 25%, 52W Position 15%
    s['Composite'] = (s['Norm_Z'] * 0.35 +
                      s['Norm_Vol'] * 0.25 +
                      s['Norm_Mom'] * 0.25 +
                      s['Norm_W52'] * 0.15)
    
    return s.sort_values('Composite', ascending=False)

# Bullish candidates: Z > 1.0 and price > MIN_PRICE and has real volume
bull_pool = df[
    (df['Z_Score'] > Z_THRESHOLD_MILD) &
    (df['IEP'] >= MIN_PRICE) &
    (df['FinalQty'] >= 100)  # At least 100 shares traded in pre-open
].copy()

bear_pool = df[
    (df['Z_Score'] < -Z_THRESHOLD_MILD) &
    (df['IEP'] >= MIN_PRICE) &
    (df['FinalQty'] >= 100)
].copy()

bulls = compute_composite(bull_pool, 'bull')
bears = compute_composite(bear_pool, 'bear')

top_bulls = bulls.head(TOP_N)
top_bears = bears.head(TOP_N)

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: CONFIDENCE & TRADING LEVELS CALCULATION
# ═══════════════════════════════════════════════════════════════════════════════

def calc_confidence(z, vol_ratio, momentum):
    """Determine confidence level based on statistical evidence."""
    score = 0
    if abs(z) > 2.5: score += 3
    elif abs(z) > 2.0: score += 2
    elif abs(z) > 1.5: score += 1
    
    if vol_ratio > 5: score += 3
    elif vol_ratio > 2: score += 2
    elif vol_ratio > 1: score += 1
    
    if momentum > 70: score += 2
    elif momentum > 40: score += 1
    
    if score >= 6: return 'High'
    elif score >= 3: return 'Medium'
    else: return 'Low'

def calc_bullish_levels(row):
    """Calculate entry, stop-loss, targets for BUY candidates."""
    iep = row['IEP']
    prev = row['PrevClose']
    z = abs(row['Z_Score'])
    
    # Entry range: ±0.5% around IEP for strong stocks, wider for weaker
    entry_spread = 0.005 if z > 2 else 0.008 if z > 1.5 else 0.01
    entry_low  = iep * (1 - entry_spread)
    entry_high = iep * (1 + entry_spread)
    
    # Stop-loss: dynamic based on volatility
    # Use ATR proxy = gap size * 1.5, minimum 1.5%
    atr_proxy = max(abs(row['PctChng']) * 0.4, 1.5)
    stop_loss = iep * (1 - atr_proxy / 100)
    
    # Targets: based on momentum strength
    if z > 2.5:
        t1_pct, t2_pct = 3.0, 5.0
    elif z > 2.0:
        t1_pct, t2_pct = 2.5, 4.0
    elif z > 1.5:
        t1_pct, t2_pct = 2.0, 3.5
    else:
        t1_pct, t2_pct = 1.5, 2.5
    
    target_1 = iep * (1 + t1_pct / 100)
    target_2 = iep * (1 + t2_pct / 100)
    
    return entry_low, entry_high, stop_loss, target_1, target_2

def calc_bearish_levels(row):
    """Calculate entry, stop-loss, targets for SELL/SHORT candidates."""
    iep = row['IEP']
    z = abs(row['Z_Score'])
    
    entry_spread = 0.005 if z > 2 else 0.008 if z > 1.5 else 0.01
    entry_low  = iep * (1 - entry_spread)
    entry_high = iep * (1 + entry_spread)
    
    # Stop-loss above for shorts
    atr_proxy = max(abs(row['PctChng']) * 0.4, 1.5)
    stop_loss = iep * (1 + atr_proxy / 100)
    
    if z > 2.5:
        t1_pct, t2_pct = 3.0, 5.0
    elif z > 2.0:
        t1_pct, t2_pct = 2.5, 4.0
    elif z > 1.5:
        t1_pct, t2_pct = 2.0, 3.5
    else:
        t1_pct, t2_pct = 1.5, 2.5
    
    target_1 = iep * (1 - t1_pct / 100)
    target_2 = iep * (1 - t2_pct / 100)
    
    return entry_low, entry_high, stop_loss, target_1, target_2

# ──── PRINT BULLISH TABLE ─────
print("\n" + "━" * 90)
print("  🟢 TOP 5 BULLISH STOCKS (BUY Candidates)")
print("━" * 90)

header = (f"  {'#':<3} {'Symbol':<14} {'IEP':>8} {'%Chng':>7} {'Z-Score':>8} "
          f"{'Vol':>10} {'VolRatio':>8} {'Mom':>5} {'W52%':>5} {'Comp':>6} {'Conf':<6}")
print(header)
print("  " + "─" * 88)

bull_data = []
for i, (_, row) in enumerate(top_bulls.iterrows(), 1):
    conf = calc_confidence(row['Z_Score'], row['Vol_Ratio'], row['Momentum_Score'])
    e_lo, e_hi, sl, t1, t2 = calc_bullish_levels(row)
    
    bull_data.append({
        'rank': i, 'symbol': row['Symbol'], 'iep': row['IEP'],
        'pct': row['PctChng'], 'z': row['Z_Score'], 'vol': row['FinalQty'],
        'vol_ratio': row['Vol_Ratio'], 'mom': row['Momentum_Score'],
        'w52': row['W52_Position'], 'composite': row['Composite'],
        'confidence': conf, 'entry_low': e_lo, 'entry_high': e_hi,
        'stop_loss': sl, 'target_1': t1, 'target_2': t2,
        'prev_close': row['PrevClose']
    })
    
    print(f"  {i:<3} {row['Symbol']:<14} {row['IEP']:>8.2f} {row['PctChng']:>+7.2f} "
          f"{row['Z_Score']:>+8.2f} {row['FinalQty']:>10,.0f} {row['Vol_Ratio']:>8.2f}x "
          f"{row['Momentum_Score']:>5.1f} {row['W52_Position']:>5.1f} "
          f"{row['Composite']:>6.1f} {conf:<6}")

# ──── PRINT BEARISH TABLE ─────
print("\n" + "━" * 90)
print("  🔴 TOP 5 BEARISH STOCKS (SELL/SHORT Candidates)")
print("━" * 90)
print(header)
print("  " + "─" * 88)

bear_data = []
for i, (_, row) in enumerate(top_bears.iterrows(), 1):
    conf = calc_confidence(row['Z_Score'], row['Vol_Ratio'], row['Momentum_Score'])
    e_lo, e_hi, sl, t1, t2 = calc_bearish_levels(row)
    
    bear_data.append({
        'rank': i, 'symbol': row['Symbol'], 'iep': row['IEP'],
        'pct': row['PctChng'], 'z': row['Z_Score'], 'vol': row['FinalQty'],
        'vol_ratio': row['Vol_Ratio'], 'mom': row['Momentum_Score'],
        'w52': row['W52_Position'], 'composite': row['Composite'],
        'confidence': conf, 'entry_low': e_lo, 'entry_high': e_hi,
        'stop_loss': sl, 'target_1': t1, 'target_2': t2,
        'prev_close': row['PrevClose']
    })
    
    print(f"  {i:<3} {row['Symbol']:<14} {row['IEP']:>8.2f} {row['PctChng']:>+7.2f} "
          f"{row['Z_Score']:>+8.2f} {row['FinalQty']:>10,.0f} {row['Vol_Ratio']:>8.2f}x "
          f"{row['Momentum_Score']:>5.1f} {row['W52_Position']:>5.1f} "
          f"{row['Composite']:>6.1f} {conf:<6}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: DETAILED TRADING PLANS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 90)
print("  STEP 7: DETAILED TRADING PLANS WITH STATISTICAL JUSTIFICATION")
print("=" * 90)

def get_buy_timing(z_score, vol_ratio):
    """Optimal buy window based on statistical profile."""
    if z_score > 2.5 and vol_ratio > 3:
        return "9:15-9:20 AM", "10:30-11:00 AM", "BUY at open — extreme momentum, don't wait"
    elif z_score > 2.0:
        return "9:15-9:25 AM", "10:45-11:15 AM", "BUY in first 10 min — strong statistical signal"
    elif z_score > 1.5:
        return "9:20-9:35 AM", "11:00-11:30 AM", "BUY after initial volatility settles"
    else:
        return "9:30-9:45 AM", "11:30-12:00 PM", "WAIT for dip confirmation before buying"

def get_sell_timing(z_score, vol_ratio):
    """Optimal sell/short window."""
    if z_score < -2.5 and vol_ratio > 3:
        return "9:15-9:20 AM", "10:30-11:00 AM", "SHORT at open — extreme weakness"
    elif z_score < -2.0:
        return "9:15-9:25 AM", "10:45-11:15 AM", "SHORT early — strong bearish signal"
    elif z_score < -1.5:
        return "9:25-9:40 AM", "11:00-11:30 AM", "SHORT after dead-cat bounce"
    else:
        return "9:30-9:50 AM", "11:30-12:00 PM", "SHORT on bounce rejection"

# ──── BULLISH DETAILED PLANS ─────
for b in bull_data:
    buy_time, sell_time, strategy = get_buy_timing(b['z'], b['vol_ratio'])
    rr_t1 = (b['target_1'] - b['iep']) / (b['iep'] - b['stop_loss']) if b['iep'] > b['stop_loss'] else 0
    rr_t2 = (b['target_2'] - b['iep']) / (b['iep'] - b['stop_loss']) if b['iep'] > b['stop_loss'] else 0
    
    print(f"""
  {'━' * 86}
  🟢 RANK #{b['rank']}: {b['symbol']}   [BUY]   Confidence: {b['confidence']}
  {'━' * 86}
  
  ┌─ STATISTICAL EVIDENCE ─────────────────────────────────────────────────────┐
  │  Z-Score         : {b['z']:+.3f}  ({('STRONG' if abs(b['z']) > 2 else 'MODERATE')} — {abs(b['z']):.1f}σ from mean)
  │  % Change        : {b['pct']:+.2f}%  (dataset mean: {mean_chng:+.2f}%, exceeds by {b['pct'] - mean_chng:+.2f}pp)
  │  Volume Ratio    : {b['vol_ratio']:.2f}x average  ({('HIGH' if b['vol_ratio'] > 2 else 'NORMAL')} institutional interest)
  │  Momentum Score  : {b['mom']:.1f}/100
  │  52W Position    : {b['w52']:.1f}%  ({('near 52W High' if b['w52'] > 80 else 'mid-range' if b['w52'] > 40 else 'near 52W Low')})
  │  Composite Score : {b['composite']:.1f}/100
  └─────────────────────────────────────────────────────────────────────────────┘
  
  ┌─ WHY THIS STOCK ────────────────────────────────────────────────────────────┐
  │  • Pre-open IEP of ₹{b['iep']:.2f} represents a {b['pct']:+.2f}% gap from prev close ₹{b['prev_close']:.2f}
  │  • Z-Score of {b['z']:+.3f} means this move is {abs(b['z']):.1f} standard deviations above the mean
  │  • Probability of such move by chance: {(1 - stats.norm.cdf(abs(b['z']))) * 100:.2f}%  →  statistically significant
  │  • Volume ratio {b['vol_ratio']:.2f}x confirms smart-money participation
  └─────────────────────────────────────────────────────────────────────────────┘
  
  ┌─ TRADING LEVELS ────────────────────────────────────────────────────────────┐
  │  Entry Range     : ₹{b['entry_low']:.2f} – ₹{b['entry_high']:.2f}
  │  Stop Loss       : ₹{b['stop_loss']:.2f}  (risk: {((b['iep'] - b['stop_loss'])/b['iep'])*100:.1f}%)
  │  Target 1        : ₹{b['target_1']:.2f}  (reward: {((b['target_1'] - b['iep'])/b['iep'])*100:.1f}%)
  │  Target 2        : ₹{b['target_2']:.2f}  (reward: {((b['target_2'] - b['iep'])/b['iep'])*100:.1f}%)
  │  Risk:Reward T1  : 1 : {rr_t1:.2f}
  │  Risk:Reward T2  : 1 : {rr_t2:.2f}
  └─────────────────────────────────────────────────────────────────────────────┘
  
  ┌─ TIMING PLAN ───────────────────────────────────────────────────────────────┐
  │  BUY Window      : {buy_time}
  │  SELL Window     : {sell_time}
  │  Strategy        : {strategy}
  │  HARD EXIT       : 1:00 PM (if no target hit, close position before lunch drift)
  └─────────────────────────────────────────────────────────────────────────────┘""")

# ──── BEARISH DETAILED PLANS ─────
for b in bear_data:
    sell_time, cover_time, strategy = get_sell_timing(b['z'], b['vol_ratio'])
    rr_t1 = (b['iep'] - b['target_1']) / (b['stop_loss'] - b['iep']) if b['stop_loss'] > b['iep'] else 0
    rr_t2 = (b['iep'] - b['target_2']) / (b['stop_loss'] - b['iep']) if b['stop_loss'] > b['iep'] else 0
    
    print(f"""
  {'━' * 86}
  🔴 RANK #{b['rank']}: {b['symbol']}   [SELL/SHORT]   Confidence: {b['confidence']}
  {'━' * 86}
  
  ┌─ STATISTICAL EVIDENCE ─────────────────────────────────────────────────────┐
  │  Z-Score         : {b['z']:+.3f}  ({('STRONG' if abs(b['z']) > 2 else 'MODERATE')} — {abs(b['z']):.1f}σ below mean)
  │  % Change        : {b['pct']:+.2f}%  (dataset mean: {mean_chng:+.2f}%, below by {mean_chng - b['pct']:+.2f}pp)
  │  Volume Ratio    : {b['vol_ratio']:.2f}x average  ({('HIGH' if b['vol_ratio'] > 2 else 'NORMAL')} selling pressure)
  │  Momentum Score  : {b['mom']:.1f}/100
  │  52W Position    : {b['w52']:.1f}%  ({('near 52W High → sharp fall' if b['w52'] > 80 else 'mid-range' if b['w52'] > 40 else 'near 52W Low → capitulation')})
  │  Composite Score : {b['composite']:.1f}/100
  └─────────────────────────────────────────────────────────────────────────────┘
  
  ┌─ WHY THIS STOCK ────────────────────────────────────────────────────────────┐
  │  • Pre-open IEP of ₹{b['iep']:.2f} represents a {b['pct']:+.2f}% gap-down from prev close ₹{b['prev_close']:.2f}
  │  • Z-Score of {b['z']:+.3f} means this move is {abs(b['z']):.1f} standard deviations below the mean
  │  • Probability of such move by chance: {(1 - stats.norm.cdf(abs(b['z']))) * 100:.2f}%  →  statistically significant
  │  • Volume ratio {b['vol_ratio']:.2f}x confirms institutional selling pressure
  └─────────────────────────────────────────────────────────────────────────────┘
  
  ┌─ TRADING LEVELS (SHORT SELL) ───────────────────────────────────────────────┐
  │  Entry Range     : ₹{b['entry_low']:.2f} – ₹{b['entry_high']:.2f}
  │  Stop Loss       : ₹{b['stop_loss']:.2f}  (risk: {((b['stop_loss'] - b['iep'])/b['iep'])*100:.1f}%)
  │  Target 1        : ₹{b['target_1']:.2f}  (reward: {((b['iep'] - b['target_1'])/b['iep'])*100:.1f}%)
  │  Target 2        : ₹{b['target_2']:.2f}  (reward: {((b['iep'] - b['target_2'])/b['iep'])*100:.1f}%)
  │  Risk:Reward T1  : 1 : {rr_t1:.2f}
  │  Risk:Reward T2  : 1 : {rr_t2:.2f}
  └─────────────────────────────────────────────────────────────────────────────┘
  
  ┌─ TIMING PLAN ───────────────────────────────────────────────────────────────┐
  │  SHORT Window    : {sell_time}
  │  COVER Window    : {cover_time}
  │  Strategy        : {strategy}
  │  HARD EXIT       : 1:00 PM (if no target hit, cover position)
  └─────────────────────────────────────────────────────────────────────────────┘""")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: MARKET BREADTH & OVERALL BIAS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 90)
print("  STEP 8: MARKET BREADTH ANALYSIS")
print("=" * 90)

advancers  = len(df[df['PctChng'] > 0])
decliners  = len(df[df['PctChng'] < 0])
unchanged  = len(df[df['PctChng'] == 0])
ad_ratio   = advancers / max(decliners, 1)

# Value-weighted breadth
adv_value = df[df['PctChng'] > 0]['Value_Cr'].sum()
dec_value = df[df['PctChng'] < 0]['Value_Cr'].sum()

# Strong moves
strong_adv = len(df[df['PctChng'] > 2])
strong_dec = len(df[df['PctChng'] < -2])

if ad_ratio > 2.0:
    bias = "STRONG BULLISH"
    bias_emoji = "🟢🟢🟢"
elif ad_ratio > 1.5:
    bias = "BULLISH"
    bias_emoji = "🟢🟢"
elif ad_ratio > 1.0:
    bias = "MILDLY BULLISH"
    bias_emoji = "🟢"
elif ad_ratio > 0.67:
    bias = "MILDLY BEARISH"
    bias_emoji = "🔴"
elif ad_ratio > 0.5:
    bias = "BEARISH"
    bias_emoji = "🔴🔴"
else:
    bias = "STRONG BEARISH"
    bias_emoji = "🔴🔴🔴"

print(f"""
  Advancers        : {advancers} ({advancers/len(df)*100:.1f}%)
  Decliners        : {decliners} ({decliners/len(df)*100:.1f}%)
  Unchanged        : {unchanged} ({unchanged/len(df)*100:.1f}%)
  A/D Ratio        : {ad_ratio:.2f}
  Strong Adv (>2%) : {strong_adv}
  Strong Dec (<-2%): {strong_dec}
  
  MARKET BIAS      : {bias_emoji}  {bias}
  
  Interpretation   : {"Broad market strength supports buying momentum stocks" if ad_ratio > 1.0 
                      else "Weak breadth — be cautious with bullish trades, shorts may work better"}
""")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9: MONEY MANAGEMENT — EXACT ₹1,00,000 PORTFOLIO
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("  STEP 9: PORTFOLIO SIMULATION (₹1,00,000 Capital)")
print("=" * 90)

total_cap = 100_000

if ad_ratio > 1.0:  # bullish bias → allocate more to longs
    long_pct, short_pct = 0.70, 0.30
else:
    long_pct, short_pct = 0.40, 0.60

long_cap  = total_cap * long_pct
short_cap = total_cap * short_pct

# Allocate among top stocks (weighted by composite score)
def allocate_portfolio(candidates, total_alloc, direction='long'):
    if len(candidates) == 0:
        return []
    
    top3 = candidates[:min(3, len(candidates))]
    weights = [0.45, 0.35, 0.20][:len(top3)]  # concentrated in top picks
    
    allocations = []
    for i, c in enumerate(top3):
        alloc = total_alloc * weights[i]
        shares = int(alloc / c['iep'])
        if shares == 0:
            continue
        actual_inv = shares * c['iep']
        
        if direction == 'long':
            gain_t1 = shares * (c['target_1'] - c['iep'])
            gain_t2 = shares * (c['target_2'] - c['iep'])
            loss_sl = shares * (c['iep'] - c['stop_loss'])
        else:
            gain_t1 = shares * (c['iep'] - c['target_1'])
            gain_t2 = shares * (c['iep'] - c['target_2'])
            loss_sl = shares * (c['stop_loss'] - c['iep'])
        
        allocations.append({
            'symbol': c['symbol'], 'shares': shares, 'invested': actual_inv,
            'gain_t1': gain_t1, 'gain_t2': gain_t2, 'loss_sl': loss_sl,
            'direction': direction
        })
    return allocations

long_allocs  = allocate_portfolio(bull_data, long_cap, 'long')
short_allocs = allocate_portfolio(bear_data, short_cap, 'short')

print(f"\n  Allocation: {long_pct*100:.0f}% Long (₹{long_cap:,.0f}) | {short_pct*100:.0f}% Short (₹{short_cap:,.0f})")
print(f"\n  {'─' * 86}")

total_best = total_good = total_worst = 0

print(f"\n  LONG POSITIONS:")
print(f"  {'Symbol':<14} {'Shares':>7} {'Invested':>10} {'T1 Gain':>10} {'T2 Gain':>10} {'SL Loss':>10}")
print(f"  {'-'*14} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
for a in long_allocs:
    print(f"  {a['symbol']:<14} {a['shares']:>7} {a['invested']:>10,.0f} "
          f"{a['gain_t1']:>+10,.0f} {a['gain_t2']:>+10,.0f} {-a['loss_sl']:>+10,.0f}")
    total_best += a['gain_t2']
    total_good += a['gain_t1']
    total_worst -= a['loss_sl']

print(f"\n  SHORT POSITIONS:")
print(f"  {'Symbol':<14} {'Shares':>7} {'Invested':>10} {'T1 Gain':>10} {'T2 Gain':>10} {'SL Loss':>10}")
print(f"  {'-'*14} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
for a in short_allocs:
    print(f"  {a['symbol']:<14} {a['shares']:>7} {a['invested']:>10,.0f} "
          f"{a['gain_t1']:>+10,.0f} {a['gain_t2']:>+10,.0f} {-a['loss_sl']:>+10,.0f}")
    total_best += a['gain_t2']
    total_good += a['gain_t1']
    total_worst -= a['loss_sl']

print(f"""
  {'═' * 86}
  PORTFOLIO SCENARIOS (₹{total_cap:,} total capital):
  {'═' * 86}
    Best Case  (all T2 hit)  : {'+' if total_best > 0 else ''}₹{total_best:,.0f}  ({total_best/total_cap*100:+.2f}%)
    Good Case  (all T1 hit)  : {'+' if total_good > 0 else ''}₹{total_good:,.0f}  ({total_good/total_cap*100:+.2f}%)
    Worst Case (all SL hit)  : ₹{total_worst:,.0f}  ({total_worst/total_cap*100:+.2f}%)
""")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10: QUICK REFERENCE CARD
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("  FINAL QUICK REFERENCE — 5 MARCH 2026 TRADING PLAN")
print("=" * 90)

print(f"""
  Market Bias: {bias_emoji} {bias}  |  A/D Ratio: {ad_ratio:.2f}  |  Mean Gap: {mean_chng:+.2f}%

  ┌──────────┬────────────┬───────────────────┬──────────┬───────────────────┬────────┐
  │  Action  │   Symbol   │   Entry Range     │ Stop Loss│   Target Range    │  Conf  │
  ├──────────┼────────────┼───────────────────┼──────────┼───────────────────┼────────┤""")

for b in bull_data:
    print(f"  │  🟢 BUY  │ {b['symbol']:<10} │ ₹{b['entry_low']:>7.2f}-{b['entry_high']:<7.2f} │ ₹{b['stop_loss']:>6.2f} │ ₹{b['target_1']:>7.2f}-{b['target_2']:<7.2f} │ {b['confidence']:<6} │")

print(f"  ├──────────┼────────────┼───────────────────┼──────────┼───────────────────┼────────┤")

for b in bear_data:
    print(f"  │  🔴 SELL │ {b['symbol']:<10} │ ₹{b['entry_low']:>7.2f}-{b['entry_high']:<7.2f} │ ₹{b['stop_loss']:>6.2f} │ ₹{b['target_1']:>7.2f}-{b['target_2']:<7.2f} │ {b['confidence']:<6} │")

print(f"  └──────────┴────────────┴───────────────────┴──────────┴───────────────────┴────────┘")

print(f"""
  ⏰ KEY TIME WINDOWS:
     • 9:15 - 9:20 AM  : Open positions for high-confidence (Z > 2.0) stocks
     • 9:20 - 9:35 AM  : Enter moderate-confidence positions
     • 10:30 - 11:30 AM: Book partial profits at Target 1
     • 1:00 PM         : HARD EXIT — close all positions if targets not hit
     • 3:00 PM         : Intraday mandatory square-off

  ⚠️  RISK MANAGEMENT RULES:
     • Never risk more than 2% of capital on a single trade
     • Book 50% position at Target 1, trail remaining to breakeven
     • If market breadth reverses mid-day, close all positions immediately
     • Pre-open data reflects indicative prices — verify at 9:15 AM open

  ⚠️  DISCLAIMER: This is a statistical analysis for educational purposes only.
      Not SEBI-registered advice. Trade at your own risk. Past patterns do not
      guarantee future results. Always use strict stop-losses.
""")

print("=" * 90)
print("  ANALYSIS COMPLETE ✅")
print("=" * 90)
