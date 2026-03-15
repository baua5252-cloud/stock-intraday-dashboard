import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os

def clean_numeric(x):
    if isinstance(x, str):
        x = x.replace(',', '').replace('-', 'NaN')
    return pd.to_numeric(x, errors='coerce')

def load_and_merge():
    df_04 = pd.read_csv('T20-GL-gainers-allSec-04-Mar-2026.csv')
    df_05 = pd.read_csv('T20-GL-gainers-allSec-05-Mar-2026.csv')
    df_pre = pd.read_csv('MW-Pre-Open-Market-05-Mar-2026.csv')
    
    # Clean headers
    df_pre.columns = [c.strip().replace('\n', '') for c in df_pre.columns]
    
    # Process 04
    df_04.rename(columns={'%chng': '%CHNG', 'LTP': 'FINAL', 'Volume': 'FINAL QUANTITY'}, inplace=True)
    for col in ['FINAL', '%CHNG', 'FINAL QUANTITY', 'High', 'Low', 'Prev. Close', 'Open']:
        if col in df_04.columns: df_04[col] = df_04[col].apply(clean_numeric)
    df_04['Date'] = '2026-03-04'
    
    # Process 05
    df_05.rename(columns={'%chng': '%CHNG', 'LTP': 'FINAL', 'Volume': 'FINAL QUANTITY'}, inplace=True)
    for col in ['FINAL', '%CHNG', 'FINAL QUANTITY', 'High', 'Low', 'Prev. Close', 'Open']:
        if col in df_05.columns: df_05[col] = df_05[col].apply(clean_numeric)
    df_05['Date'] = '2026-03-05'
    
    # Process Pre
    df_pre.rename(columns={'SYMBOL': 'Symbol', 'FINAL QUANTITY': 'Volume'}, inplace=True)
    for col in ['PREV. CLOSE', 'IEP', 'CHNG', '%CHNG', 'FINAL', 'Volume']:
        if col in df_pre.columns: df_pre[col] = df_pre[col].apply(clean_numeric)
    df_pre['Date'] = '2026-03-05_pre'
    df_pre['FINAL'] = np.where(df_pre['FINAL'].isna(), df_pre['IEP'], df_pre['FINAL'])
    
    df_04.rename(columns={'FINAL QUANTITY': 'Volume', 'FINAL': 'LTP', '%CHNG': '%chng'}, inplace=True)
    df_05.rename(columns={'FINAL QUANTITY': 'Volume', 'FINAL': 'LTP', '%CHNG': '%chng'}, inplace=True)
    df_pre.rename(columns={'FINAL': 'LTP', '%CHNG': '%chng'}, inplace=True)
    
    # Add High/Low to Pre to avoid NaNs downstream if possible (use LTP proxy)
    df_pre['High'] = df_pre['LTP'].fillna(0)
    df_pre['Low'] = df_pre['PREV. CLOSE'].fillna(0)
    df_pre['Prev. Close'] = df_pre['PREV. CLOSE'].fillna(0)
    
    cols = ['Symbol', 'Date', '%chng', 'Volume', 'LTP', 'High', 'Low', 'Prev. Close']
    
    unified_df = pd.concat([
        df_04[[c for c in cols if c in df_04.columns]],
        df_05[[c for c in cols if c in df_05.columns]],
        df_pre[[c for c in cols if c in df_pre.columns]]
    ])
    
    # Derived Columns
    unified_df['Momentum_Score'] = unified_df['%chng'] * np.log10(unified_df['Volume'] + 1)
    
    high_low_diff = unified_df['High'] - unified_df['Low']
    unified_df['Close_Strength_pct'] = np.where(high_low_diff > 0, 
                                               ((unified_df['LTP'] - unified_df['Low']) / high_low_diff) * 100, 
                                               100) # Close at high if diff is 0
                                               
    prev_close = unified_df['Prev. Close'].replace(0, np.nan)
    unified_df['Range_pct'] = np.where(prev_close.notna(),
                                      (high_low_diff / prev_close) * 100,
                                      0)
                                      
    # Multi_day_strength
    sym_counts = unified_df['Symbol'].value_counts()
    multi_day_syms = sym_counts[sym_counts > 1].index
    
    avg_chngs = unified_df[unified_df['Symbol'].isin(multi_day_syms)].groupby('Symbol')['%chng'].mean().to_dict()
    unified_df['Multi_day_strength'] = unified_df['Symbol'].map(lambda x: avg_chngs.get(x, 0))
    
    return df_04, df_05, df_pre, unified_df

df_04, df_05, df_pre, unified = load_and_merge()

# 2. Market Regime Classification
def market_regime(df_04, df_05, df_pre):
    stats = []
    regimes = []
    
    for name, df in zip(['4-Mar EOD', '5-Mar PRE', '5-Mar EOD'], [df_04, df_pre, df_05]):
        mean_c = df['%chng'].mean()
        std_c = df['%chng'].std()
        tot_v = df['Volume'].sum()
        gt_10 = (df['%chng'] > 10).sum() / len(df) * 100 if len(df) > 0 else 0
        stats.append((name, mean_c, std_c, tot_v, gt_10))
        
    stats_df = pd.DataFrame(stats, columns=['Period', 'Mean_%chng', 'Std_%chng', 'Total_Vol', 'Pct_Gt_10'])
    
    latest_mean = stats_df['Mean_%chng'].iloc[-1]
    latest_gt10 = stats_df['Pct_Gt_10'].iloc[-1]
    
    # Simple thresholds for bias
    if latest_mean > 12 and latest_gt10 > 50:
        bias = "Strongly Bullish"
        probs = [0.8, 0.1, 0.1] # Bull, Neut, Bear
    elif latest_mean > 8:
        bias = "Mild Bullish"
        probs = [0.6, 0.3, 0.1]
    elif latest_mean < -3:
        bias = "Mild Bearish"
        probs = [0.2, 0.3, 0.5]
    elif latest_mean <= -8:
        bias = "Strongly Bearish"
        probs = [0.1, 0.1, 0.8]
    else:
        bias = "Neutral"
        probs = [0.33, 0.34, 0.33]
        
    # We are dealing mostly with gainers list, so it typically skews bullish.
    # We adjust logic:
    if latest_mean > 10:
        bias = "Strongly Bullish"
        probs = [0.7, 0.2, 0.1]
        
    return bias, probs, stats_df

bias, probs, stats_df = market_regime(df_04, df_05, df_pre)

# 3. Stock Scoring & Selection
def select_stocks(df_05, unified):
    c_df = df_05[(df_05['%chng'] > 10) & (df_05['Volume'] > 1000000)].copy()
    
    if len(c_df) == 0:
         c_df = df_05[(df_05['%chng'] > 5) & (df_05['Volume'] > 500000)].copy()
         
    # Merge with latest derived metrics
    latest_metrics = unified[unified['Date'] == '2026-03-05'].set_index('Symbol')[['Momentum_Score', 'Close_Strength_pct', 'Range_pct', 'Multi_day_strength']]
    c_df = c_df.join(latest_metrics, on='Symbol', how='left')
    
    w1, w2, w3, w4 = 0.4, 0.25, 0.2, 0.15
    
    # Normalize features for score
    m_max = c_df['Momentum_Score'].max() or 1
    v_log = np.log10(c_df['Volume'].replace(0, 1) / 1e6)
    v_max = v_log.max() or 1
    mds_max = c_df['Multi_day_strength'].max() or 1
    
    c_df['Final_Score'] = (
        w1 * (c_df['Momentum_Score'] / m_max) * 100 +
        w2 * c_df['Close_Strength_pct'] + 
        w3 * (v_log / v_max) * 100 * (v_log > 0) + # only positive vol logs add score
        w4 * (c_df['Multi_day_strength'] / mds_max) * 100
    )
    
    longs = c_df.sort_values('Final_Score', ascending=False).head(4)
    # Since dataset is only gainers, shorts are technically weakest gainers.
    shorts = c_df.sort_values('Final_Score', ascending=True).head(2) if 'Bearish' in bias else pd.DataFrame()
    
    return longs, shorts, c_df

longs, shorts, scored_df = select_stocks(df_05, unified)

# 4. Intraday Timing Model
def intraday_timing(stocks_df):
    windows = ['A (9:15-9:45)', 'B (9:45-11:00)', 'C (11:30-13:00)', 'D (13:30-15:00)']
    timings = []
    
    for _, row in stocks_df.iterrows():
        priors = np.array([0.30, 0.25, 0.25, 0.20])
        
        cs = row.get('Close_Strength_pct', 50)
        rp = row.get('Range_pct', 5)
        
        # Adjust probs based on metrics
        if cs > 80: # Strong close pushes momentum early
            priors[0] += 0.15
            priors[1] += 0.10
            priors[2] -= 0.10
            priors[3] -= 0.15
        elif cs < 40: # Weak close pushes momentum late (reversal)
            priors[0] -= 0.10
            priors[3] += 0.20
            
        if rp > 10: # High range means volatility, earlier exhaustion
            priors[0] += 0.10
            priors[3] -= 0.10
            
        priors = np.clip(priors, 0, 1)
        priors = priors / priors.sum() # Normalize
        
        best_idx = np.argmax(priors)
        best_window = windows[best_idx]
        if best_idx == 3: exit_window = "EOD (15:15)"
        elif best_idx == 2: exit_window = "D (13:30-15:00)"
        else: exit_window = windows[best_idx+1]
        
        volatility_scaling = row.get('%chng', 5) * 0.4 # roughly 40% of prior day move
        expected_move = float(volatility_scaling)
        
        timings.append({
            'Symbol': row['Symbol'],
            'Prob_A': priors[0],
            'Prob_B': priors[1],
            'Prob_C': priors[2],
            'Prob_D': priors[3],
            'Best_Entry': best_window,
            'Best_Exit': exit_window,
            'Exp_Move': expected_move,
            'Final_Score': row['Final_Score'],
            'LTP': row['LTP'],
            'Close_Strength_pct': cs
        })
        
    return pd.DataFrame(timings)

long_timings = intraday_timing(longs)

# 5. Dashboard Visualizations
plt.style.use('ggplot')
fig = plt.figure(figsize=(18, 14))

# Chart 1: Bar plot
ax1 = plt.subplot(3, 2, 1)
top_8 = scored_df.sort_values('Final_Score', ascending=False).head(8)
y_pos = np.arange(len(top_8))
colors = ['#2ca02c' if s > top_8['Final_Score'].median() else '#1f77b4' for s in top_8['Final_Score']]
ax1.barh(y_pos, top_8['Final_Score'], align='center', color=colors)
ax1.set_yticks(y_pos, labels=top_8['Symbol'])
ax1.invert_yaxis()
ax1.set_title("Top 8 Stocks by Final Score")
ax1.set_xlabel("Final Score")

# Chart 2: Heatmap
ax2 = plt.subplot(3, 2, 2)
if len(long_timings) > 0:
    hm_data = long_timings.set_index('Symbol')[['Prob_A', 'Prob_B', 'Prob_C', 'Prob_D']]
    cax = ax2.imshow(hm_data.values, cmap='coolwarm', aspect='auto')
    ax2.set_xticks(np.arange(len(hm_data.columns)), labels=hm_data.columns)
    ax2.set_yticks(np.arange(len(hm_data.index)), labels=hm_data.index)
    for i in range(len(hm_data.index)):
        for j in range(len(hm_data.columns)):
            text = ax2.text(j, i, f"{hm_data.values[i, j]:.2f}", ha="center", va="center", color="black" if hm_data.values[i, j] > 0.5 or hm_data.values[i, j] < 0.2 else "white")
    plt.colorbar(cax, ax=ax2)
    ax2.set_title("Intraday Window Probabilities")

# Chart 3: Scatter
ax3 = plt.subplot(3, 2, 3)
scored_df_plot = scored_df.copy()
scored_df_plot['Log_Vol'] = np.log10(scored_df_plot['Volume'] + 1)
scatter = ax3.scatter(scored_df_plot['Log_Vol'], scored_df_plot['%chng'], 
                      s=scored_df_plot['Close_Strength_pct']*3, 
                      c=scored_df_plot['Final_Score'], cmap='plasma', alpha=0.7)
ax3.set_title("Volume (Log) vs %Chng (Bubble size = Close Strength)")
ax3.set_xlabel("Log10 Volume")
ax3.set_ylabel("% Chng")
for idx, row in top_8.head(4).iterrows():
    ax3.annotate(row['Symbol'], (np.log10(row['Volume']+1), row['%chng']))
plt.colorbar(scatter, ax=ax3, label='Final Score')

# Chart 4: Multi-line
ax4 = plt.subplot(3, 2, 4)
top_syms = longs['Symbol'].tolist()
multi_data = unified[unified['Symbol'].isin(top_syms)].copy()
# Just plot available data
for sym in top_syms:
    sym_data = multi_data[multi_data['Symbol'] == sym].sort_values('Date')
    ax4.plot(sym_data['Date'], sym_data['%chng'], marker='o', label=sym)
ax4.set_title("Performance Across Dates (Where Data Available)")
ax4.legend()

# Chart 5: Pie Chart
ax5 = plt.subplot(3, 2, 5)
ax5.pie(probs, labels=['Bullish', 'Neutral', 'Bearish'], autopct='%1.1f%%', colors=['#2ca02c', '#7f7f7f', '#d62728'])
ax5.set_title(f"Market Bias Probability: {bias}")

plt.tight_layout()
plt.savefig('intraday_dashboard.png')
print("Dashboard saved as intraday_dashboard.png")

# Write tabular data and results
with open("dashboard_metrics_output.txt", "w", encoding="utf-8") as f:
    f.write(f"TOMORROW BIAS: {bias}\n\n")
    f.write(f"--- REGIME STATS ---\n{stats_df.to_string()}\n\n")
    f.write(f"--- LONG TIMINGS ---\n{long_timings.to_string()}\n")
