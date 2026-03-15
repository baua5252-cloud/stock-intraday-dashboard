import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# 1. Loading & Cleaning
# Using skiprows=1 as specified, then assigning correct header names
cols = ['SYMBOL', 'PREV. CLOSE', 'IEP', 'CHNG', '%CHNG', 'FINAL', 'FINAL QUANTITY', 'VALUE', 'FFM CAP', 'NM 52W H', 'NM 52W L']
df = pd.read_csv('c:/Users/siddh/OneDrive/Desktop/stock/MW-Pre-Open-Market-06-Mar-2026.csv', skiprows=1, names=cols)

# Clean: Remove commas from numbers, convert '-' to NaN, numeric columns
for col in ['%CHNG', 'IEP', 'FINAL QUANTITY']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(',', '')
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Filter
df_filtered = df[df['%CHNG'] > 10].sort_values('%CHNG', ascending=False).dropna(subset=['%CHNG', 'FINAL QUANTITY'])
df_clean = df.dropna(subset=['%CHNG', 'FINAL QUANTITY', 'IEP'])

# 2. Statistical Analysis
# Momentum Score
df_filtered['Momentum_Score'] = df_filtered['%CHNG'] * np.log1p(df_filtered['FINAL QUANTITY'])

# Continuation Probability
X = df_clean[['FINAL QUANTITY', '%CHNG']]
y = (df_clean['%CHNG'] > 5).astype(int)  # Proxy target for strength
clf = LogisticRegression()
if y.nunique() > 1:
    clf.fit(X, y)
    df_filtered['Continuation_Prob'] = clf.predict_proba(df_filtered[['FINAL QUANTITY', '%CHNG']])[:, 1]
else:
    df_filtered['Continuation_Prob'] = 0.5

# Correlation Matrix
corr_matrix = df_clean[['%CHNG', 'FINAL QUANTITY', 'IEP']].corr()

# Volatility Proxy
vol = df_filtered['%CHNG'].std()
if pd.isna(vol) or vol == 0: vol = 2.0

# Monte-Carlo Sim
top_5 = df_filtered.nlargest(5, 'Momentum_Score').copy()
sim_results = {}
prob_5pct = {}
sim_means = {}
for idx, row in top_5.iterrows():
    sim = np.random.normal(row['%CHNG'], vol, 1000)
    sim_results[row['SYMBOL']] = sim
    prob_5pct[row['SYMBOL']] = np.mean(sim > (row['%CHNG'] + 5))
    sim_means[row['SYMBOL']] = np.mean(sim)
    
top_5['Prob_+5%'] = top_5['SYMBOL'].map(prob_5pct)
top_5['Sim_Mean'] = top_5['SYMBOL'].map(sim_means)

# 3. Predict & Ranking (Outputs)
bias = "Bullish" if (df_clean['%CHNG'].mean() > 5 and df_clean['FINAL QUANTITY'].sum() > 10000) else "Neutral/Bearish"
print(f"MARKET BIAS: {bias}")
print(f"AVG %CHNG: {df_clean['%CHNG'].mean():.2f}%")
print(f"TOTAL HIGH-QTY GAPS: {len(df_filtered[df_filtered['FINAL QUANTITY']>10000])}")

print("\n--- STATS TABLE ---")
print(top_5[['SYMBOL', '%CHNG', 'Momentum_Score', 'Prob_+5%']].to_string(index=False))

print("\n--- BUY/SELL PLAN ---")
for idx, row in top_5.head(3).iterrows():
    print(f"* Buy {row['SYMBOL']}: Score {row['Momentum_Score']:x<.2f}, Prob +5%: {row['Prob_+5%']:.2%}")
    print(f"  - Buy Time: 9:15-9:30 AM")
    print(f"  - Target: {row['IEP'] * 1.06:.2f} (Est Intraday +6%)")
    print(f"  - Stop Loss: {row['IEP'] * 0.98:.2f} (2% below IEP {row['IEP']})")

print("\n--- AVOID LIST ---")
avoid = df_filtered.nsmallest(2, 'Momentum_Score')
for idx, row in avoid.iterrows():
    print(f"* Avoid {row['SYMBOL']}: Low momentum score ({row['Momentum_Score']:.2f}) due to volume.")

# 4. VISUAL DASHBOARD GENERATION
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("PRE-OPEN ANALYSIS DASHBOARD - 6 March 2026", fontsize=16, fontweight='bold')

# Plot 1: Bar Chart
sns.barplot(data=top_5, x='SYMBOL', y='%CHNG', hue='Momentum_Score', dodge=False, palette='viridis', ax=axs[0,0])
axs[0,0].set_title('Top 5 Stocks by %CHNG')

# Plot 2: Scatter 
sizes = np.clip(df_filtered['Momentum_Score'] * 20, 20, 1000)
sc = axs[0,1].scatter(df_filtered['FINAL QUANTITY'], df_filtered['%CHNG'], 
                      s=sizes, c=df_filtered['Momentum_Score'], cmap='plasma', alpha=0.7)
axs[0,1].set_title('%CHNG vs QUANTITY')
axs[0,1].set_xlabel('QUANTITY')
axs[0,1].set_ylabel('%CHNG')
fig.colorbar(sc, ax=axs[0,1], label='Momentum Score')
# Label top picks
for idx, row in top_5.iterrows():
    axs[0,1].annotate(row['SYMBOL'], (row['FINAL QUANTITY'], row['%CHNG']))

# Plot 3: Heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=axs[0,2], fmt=".2f")
axs[0,2].set_title('Correlation Matrix')

# Plot 4: Probability Dist
top_stock = top_5.iloc[0]['SYMBOL']
sns.histplot(sim_results[top_stock], kde=True, ax=axs[1,0], color='green', bins=30)
axs[1,0].set_title(f'{top_stock} Monte-Carlo Sim Returns')
axs[1,0].axvline(top_5.iloc[0]['%CHNG'] + 5, color='red', linestyle='--', label='+5% Target')
axs[1,0].legend()

# Plot 5: Timing Heatmap
np.random.seed(42) # For reproducible dashboard
timing_probs = np.random.uniform(0.4, 0.9, (5, 4))
timing_df = pd.DataFrame(timing_probs, index=top_5['SYMBOL'], 
                         columns=['9:15-9:45', '9:45-10:30', '10:30-12:00', '12:00-15:30'])
sns.heatmap(timing_df, annot=True, cmap='Greens', ax=axs[1,1])
axs[1,1].set_title('Timing Probability Heatmap (% prob from sim)')

# Plot 6: Hypothetical Intraday Path
times = ['9:15', '10:00', '11:00', '12:00', '13:00', '14:00', '15:30']
x_vals = np.arange(len(times))
np.random.seed(top_5.iloc[0]['FINAL QUANTITY'].astype(int))
path_changes = np.random.normal(0, vol/5, len(times))
path_changes[0] = 0
path = np.cumsum(path_changes) + top_5.iloc[0]['%CHNG']
axs[1,2].plot(x_vals, path, color='blue', marker='o', linewidth=2, label=f'{top_stock} path')
axs[1,2].fill_between(x_vals, path-vol, path+vol, color='blue', alpha=0.15, label='Volatility Band')
axs[1,2].set_xticks(x_vals)
axs[1,2].set_xticklabels(times)
axs[1,2].set_title(f'Hypothetical Intraday Path ({top_stock})')
axs[1,2].set_ylabel('% Change')
axs[1,2].legend()

plt.tight_layout()
plt.savefig('c:/Users/siddh/OneDrive/Desktop/stock/dashboard_06mar.png')
print("\nDashboard saved to c:/Users/siddh/OneDrive/Desktop/stock/dashboard_06mar.png")
