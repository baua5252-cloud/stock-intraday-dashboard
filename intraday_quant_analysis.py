import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def load_and_clean(file_path):
    df = pd.read_csv(file_path)
    df.columns = [c.strip().replace('\n', '') for c in df.columns]
    
    def clean_numeric(x):
        if isinstance(x, str):
            x = x.replace(',', '').replace('-', 'NaN')
        return pd.to_numeric(x, errors='coerce')

    for col in ['Open', 'High', 'Low', 'Prev. Close', 'LTP', '%chng', 'Volume', 'Value']:
        if col in df.columns:
            df[col] = df[col].apply(clean_numeric)
            
    return df

def perform_analysis():
    file_path = 'T20-GL-gainers-allSec-05-Mar-2026.csv'
    df = load_and_clean(file_path)
    
    # Filter > 10%
    df_filtered = df[df['%chng'] > 10.0].copy()
    
    # Dataset stats on the filtered set or original? "Filter stocks where >10%, Calculate statistical indicators"
    # Usually dataset average refers to the whole uploaded dataset.
    mean_chng = df['%chng'].mean()
    median_chng = df['%chng'].median()
    std_chng = df['%chng'].std()
    avg_vol = df['Volume'].mean()
    
    # Calculate indicators on the original or filtered? Let's do it on all to get correct Z-score
    df['Z_score'] = (df['%chng'] - mean_chng) / std_chng
    df['Vol_Strength'] = df['Volume'] / avg_vol
    
    # Strength of Close (SoC)
    df['SoC'] = np.where((df['High'] - df['Low']) == 0, 1.0, (df['LTP'] - df['Low']) / (df['High'] - df['Low']))
    
    # Update filtered set with new columns
    df_filtered = df[df['%chng'] > 10.0].copy()
    
    # Identify Momentum Continuation Candidates
    # Z-score > 1, SoC > 0.75, Vol > Avg
    candidates = df_filtered[(df_filtered['Z_score'] > 1.0) & 
                             (df_filtered['SoC'] > 0.75) & 
                             (df_filtered['Volume'] > avg_vol)].copy()
    
    if len(candidates) < 5:
        # Relax criteria to get top 5
        candidates = df_filtered.sort_values(by=['SoC', 'Z_score', 'Vol_Strength'], ascending=False).head(5)
        
    # Predictive Model: Probability Score
    max_z = df['Z_score'].max() if df['Z_score'].max() > 0 else 1
    max_vol = df['Vol_Strength'].max() if df['Vol_Strength'].max() > 0 else 1
    
    candidates['Prob_Score'] = (candidates['SoC'] * 0.4 + 
                                (candidates['Z_score'] / max_z) * 0.3 + 
                                (candidates['Vol_Strength'] / max_vol) * 0.3) * 100
    candidates['Prob_Score'] = candidates['Prob_Score'].clip(upper=99.9)
    
    candidates = candidates.sort_values(by='Prob_Score', ascending=False).head(5)
    
    # Visualizations
    plt.style.use('ggplot')
    
    # 1. Histogram of percentage change
    plt.figure(figsize=(8,5))
    plt.hist(df['%chng'].dropna(), bins=10, color='skyblue', edgecolor='black')
    plt.axvline(mean_chng, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_chng:.2f}%')
    plt.title('Distribution of Percentage Change')
    plt.xlabel('% Change')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig('hist_pct_change.png')
    plt.close()
    
    # 2. Z-score momentum chart
    plt.figure(figsize=(10,5))
    plt.bar(df_filtered['Symbol'], df_filtered['Z_score'], color='orange')
    plt.axhline(1.0, color='red', linestyle='dashed', label='Z=1 Threshold')
    plt.xticks(rotation=45, ha='right')
    plt.title('Z-Score Momentum for Gainers > 10%')
    plt.ylabel('Z-Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig('z_score_chart.png')
    plt.close()
    
    # 3. Volume vs price change scatter
    plt.figure(figsize=(8,5))
    plt.scatter(df_filtered['%chng'], df_filtered['Vol_Strength'], alpha=0.7, color='purple')
    for i, txt in enumerate(df_filtered['Symbol']):
        if df_filtered.iloc[i]['Symbol'] in candidates['Symbol'].values:
            plt.annotate(txt, (df_filtered.iloc[i]['%chng'], df_filtered.iloc[i]['Vol_Strength']))
    plt.title('Volume Strength vs % Change')
    plt.xlabel('% Change')
    plt.ylabel('Volume Strength (x Avg)')
    plt.tight_layout()
    plt.savefig('vol_vs_price_scatter.png')
    plt.close()
    
    # 4. Momentum ranking bar chart
    plt.figure(figsize=(8,5))
    plt.bar(candidates['Symbol'], candidates['Prob_Score'], color='teal')
    plt.title('Top Predicted Momentum Stocks (Probability %)')
    plt.ylabel('Probability Score')
    plt.tight_layout()
    plt.savefig('momentum_ranking.png')
    plt.close()
    
    # 5. Trade setup diagram (Conceptual plotting)
    fig, axes = plt.subplots(1, len(candidates), figsize=(15, 4))
    if len(candidates) == 1: axes = [axes]
    
    report_lines = []
    report_lines.append("# Intraday Trading Plan for Tomorrow\n")
    report_lines.append(f"**Data Summary**")
    report_lines.append(f"- Total stocks analyzed: {len(df)}")
    report_lines.append(f"- Mean % Change: {mean_chng:.2f}%")
    report_lines.append(f"- Median % Change: {median_chng:.2f}%")
    report_lines.append(f"- Std Dev % Change: {std_chng:.2f}%")
    report_lines.append(f"- Avg Volume: {avg_vol:,.0f}\n")
    
    report_lines.append("## Filtered Stocks (>10% change)")
    report_lines.append("| Symbol | LTP | % Chng | Z-Score | SoC | Vol Strength |")
    report_lines.append("|---|---|---|---|---|---|")
    for _, r in df_filtered.iterrows():
        report_lines.append(f"| {r['Symbol']} | {r['LTP']} | {r['%chng']}% | {r['Z_score']:.2f} | {r['SoC']:.2f} | {r['Vol_Strength']:.2f} |")
    report_lines.append("\n")
    
    report_lines.append("## Top Predicted Intraday Momentum Stocks\n")
    
    for idx, (i, r) in enumerate(candidates.iterrows()):
        sym = r['Symbol']
        ltp = r['LTP']
        entry_price = ltp * 1.005 # Expected morning entry slightly above close if momentum continues
        sl = r['Low'] if r['Low'] > (ltp*0.95) else ltp * 0.96 # Stop at day low or max 4%
        target = entry_price + (entry_price - sl) * 2 # 1:2 R:R roughly
        
        axes[idx].plot([0, 1, 2], [sl, entry_price, target], marker='o', color='blue')
        axes[idx].axhline(sl, color='red', linestyle='--', label='SL')
        axes[idx].axhline(entry_price, color='green', linestyle='-', label='Entry')
        axes[idx].axhline(target, color='gold', linestyle='--', label='Target')
        axes[idx].set_title(sym)
        axes[idx].set_xticks([])
        axes[idx].legend(fontsize='small')
        
        report_lines.append(f"### {sym}")
        report_lines.append(f"- **Entry Price**: {entry_price:.2f} (Buy zone: {ltp:.2f} - {entry_price:.2f})")
        report_lines.append(f"- **Best Entry Time**: 9:20 AM – 10:30 AM (Breakout logic)")
        report_lines.append(f"- **Exit Time**: Before 2:45 PM")
        report_lines.append(f"- **Stop Loss**: {sl:.2f}")
        report_lines.append(f"- **Target Range**: {target*0.99:.2f} - {target*1.01:.2f}")
        report_lines.append(f"- **Probability Score**: {r['Prob_Score']:.1f}%")
        reason = f"SoC is {r['SoC']:.2f} indicating strong close near highs. Z-score {r['Z_score']:.2f} confirms momentum outlier. Volume is {r['Vol_Strength']:.1f}x average."
        report_lines.append(f"- **Reason**: {reason}\n")
        
    plt.tight_layout()
    plt.savefig('trade_setup_diagram.png')
    plt.close()
    
    with open('intraday_report.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
        
    print("Analysis complete. Generated charts and report.")

if __name__ == "__main__":
    perform_analysis()
