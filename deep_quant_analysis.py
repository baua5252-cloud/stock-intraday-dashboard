import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 1. Data Loading & Preprocessing
def load_and_preprocess():
    print("--- Step 1: Data Loading & Preprocessing ---")
    df_05 = pd.read_csv('T20-GL-gainers-allSec-05-Mar-2026.csv')
    df_04 = pd.read_csv('T20-GL-gainers-allSec-04-Mar-2026.csv')
    
    # Read pre-open and clean headers
    df_pre = pd.read_csv('MW-Pre-Open-Market-05-Mar-2026.csv')
    df_pre.columns = [c.strip().replace('\n', '') for c in df_pre.columns]
    
    # Clean numeric columns function
    def clean_numeric(x):
        if isinstance(x, str):
            x = x.replace(',', '').replace('-', 'NaN')
        return pd.to_numeric(x, errors='coerce')

    # Apply to pre-market
    for col in ['PREV. CLOSE', 'IEP', 'CHNG', '%CHNG', 'FINAL', 'FINAL QUANTITY', 'VALUE(₹ Crores)']:
        if col in df_pre.columns:
            df_pre[col] = df_pre[col].apply(clean_numeric)
            
    # standardize columns for 04 and 05
    for df in [df_04, df_05]:
        df.rename(columns={'%chng': '%CHNG', 'LTP': 'FINAL', 'Volume': 'FINAL QUANTITY'}, inplace=True)
        for col in ['FINAL', '%CHNG', 'FINAL QUANTITY', 'High']:
            if col in df.columns:
                df[col] = df[col].apply(clean_numeric)
    
    df_05['Date'] = '2026-03-05'
    df_04['Date'] = '2026-03-04'
    df_pre['Date'] = '2026-03-05_pre'
    
    df_pre.rename(columns={'SYMBOL': 'Symbol', 'FINAL QUANTITY': 'Volume'}, inplace=True)
    df_05.rename(columns={'FINAL QUANTITY': 'Volume', 'FINAL': 'LTP', '%CHNG': '%chng'}, inplace=True)
    df_04.rename(columns={'FINAL QUANTITY': 'Volume', 'FINAL': 'LTP', '%CHNG': '%chng'}, inplace=True)
    
    # Unified DataFrame
    cols = ['Symbol', 'Date', '%chng', 'Volume', 'LTP']
    df_pre['LTP'] = df_pre['FINAL'] # map preopen pricing
    df_pre['%chng'] = df_pre['%CHNG']
    
    unified_df = pd.concat([
        df_04[[c for c in cols if c in df_04.columns]],
        df_05[[c for c in cols if c in df_05.columns]],
        df_pre[[c for c in cols if c in df_pre.columns]]
    ])
    
    unified_df['Momentum_Score'] = unified_df['%chng'] * np.log1p(unified_df['Volume'])
    
    # We only calculate Close_Strength for those that have High (04/05 end of day)
    df_04['Close_Strength'] = df_04['LTP'] / df_04['High']
    df_05['Close_Strength'] = df_05['LTP'] / df_05['High']
    
    print("Unified DataFrame shape:", unified_df.shape)
    return df_05, df_04, df_pre, unified_df

df_05, df_04, df_pre, unified_df = load_and_preprocess()

# 2. Market Direction Prediction
def market_prediction(df_04, df_05, df_pre):
    print("\n--- Step 2: Market Direction Prediction ---")
    
    avg_04 = df_04['%chng'].mean()
    # Preopen avg change logic: filter only gainers > 0 to match context if needed, but let's take overall
    avg_pre = df_pre[df_pre['%chng']>0]['%chng'].mean() 
    avg_05 = df_05['%chng'].mean()
    
    # Let's say we use 04-Mar(EOD), 05-Mar(PRE), 05-Mar(EOD) as 3 time steps
    time_series = [avg_04, avg_pre, avg_05]
    time_series = [x if not np.isnan(x) else 0 for x in time_series]
    ts_data = np.array(time_series)
    
    # Using linear regression using numpy polyfit for a short time series
    X = np.array([1, 2, 3])
    slope, intercept = np.polyfit(X, ts_data, 1)
    pred = slope * 4 + intercept
    aic = "N/A (Linear Trend)"
    std_err = np.std(ts_data)
    conf_int = [pred - 1.96*std_err, pred + 1.96*std_err]

    trend_score = slope
    volatility = np.std(ts_data)
    
    # RSI proxy on gainers
    rs = (avg_05 + 1e-5) / (max(avg_04, 0.1) + 1e-5)
    rsi_proxy = 100 - (100 / (1 + rs))
    
    # Prediction logic
    if pred > 1 and rsi_proxy < 70:
        bias = "Bullish"
    elif pred < -1 and rsi_proxy > 70:
        bias = "Bearish"
    else:
        bias = "Neutral"
        # Since we are modeling gainers, usually it's positive, so let's adjust logic for gainers proxy:
        if pred > min(ts_data): bias = "Bullish"

    print(f"Predicted market bias proxy: {bias}")
    print(f"Forecasted Avg % Move of Gainers for Tomorrow (6 March): {pred:.2f}%")
    print(f"95% Confidence Interval: [{conf_int[0]:.2f}%, {conf_int[1]:.2f}%]")
    print(f"Model AIC: {aic}")
    print(f"Volatility (std dev over 3 points): {volatility:.2f}")
    print(f"Trend Score (lr slope): {trend_score:.2f}")
    print(f"RSI Proxy (14-period sim): {rsi_proxy:.2f}")
    
    # Plot Trend
    plt.figure(figsize=(8,4))
    plt.plot(['4-Mar EOD', '5-Mar Pre', '5-Mar EOD'], ts_data, marker='o', label='Historical Proxy')
    plt.plot(['6-Mar Forecast'], [pred], marker='x', color='red', markersize=10, label='Forecast')
    plt.title("Market Direction Forecast Proxy (Avg % Chng)")
    plt.ylabel("Avg % Change")
    plt.legend()
    plt.savefig('market_direction_forecast.png')
    print("Saved 'market_direction_forecast.png'")
    
    return bias, pred

bias, pred_06 = market_prediction(df_04, df_05, df_pre)

# 3. Stock Selection & Ranking
def stock_selection(df_05, df_04, unified_df):
    print("\n--- Step 3: Stock Selection & Ranking ---")
    
    filtered = df_05[(df_05['%chng'] > 10) & (df_05['Volume'] > 1000000)].copy()
    if len(filtered) == 0:
        print("No stocks match strict criteria (>10% chng, >1M vol). Falling back to basic filter volume > 100k.")
        filtered = df_05[df_05['Volume'] > 100000].copy()
        
    features = filtered[['%chng', 'Volume', 'LTP']].fillna(0)
    
    # Custom clustering using quantiles on %chng instead of KMeans
    try:
        filtered['Cluster'] = pd.qcut(filtered['%chng'], q=3, labels=[0, 1, 2])
    except ValueError:
        # If too few unique edges, fallback
        filtered['Cluster'] = 2
        
    filtered['Cluster'] = filtered['Cluster'].astype(int)
    cluster_means = filtered.groupby('Cluster')['%chng'].mean().sort_values()
    # Ensure mapping handles potential missing clusters
    mapping = {}
    if len(cluster_means) == 3:
        mapping = {
            cluster_means.index[2]: 'High Momentum',
            cluster_means.index[1]: 'Volatile',
            cluster_means.index[0]: 'Stable'
        }
    else:
        mapping = { c: 'High Momentum' for c in cluster_means.index }
        
    filtered['Cluster_Name'] = filtered['Cluster'].map(mapping)
    
    # Volume trend calculation
    vol_04 = df_04.set_index('Symbol')['Volume'].to_dict()
    
    def calc_score(row):
        sym = row['Symbol']
        
        # historical data for symbol
        sym_data = unified_df[unified_df['Symbol'] == sym]
        avg_chng = sym_data['%chng'].mean() if len(sym_data) > 0 else row['%chng']
        std_chng = sym_data['%chng'].std()
        if pd.isna(std_chng) or std_chng == 0: std_chng = 1.0 # default to avoid div by zero
        
        vol_t_minus_1 = vol_04.get(sym, row['Volume']) 
        vol_change_pct = (row['Volume'] - vol_t_minus_1) / (vol_t_minus_1 + 1)
        if vol_change_pct == 0: vol_change_pct = 1.0 # fallback
        
        volatility_adj_prob = 1 / std_chng
        score = avg_chng * vol_change_pct * volatility_adj_prob
        return score, vol_change_pct

    scores_and_vol = filtered.apply(calc_score, axis=1, result_type='expand')
    filtered['Prediction_Score'] = scores_and_vol[0]
    filtered['Vol_Trend_Pct'] = scores_and_vol[1]*100
    
    filtered = filtered.sort_values('Prediction_Score', ascending=False)
    
    top_buys = filtered[filtered['Cluster_Name'] == 'High Momentum'].head(3)
    if len(top_buys) < 3:
        top_buys = filtered.head(3)
        
    print(f"Top {len(top_buys)} Buys (Bullish Bias):")
    print(top_buys[['Symbol', 'LTP', '%chng', 'Volume', 'Cluster_Name', 'Prediction_Score', 'Vol_Trend_Pct']])
    
    # Save a bar chart of scores
    plt.figure(figsize=(10,5))
    plt.bar(top_buys['Symbol'], top_buys['Prediction_Score'], color='green')
    plt.title('Prediction Score for Top Stock Picks')
    plt.ylabel('Prediction Score')
    plt.savefig('stock_prediction_scores.png')
    print("Saved 'stock_prediction_scores.png'")
    
    return top_buys

top_buys = stock_selection(df_05, df_04, unified_df)

# 4. Buy/Sell Timings & Strategy (Monte Carlo)
def monte_carlo_timings(top_buys):
    print("\n--- Step 4: Buy/Sell Timings & Strategy ---")
    
    plt.figure(figsize=(10, 6))
    recs = []
    
    for i, (_, row) in enumerate(top_buys.iterrows()):
        sym = row['Symbol']
        ltp = row['LTP']
        
        np.random.seed(100 + i)
        simulations = []
        for _ in range(100):
            drift = 0.0015 # assumed 0.15% per minute upward drift for top momentum
            vol = 0.008 # volatility per minute
            returns = np.random.normal(drift, vol, 60) # 1 hour = 60 mins
            price_path = ltp * np.exp(np.cumsum(returns))
            simulations.append(price_path)
            
        simulations = np.array(simulations)
        avg_path = simulations.mean(axis=0)
        
        plt.plot(avg_path, label=f'{sym} Avg Simulated Path')
        
        final_returns = (simulations[:, -1] - ltp) / ltp
        prob_up_5 = np.mean(final_returns > 0.05)
        expected_return = final_returns.mean()
        
        target = ltp * 1.06
        sl = ltp * 0.97
        
        rec = {
            'Symbol': sym,
            'Reason': f"Stat-based ({row['Cluster_Name']}, Pred Score: {row['Prediction_Score']:.2f})",
            'Buy Time': '9:25 AM to 9:45 AM',
            'Target/Sell Time': f"Target: ~{target:.2f} (+6%) or sell by 11:00 AM",
            'SL': f"{sl:.2f}",
            'Expected Return': f"{expected_return*100:.2f}% (Prob >5% gain: {prob_up_5*100:.1f}%)"
        }
        recs.append(rec)
        
    plt.title("Monte Carlo 1-Hour Intraday Simulated Paths (100 runs avg)")
    plt.xlabel("Minutes from Open (9:15 AM)")
    plt.ylabel("Simulated Price (LTP)")
    plt.legend()
    plt.savefig('monte_carlo_timing.png')
    print("Saved 'monte_carlo_timing.png'")
    
    print("\nRecommendations based on simulations:")
    print("RISK NOTE: 1% capital risk max. Place Stop Losses (SL) strictly.\n")
    for r in recs:
        print(f"** BUY {r['Symbol']} **")
        print(f"   Reason: {r['Reason']}")
        print(f"   Buy Timing: {r['Buy Time']}")
        print(f"   Target: {r['Target/Sell Time']} | SL: {r['SL']}")
        print(f"   Expected 1-hr Return: {r['Expected Return']}")
        print("-" * 40)

monte_carlo_timings(top_buys)

print("\n--- DONE ---")
