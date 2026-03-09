import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class ModelArtifacts:
    logistic_model: Optional[LogisticRegression]
    linear_model: Optional[LinearRegression]
    arima_model: Optional[ARIMA]
    feature_columns: list
    logistic_accuracy: Optional[float]
    linear_mae: Optional[float]
    arima_mae: Optional[float]
    probability_next_large_move: Optional[float]
    predictions_df: pd.DataFrame
    notes: list


def _clean_column_name(col: str) -> str:
    return re.sub(r"\s+", " ", col.replace("\n", " ").strip())


def _parse_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _infer_date_from_filename(file_path: str) -> Optional[pd.Timestamp]:
    # Supports names like MW-Pre-Open-Market-09-Mar-2026.csv
    base = os.path.basename(file_path)
    match = re.search(r"(\d{2}-[A-Za-z]{3}-\d{4})", base)
    if not match:
        return None
    return pd.to_datetime(match.group(1), format="%d-%b-%Y", errors="coerce")


def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df.columns = [_clean_column_name(c) for c in df.columns]

    required_ohlcv = {"Date", "Open", "High", "Low", "Close", "Volume"}

    if required_ohlcv.issubset(set(df.columns)):
        working = df.copy()
        working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            working[col] = _parse_number(working[col])
        if "Symbol" not in working.columns:
            working["Symbol"] = "SINGLE_ASSET"
    else:
        # Fallback mapper for market-watch style files.
        col_map = {c.upper(): c for c in df.columns}

        symbol_col = col_map.get("SYMBOL")
        open_col = col_map.get("OPEN") or col_map.get("PREV. CLOSE") or col_map.get("PREV CLOSE")
        close_col = col_map.get("CLOSE") or col_map.get("FINAL") or col_map.get("IEP")
        volume_col = col_map.get("VOLUME") or col_map.get("FINAL QUANTITY")
        date_col = col_map.get("DATE")

        if not (symbol_col and open_col and close_col):
            raise ValueError(
                "Could not map input columns. Expected either standard OHLCV columns "
                "(Date, Open, High, Low, Close, Volume) or market-watch style columns "
                "(SYMBOL, PREV. CLOSE/OPEN, FINAL/IEP)."
            )

        working = pd.DataFrame()
        working["Symbol"] = df[symbol_col].astype(str).str.strip()
        working["Open"] = _parse_number(df[open_col])
        working["Close"] = _parse_number(df[close_col])
        working["Volume"] = _parse_number(df[volume_col]) if volume_col else np.nan

        if date_col:
            working["Date"] = pd.to_datetime(df[date_col], errors="coerce")
        else:
            inferred = _infer_date_from_filename(file_path)
            if inferred is None:
                inferred = pd.Timestamp.today().normalize()
            working["Date"] = inferred

        # If High/Low missing, infer from Open/Close for compatibility.
        working["High"] = np.maximum(working["Open"], working["Close"])
        working["Low"] = np.minimum(working["Open"], working["Close"])

    working = working.dropna(subset=["Date", "Open", "Close"]).copy()
    working = working.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    return working


def calculate_percentage_change(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["pct_change"] = ((result["Close"] - result["Open"]) / result["Open"]) * 100.0
    return result


def filter_large_moves(df: pd.DataFrame, threshold: float = 8.0) -> pd.DataFrame:
    return df[df["pct_change"].abs() >= threshold].copy()


def statistical_analysis(df: pd.DataFrame, large_moves: pd.DataFrame, threshold: float = 8.0) -> Dict[str, float]:
    stats = {
        "mean_return": float(df["pct_change"].mean()),
        "std_deviation": float(df["pct_change"].std(ddof=1)),
        "volatility": float(df["pct_change"].std(ddof=1)),
        "count_large_moves": int(len(large_moves)),
        "frequency_large_moves": float((df["pct_change"].abs() >= threshold).mean()),
    }

    print("\n=== Statistical Analysis ===")
    print(f"Mean return (%): {stats['mean_return']:.4f}")
    print(f"Standard deviation (%): {stats['std_deviation']:.4f}")
    print(f"Volatility (%): {stats['volatility']:.4f}")
    print(f"Large move count (|return| >= {threshold}%): {stats['count_large_moves']}")
    print(f"Large move frequency: {stats['frequency_large_moves']:.4%}")

    if not large_moves.empty:
        distribution = large_moves["pct_change"].describe()
        print("\nDistribution of large moves:")
        print(distribution.to_string())
    else:
        print("\nDistribution of large moves: No observations met the threshold.")

    return stats


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    grouped = feat.groupby("Symbol", group_keys=False)

    feat["lag_1"] = grouped["pct_change"].shift(1)
    feat["lag_2"] = grouped["pct_change"].shift(2)
    feat["lag_3"] = grouped["pct_change"].shift(3)
    feat["lag_5"] = grouped["pct_change"].shift(5)

    feat["ma_5"] = grouped["Close"].transform(lambda x: x.rolling(5).mean())
    feat["ma_10"] = grouped["Close"].transform(lambda x: x.rolling(10).mean())
    feat["ma_20"] = grouped["Close"].transform(lambda x: x.rolling(20).mean())

    feat["volume_change"] = grouped["Volume"].pct_change() * 100.0
    feat["rolling_volatility"] = grouped["pct_change"].transform(lambda x: x.rolling(10).std())

    feat["target_large_move_next_day"] = (
        grouped["pct_change"].shift(-1).abs() >= 8.0
    ).astype(int)
    feat["target_next_day_return"] = grouped["pct_change"].shift(-1)

    return feat


def _train_test_split_time(df: pd.DataFrame, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * train_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def _select_arima_series(df: pd.DataFrame) -> pd.Series:
    # Use the symbol with the longest history to keep ARIMA meaningful.
    symbol_counts = df.groupby("Symbol").size().sort_values(ascending=False)
    top_symbol = symbol_counts.index[0]
    series = df[df["Symbol"] == top_symbol].sort_values("Date")["pct_change"].dropna()
    return series


def train_prediction_model(df_features: pd.DataFrame) -> ModelArtifacts:
    notes = []
    feature_cols = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_5",
        "ma_5",
        "ma_10",
        "ma_20",
        "volume_change",
        "rolling_volatility",
    ]

    model_df = df_features.dropna(subset=feature_cols + ["target_large_move_next_day", "target_next_day_return"]).copy()
    model_df = model_df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    if len(model_df) < 30:
        notes.append("Not enough rows for reliable model training (need at least ~30 after feature engineering).")
        return ModelArtifacts(
            logistic_model=None,
            linear_model=None,
            arima_model=None,
            feature_columns=feature_cols,
            logistic_accuracy=None,
            linear_mae=None,
            arima_mae=None,
            probability_next_large_move=None,
            predictions_df=pd.DataFrame(),
            notes=notes,
        )

    train, test = _train_test_split_time(model_df, train_ratio=0.8)
    if test.empty or train.empty:
        notes.append("Train/test split failed due to insufficient usable rows.")
        return ModelArtifacts(
            logistic_model=None,
            linear_model=None,
            arima_model=None,
            feature_columns=feature_cols,
            logistic_accuracy=None,
            linear_mae=None,
            arima_mae=None,
            probability_next_large_move=None,
            predictions_df=pd.DataFrame(),
            notes=notes,
        )

    X_train = train[feature_cols]
    X_test = test[feature_cols]

    # Logistic Regression: classify if next day is a large move.
    logistic = LogisticRegression(max_iter=2000)
    logistic.fit(X_train, train["target_large_move_next_day"])
    y_pred_cls = logistic.predict(X_test)
    y_pred_prob = logistic.predict_proba(X_test)[:, 1]
    logistic_accuracy = accuracy_score(test["target_large_move_next_day"], y_pred_cls)

    # Linear Regression: predict next-day return (%).
    linear = LinearRegression()
    linear.fit(X_train, train["target_next_day_return"])
    y_pred_reg = linear.predict(X_test)
    linear_mae = mean_absolute_error(test["target_next_day_return"], y_pred_reg)

    # ARIMA: univariate forecast on pct_change of the longest available symbol.
    arima_model = None
    arima_mae = None
    try:
        arima_series = _select_arima_series(model_df)
        if len(arima_series) >= 40:
            split = int(len(arima_series) * 0.8)
            arima_train = arima_series.iloc[:split]
            arima_test = arima_series.iloc[split:]
            arima_model = ARIMA(arima_train, order=(1, 0, 1)).fit()
            arima_forecast = arima_model.forecast(steps=len(arima_test))
            arima_mae = float(mean_absolute_error(arima_test, arima_forecast))
        else:
            notes.append("ARIMA skipped: not enough univariate history (need ~40 points).")
    except Exception as err:
        notes.append(f"ARIMA failed: {err}")

    probability_next = float(logistic.predict_proba(model_df[feature_cols].tail(1))[:, 1][0])

    predictions_df = test[["Date", "Symbol", "target_large_move_next_day", "target_next_day_return"]].copy()
    predictions_df["pred_large_move"] = y_pred_cls
    predictions_df["pred_large_move_prob"] = y_pred_prob
    predictions_df["pred_next_day_return"] = y_pred_reg

    return ModelArtifacts(
        logistic_model=logistic,
        linear_model=linear,
        arima_model=arima_model,
        feature_columns=feature_cols,
        logistic_accuracy=float(logistic_accuracy),
        linear_mae=float(linear_mae),
        arima_mae=arima_mae,
        probability_next_large_move=probability_next,
        predictions_df=predictions_df,
        notes=notes,
    )


def plot_results(
    df: pd.DataFrame,
    large_moves: pd.DataFrame,
    model_artifacts: ModelArtifacts,
    output_dir: str,
    threshold: float = 8.0,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Use one representative symbol for line charts when multiple symbols exist.
    rep_symbol = df.groupby("Symbol").size().sort_values(ascending=False).index[0]
    rep = df[df["Symbol"] == rep_symbol].sort_values("Date").copy()
    rep_large = rep[rep["pct_change"].abs() >= threshold]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1) Price trend with large-move markers.
    axes[0, 0].plot(rep["Date"], rep["Close"], label=f"Close ({rep_symbol})", color="steelblue")
    axes[0, 0].scatter(rep_large["Date"], rep_large["Close"], color="crimson", label=f"|Move| >= {threshold}%", zorder=3)
    axes[0, 0].set_title("Stock Price Trend with Large Moves")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Price")
    axes[0, 0].legend()

    # 2) Histogram of percentage changes.
    sns.histplot(df["pct_change"].dropna(), bins=40, kde=True, ax=axes[0, 1], color="teal")
    axes[0, 1].axvline(threshold, color="red", linestyle="--", label=f"+{threshold}%")
    axes[0, 1].axvline(-threshold, color="red", linestyle="--", label=f"-{threshold}%")
    axes[0, 1].set_title("Distribution of Daily Percentage Changes")
    axes[0, 1].set_xlabel("pct_change (%)")
    axes[0, 1].legend()

    # 3) Rolling volatility.
    if "rolling_volatility" in rep.columns:
        axes[1, 0].plot(rep["Date"], rep["rolling_volatility"], color="darkorange")
    axes[1, 0].set_title("Rolling Volatility (10-day std)")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].set_ylabel("Volatility")

    # 4) Model prediction results.
    if not model_artifacts.predictions_df.empty:
        pred = model_artifacts.predictions_df.sort_values("Date")
        axes[1, 1].plot(pred["Date"], pred["target_large_move_next_day"], label="Actual Large Move", color="black")
        axes[1, 1].plot(pred["Date"], pred["pred_large_move_prob"], label="Predicted Probability", color="purple")
        axes[1, 1].set_title("Model Prediction Results")
        axes[1, 1].set_xlabel("Date")
        axes[1, 1].set_ylabel("Actual / Probability")
        axes[1, 1].legend()
    else:
        axes[1, 1].text(0.5, 0.5, "Model predictions unavailable\n(insufficient historical data)", ha="center", va="center")
        axes[1, 1].set_title("Model Prediction Results")
        axes[1, 1].set_axis_off()

    fig.tight_layout()
    output_path = os.path.join(output_dir, "stock_analysis_plots.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    # Save separate signal plot required by the prompt.
    plt.figure(figsize=(12, 5))
    plt.plot(rep["Date"], rep["Close"], label="Actual Price", color="navy")
    plt.scatter(rep_large["Date"], rep_large["Close"], label="Large Move Signal", color="red", zorder=3)
    plt.title("Actual Price with >8% Move Signals")
    plt.xlabel("Date")
    plt.ylabel("Close")
    plt.legend()
    plt.tight_layout()
    signal_path = os.path.join(output_dir, "price_with_large_move_signals.png")
    plt.savefig(signal_path, dpi=150)
    plt.close()

    print(f"\nSaved plots to: {output_path} and {signal_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze stock data and detect large daily moves (|pct_change| >= 8%).")
    parser.add_argument(
        "--file",
        default="MW-Pre-Open-Market-09-Mar-2026.csv",
        help="Path to CSV file containing stock data.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=8.0,
        help="Absolute percentage move threshold.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory where charts and result files are stored.",
    )
    args = parser.parse_args()

    df = load_data(args.file)
    df = calculate_percentage_change(df)

    large_moves = filter_large_moves(df, threshold=args.threshold)
    stats = statistical_analysis(df, large_moves, threshold=args.threshold)

    featured = feature_engineering(df)
    model_artifacts = train_prediction_model(featured)

    print("\n=== Large Move Dates (|pct_change| >= threshold) ===")
    if large_moves.empty:
        print("No large moves found.")
    else:
        cols_to_show = ["Date", "Symbol", "Open", "Close", "pct_change"]
        print(large_moves[cols_to_show].sort_values(["Date", "Symbol"]).to_string(index=False))

    print("\n=== Model Output ===")
    if model_artifacts.logistic_accuracy is not None:
        print(f"Logistic Regression Accuracy: {model_artifacts.logistic_accuracy:.4f}")
        print(f"Linear Regression MAE (next-day return): {model_artifacts.linear_mae:.4f}")
        if model_artifacts.arima_mae is not None:
            print(f"ARIMA MAE: {model_artifacts.arima_mae:.4f}")
        print(
            "Probability of next-day large move (>8%): "
            f"{model_artifacts.probability_next_large_move:.4%}"
        )
    else:
        print("Prediction models were not trained.")
        for note in model_artifacts.notes:
            print(f"- {note}")

    # Persist outputs for review in VS Code.
    os.makedirs(args.output_dir, exist_ok=True)
    df.to_csv(os.path.join(args.output_dir, "processed_data.csv"), index=False)
    large_moves.to_csv(os.path.join(args.output_dir, "large_moves.csv"), index=False)
    if not model_artifacts.predictions_df.empty:
        model_artifacts.predictions_df.to_csv(os.path.join(args.output_dir, "model_predictions.csv"), index=False)

    with open(os.path.join(args.output_dir, "summary_stats.txt"), "w", encoding="utf-8") as f:
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")
        if model_artifacts.logistic_accuracy is not None:
            f.write(f"logistic_accuracy: {model_artifacts.logistic_accuracy}\n")
            f.write(f"linear_mae: {model_artifacts.linear_mae}\n")
            f.write(f"arima_mae: {model_artifacts.arima_mae}\n")
            f.write(f"probability_next_large_move: {model_artifacts.probability_next_large_move}\n")
        else:
            for note in model_artifacts.notes:
                f.write(f"note: {note}\n")

    plot_results(featured, large_moves, model_artifacts, output_dir=args.output_dir, threshold=args.threshold)
    print(f"\nAnalysis complete. Output files are available in: {args.output_dir}")


if __name__ == "__main__":
    main()
