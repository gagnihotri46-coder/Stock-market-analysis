
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Stock Market Analysis",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Market Analysis Using Machine Learning")
st.caption("Historical analysis • Technical indicators • ML prediction")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# ---------------- SIDEBAR ----------------
st.sidebar.header("Stock Settings")

market = st.sidebar.selectbox(
    "Select Market",
    ["Indian Stock Market (NSE)", "US Stock Market"]
)

if market == "Indian Stock Market (NSE)":
    company = st.sidebar.selectbox(
        "Select Company",
        ["Reliance", "TCS", "Infosys", "HDFC Bank", "ICICI Bank"]
    )

    symbols = {
        "Reliance": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "Infosys": "INFY.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS"
    }
else:
    company = st.sidebar.selectbox(
        "Select Company",
        ["Apple", "Microsoft", "Tesla", "Amazon", "Google"]
    )

    symbols = {
        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "Tesla": "TSLA",
        "Amazon": "AMZN",
        "Google": "GOOGL"
    }

ticker = symbols[company]

period = st.sidebar.selectbox(
    "Historical Data Period",
    ["1y", "2y", "5y", "10y"],
    index=1
)

st.sidebar.info("Daily historical prices are used for analysis.")

# ---------------- DOWNLOAD DATA ----------------
@st.cache_data(ttl=3600)
def load_stock_data(symbol, selected_period):
    data = yf.Ticker(symbol).history(
        period=selected_period,
        interval="1d",
        auto_adjust=True
    )

    if data.empty:
        raise ValueError(
            "No stock data returned. Check the ticker or internet connection."
        )

    data = data[["Open", "High", "Low", "Close", "Volume"]].copy()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    return data


with st.spinner("Downloading historical stock data..."):
    try:
        data = load_stock_data(ticker, period)
    except Exception as error:
        st.error(f"Data download failed: {error}")
        st.stop()

if len(data) < 100:
    st.error("Not enough historical data. Select a longer period.")
    st.stop()


def add_technical_indicators(data):
    data = data.copy()

    # Relative Strength Index (RSI)
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    # Moving Average Convergence Divergence (MACD)
    ema_12 = data["Close"].ewm(
        span=12, adjust=False
    ).mean()

    ema_26 = data["Close"].ewm(
        span=26, adjust=False
    ).mean()

    data["MACD"] = ema_12 - ema_26

    data["MACD_Signal"] = data["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    return data


# ---------------- TECHNICAL INDICATORS ----------------
def add_technical_indicators(data):
    data = data.copy()

    # Relative Strength Index (RSI)
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = data["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema_26 = data["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    data["MACD"] = ema_12 - ema_26

    data["MACD_Signal"] = data["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    data["MACD_Histogram"] = (
        data["MACD"] - data["MACD_Signal"]
    )

    return data


# ---------------- FEATURE ENGINEERING ----------------
data = add_technical_indicators(data)

def create_features(df):
    features = pd.DataFrame(index=df.index)

    close = df["Close"]

    features["Close"] = close
    features["Daily_Return"] = close.pct_change()

    features["SMA_5"] = close.rolling(5).mean()
    features["SMA_10"] = close.rolling(10).mean()
    features["SMA_20"] = close.rolling(20).mean()
    features["SMA_50"] = close.rolling(50).mean()

    features["Volatility_10"] = (
        close.pct_change().rolling(10).std()
    )

    features["Volume"] = df["Volume"]

    features["High_Low_Range"] = (
        (df["High"] - df["Low"])
        / close.replace(0, np.nan)
    )

    # New technical indicator features
    features["RSI"] = df["RSI"]
    features["MACD"] = df["MACD"]
    features["MACD_Signal"] = df["MACD_Signal"]
    features["MACD_Histogram"] = df["MACD_Histogram"]

    # Next trading session closing price
    features["Target"] = close.shift(-1)

    return features.replace([np.inf, -np.inf], np.nan)


    # Target: next trading session's closing price
    features["Target"] = close.shift(-1)

    return features.replace([np.inf, -np.inf], np.nan)


all_features = create_features(data)


feature_columns = [
    "Close",
    "Daily_Return",
    "SMA_5",
    "SMA_10",
    "SMA_20",
    "SMA_50",
    "Volatility_10",
    "Volume",
    "High_Low_Range",
    "RSI",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram"
]

training_data = all_features.dropna().copy()

if len(training_data) < 100:
    st.error("Not enough usable data after feature engineering.")
    st.stop()

X = training_data[feature_columns]
y = training_data["Target"]

# ---------------- CHRONOLOGICAL TRAIN/TEST SPLIT ----------------
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# ---------------- TRAIN MACHINE LEARNING MODEL ----------------
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


with st.spinner("Training Random Forest model..."):
    model = train_model(X_train, y_train)

# Test-set evaluation
test_predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, test_predictions)
rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
r2 = r2_score(y_test, test_predictions)

# Save trained model and feature schema
joblib.dump(
    {
        "model": model,
        "features": feature_columns,
        "ticker": ticker
    },
    MODEL_DIR / f"{ticker.replace('.', '_')}_model.pkl"
)

# ---------------- PREDICT NEXT SESSION ----------------
latest_features = all_features[feature_columns].dropna().iloc[[-1]]
predicted_close = float(model.predict(latest_features)[0])
last_close = float(data["Close"].iloc[-1])

change = predicted_close - last_close
change_percent = (change / last_close * 100) if last_close else 0

# ---------------- KEY METRICS ----------------
st.subheader(f"{company} ({ticker})")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Latest Closing Price",
    f"{last_close:,.2f}"
)

m2.metric(
    "Next Session Estimate",
    f"{predicted_close:,.2f}",
    f"{change_percent:+.2f}% estimated"
)

m3.metric("Test MAE", f"{mae:,.2f}")
m4.metric("Test RMSE", f"{rmse:,.2f}")

# ---------------- PRICE CHART ----------------
st.subheader("Historical Stock Price")

chart = go.Figure()

chart.add_trace(go.Scatter(
    x=data.index,
    y=data["Close"],
    name="Closing Price",
    mode="lines"
))

chart.add_trace(go.Scatter(
    x=data.index,
    y=data["Close"].rolling(20).mean(),
    name="20-Day Moving Average",
    mode="lines"
))

chart.update_layout(
    xaxis_title="Date",
    yaxis_title="Price",
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(chart, use_container_width=True)

# ---------------- DAILY RETURNS ----------------
st.subheader("Daily Returns")

returns = data["Close"].pct_change() * 100

return_chart = go.Figure()
return_chart.add_trace(go.Bar(
    x=data.index,
    y=returns,
    name="Daily Return (%)"
))

return_chart.update_layout(
    xaxis_title="Date",
    yaxis_title="Return (%)",
    template="plotly_white"
)

st.plotly_chart(return_chart, use_container_width=True)


# ---------------- RSI CHART ----------------
st.subheader("RSI - Relative Strength Index")

rsi_chart = go.Figure()

rsi_chart.add_trace(go.Scatter(
    x=data.index,
    y=data["RSI"],
    name="RSI",
    mode="lines"
))

rsi_chart.add_hline(
    y=70,
    line_dash="dash",
    annotation_text="Upper reference (70)"
)

rsi_chart.add_hline(
    y=30,
    line_dash="dash",
    annotation_text="Lower reference (30)"
)

rsi_chart.update_layout(
    xaxis_title="Date",
    yaxis_title="RSI",
    yaxis_range=[0, 100],
    template="plotly_white"
)

st.plotly_chart(rsi_chart, use_container_width=True)

# ---------------- MACD CHART ----------------
st.subheader("MACD - Trend Momentum")

macd_chart = go.Figure()

macd_chart.add_trace(go.Scatter(
    x=data.index,
    y=data["MACD"],
    name="MACD",
    mode="lines"
))

macd_chart.add_trace(go.Scatter(
    x=data.index,
    y=data["MACD_Signal"],
    name="Signal Line",
    mode="lines"
))

macd_chart.add_trace(go.Bar(
    x=data.index,
    y=data["MACD_Histogram"],
    name="Histogram"
))

macd_chart.update_layout(
    xaxis_title="Date",
    yaxis_title="MACD",
    template="plotly_white",
    hovermode="x unified"
)

st.plotly_chart(macd_chart, use_container_width=True)


# ---------------- ACTUAL VS PREDICTED ----------------
st.subheader("Model Evaluation: Actual vs Predicted")

comparison = pd.DataFrame({
    "Actual Close": y_test,
    "Predicted Close": test_predictions
})

comparison_chart = go.Figure()

comparison_chart.add_trace(go.Scatter(
    x=comparison.index,
    y=comparison["Actual Close"],
    name="Actual"
))

comparison_chart.add_trace(go.Scatter(
    x=comparison.index,
    y=comparison["Predicted Close"],
    name="Predicted"
))

comparison_chart.update_layout(
    xaxis_title="Date",
    yaxis_title="Price",
    template="plotly_white",
    hovermode="x unified"
)

st.plotly_chart(comparison_chart, use_container_width=True)

# ---------------- MODEL DETAILS ----------------
with st.expander("View Model Evaluation Details"):
    st.write(f"Training rows: {len(X_train)}")
    st.write(f"Testing rows: {len(X_test)}")
    st.write(f"R² score: {r2:.4f}")
    st.write("Mean Absolute Error (MAE):", round(mae, 4))
    st.write("Root Mean Squared Error (RMSE):", round(rmse, 4))

    importance = pd.Series(
        model.feature_importances_,
        index=feature_columns
    ).sort_values(ascending=True)

    st.subheader("Feature Importance")
    st.bar_chart(importance)

# ---------------- DATA TABLE ----------------
with st.expander("View Historical Data"):
    st.dataframe(data.sort_index(ascending=False), use_container_width=True)

    csv = data.to_csv().encode("utf-8")
    st.download_button(
        "Download Historical Data CSV",
        data=csv,
        file_name=f"{ticker}_historical_data.csv",
        mime="text/csv"
    )

st.caption(
    "Educational project only. Predictions are estimates, "
    "not guaranteed prices or investment advice."
)
