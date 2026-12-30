import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.title("📈 Stock Price Analysis & Prediction App")

# SIDEBAR USER INPUTS
st.sidebar.header("User Input Options")

raw_ticker = st.sidebar.text_input("Enter Stock Ticker", value="AAPL").strip().upper()
exchange = st.sidebar.selectbox(
    "Exchange Suffix (for non-US tickers)",
    ["Auto / US", "NSE (.NS)", "BSE (.BO)"]
)

suffix_map = {"Auto / US": "", "NSE (.NS)": ".NS", "BSE (.BO)": ".BO"}
ticker = raw_ticker if "." in raw_ticker else f"{raw_ticker}{suffix_map[exchange]}"

st.sidebar.subheader("Quick Time Range")
preset = st.sidebar.selectbox(
    "Select Time Period",
    ["Custom Range", "1 Month", "3 Months", "6 Months", "1 Year", "5 Years", "10 Years"]
)

today = datetime.today()

if preset == "Custom Range":
    start = st.sidebar.date_input("Start Date", pd.to_datetime("2010-01-01"))
    end = st.sidebar.date_input("End Date", today)
elif preset == "1 Month":
    start, end = today - timedelta(days=30), today
elif preset == "3 Months":
    start, end = today - timedelta(days=90), today
elif preset == "6 Months":
    start, end = today - timedelta(days=182), today
elif preset == "1 Year":
    start, end = today - timedelta(days=365), today
elif preset == "5 Years":
    start, end = today - timedelta(days=5 * 365), today
else:
    start, end = today - timedelta(days=10 * 365), today

# LOAD DATA
st.subheader(f"📥 Downloading Data for: {ticker}")

df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
if df.empty:
    st.error("⚠️ No data found. Try a different ticker or add an exchange suffix like .NS or .BO.")
    st.stop()

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df.reset_index()
df = df.ffill().bfill().dropna()

# Fetch currency information safely
stock_currency = "USD"
try:
    info = yf.Ticker(ticker).info or {}
    stock_currency = info.get("currency") or ("INR" if ticker.endswith((".NS", ".BO")) else "USD")
except Exception:
    stock_currency = "INR" if ticker.endswith((".NS", ".BO")) else "USD"

currency_symbols = {
    "USD": "$",
    "INR": "₹",
    "EUR": "€",
    "JPY": "¥",
    "GBP": "£",
    "AUD": "A$",
    "CAD": "C$",
    "CHF": "CHF",
    "CNY": "¥",
    "SGD": "S$",
    "HKD": "HK$"
}
currency_symbol = currency_symbols.get(stock_currency, stock_currency)
st.write(f"**Detected Currency:** {stock_currency} ({currency_symbol})")

df_display = df.copy()
df_display.rename(columns={
    "Open": f"Open ({currency_symbol})",
    "High": f"High ({currency_symbol})",
    "Low": f"Low ({currency_symbol})",
    "Close": f"Close ({currency_symbol})"
}, inplace=True)

st.write("Data")
st.dataframe(df_display)

# PLOT 1 – DYNAMIC PRICE SELECTION
st.subheader("📌 Price Chart")
price_option = st.selectbox("Select price type to plot:", ["Close", "Open", "High", "Low"])

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df["Date"], df[price_option])
ax.set_xlabel("Date")
ax.set_ylabel(f"{price_option} Price")
ax.set_title(f"{ticker} — {price_option} Price Over Time")
st.pyplot(fig)
plt.close(fig)

# PLOT 2 – MOVING AVERAGES
st.subheader("📌 Moving Averages (100-day & 200-day)")
ma100 = df["Close"].rolling(100).mean()
ma200 = df["Close"].rolling(200).mean()

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df["Date"], df["Close"], label="Close")
ax.plot(df["Date"], ma100, "r", label="100-Day MA")
ax.plot(df["Date"], ma200, "g", label="200-Day MA")
ax.legend()
ax.set_title(f"{ticker} — Moving Averages")
st.pyplot(fig)
plt.close(fig)

# PREDICTION MODEL
st.subheader("📌 Linear Regression Model Prediction")

x = df[["Open"]]
y = df["Close"]

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = np.asarray(model.predict(X_test)).reshape(-1)

st.write("### 🔹 Sample Predictions")
st.write(pd.DataFrame({
    "Actual": np.asarray(y_test).reshape(-1),
    "Predicted": y_pred
}).head())

# PLOT 3 – ACTUAL VS PREDICTED
st.subheader("📌 Actual vs Predicted Close Prices (Last 20%)")
test_indices = df.index[len(X_train):]

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(test_indices, np.asarray(y_test).reshape(-1), color="green", label="Actual Close Price")
ax.plot(test_indices, y_pred, color="red", linestyle="--", label="Prediction")
ax.set_xlabel("Index")
ax.set_ylabel("Close Price")
ax.set_title(f"Actual vs Predicted — {ticker}")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.5)
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(test_indices[:100], np.asarray(y_test).reshape(-1)[:100], color="green", label="Actual Close Price")
ax.plot(test_indices[:100], y_pred[:100], color="red", linestyle="--", label="Prediction")
ax.set_xlabel("Index")
ax.set_ylabel("Close Price")
ax.set_title(f"Actual vs Predicted — {ticker} First 100 days")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.5)
st.pyplot(fig)
plt.close(fig)

# NEXT N DAYS PREDICTION
horizon_label = st.selectbox(
    "Select No. of days to predict",
    ["10 days", "6 months", "1 year", "10 years"]
)

horizon_days = {
    "10 days": 10,
    "6 months": 180,
    "1 year": 365,
    "10 years": 3650
}[horizon_label]

st.subheader(f"📌 Next {horizon_label} Predicted Close Prices")

last_open = df["Open"].iloc[-1]
current_open = float(np.asarray(last_open).reshape(-1)[0])

future_predictions = []
last_date = pd.to_datetime(df["Date"].iloc[-1])
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)

for _ in range(horizon_days):
    pred_arr = np.asarray(model.predict([[current_open]])).reshape(-1)
    next_close = float(pred_arr[0])
    future_predictions.append(next_close)
    current_open = next_close

future_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Close": future_predictions
})

st.write(future_df)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(future_df["Date"], future_df["Predicted Close"], marker="o")
ax.set_title(f"Next {horizon_label} Predicted Close Prices")
ax.set_xlabel("Date")
ax.set_ylabel("Predicted Price")
ax.grid(True, linestyle="--", alpha=0.5)
st.pyplot(fig)
plt.close(fig)

st.success("✔ All plots generated successfully!")
