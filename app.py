
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# PAGE CONFIG
st.set_page_config(page_title="ATM Intelligence", page_icon="🏦", layout="wide")

# THEME
st.markdown("""
<style>
.stApp {
    background: #101C2C;
    color: #EAF2F8;
}

[data-testid="stSidebar"] {
    background: #172B40;
}

.block-container {
    padding: 1.5rem 2.5rem;
    max-width: 100%;
}

h1, h2, h3 {
    color: #F1F5F9 !important;
}

[data-testid="stMetric"] {
    background: #1D3045;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #314A60;
}

[data-testid="stMetricLabel"] {
    color: #A9BDCF !important;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF !important;
}

/* DOWNLOAD BUTTON */
.stDownloadButton button {
    background-color: #0F766E !important;
    color: white !important;
    border: 1px solid #2DD4BF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stDownloadButton button:hover {
    background-color: #115E59 !important;
    color: white !important;
}

/* TABLE BORDER */
[data-testid="stDataFrame"] {
    border: 1px solid #314A60;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# LOAD DATA
@st.cache_data
def load_data():
    df = pd.read_csv("atm_cash_demand_india_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.groupby("Date")["Withdrawal_Amount_INR"].sum().sort_index()

history = load_data()

if len(history) < 100:
    st.error("Insufficient historical data.")
    st.stop()

# FEATURES
X = pd.DataFrame(index=history.index)

X["7_Day_MA"] = history.shift(1).rolling(7).mean()
X["Month"] = history.index.month
X["Day"] = history.index.day
X["Day_of_Week"] = history.index.dayofweek
X["Year"] = history.index.year
X["Quarter"] = history.index.quarter
X["Lag_1"] = history.shift(1)
X["Lag_7"] = history.shift(7)
X["Lag_30"] = history.shift(30)

data = X.join(history.rename("Target")).dropna()
X, y = data.drop(columns="Target"), data["Target"]

# MODEL TRAINING
split = int(len(data) * 0.8)

model = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    random_state=42
)

model.fit(X.iloc[:split], y.iloc[:split])

actual = y.iloc[split:]
predicted = model.predict(X.iloc[split:])

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

mape = np.mean(
    np.abs((actual - predicted) / actual.replace(0, np.nan))
) * 100

# FINAL MODEL
model.fit(X, y)

# FORECAST
st.sidebar.title("ATM Intelligence")
days = st.sidebar.slider("Forecast Days", 1, 30, 7)

future = history.copy()
results = []

for _ in range(days):
    date = future.index[-1] + pd.Timedelta(days=1)

    row = pd.DataFrame([{
        "7_Day_MA": future.iloc[-7:].mean(),
        "Month": date.month,
        "Day": date.day,
        "Day_of_Week": date.dayofweek,
        "Year": date.year,
        "Quarter": date.quarter,
        "Lag_1": future.iloc[-1],
        "Lag_7": future.iloc[-7],
        "Lag_30": future.iloc[-30]
    }])

    value = max(0, float(model.predict(row)[0]))
    future.loc[date] = value

    results.append({
        "Date": date,
        "Predicted Demand": value
    })

forecast = pd.DataFrame(results)

# HEADER
st.title("🏦 ATM CASH INTELLIGENCE")
st.caption("AI-POWERED CASH DEMAND FORECASTING | INDIA")

# BUSINESS KPIs
st.subheader("Business Overview")

a, b, c, d = st.columns(4)

a.metric("Historical Demand", f"₹{history.sum()/1e7:.2f} Cr")
b.metric("Average Daily Demand", f"₹{history.mean()/1e5:.2f} L")
c.metric("Latest Demand", f"₹{history.iloc[-1]/1e5:.2f} L")
d.metric("Forecast Total", f"₹{forecast['Predicted Demand'].sum()/1e7:.2f} Cr")

# MODEL KPIs
st.subheader("XGBoost Model Performance")

a, b, c, d = st.columns(4)

a.metric("MAPE", f"{mape:.2f}%")
b.metric("MAE", f"₹{mae/1e5:.2f} L")
c.metric("RMSE", f"₹{rmse/1e5:.2f} L")
d.metric("R² Score", f"{r2:.4f}")

st.caption("Chronological 80:20 test evaluation | MAPE represents percentage error.")

# FORECAST CHART
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=history.tail(30).index,
    y=history.tail(30),
    name="Historical",
    line=dict(color="#38BDF8", width=2)
))

fig.add_trace(go.Scatter(
    x=forecast["Date"],
    y=forecast["Predicted Demand"],
    name="Forecast",
    mode="lines+markers",
    line=dict(color="#2DD4BF", width=3)
))

fig.update_layout(
    title="ATM Cash Demand Forecast",
    template="plotly_dark",
    height=400,
    paper_bgcolor="#172B40",
    plot_bgcolor="#172B40",
    font=dict(color="#EAF2F8"),
    hovermode="x unified",
    margin=dict(l=20, r=20, t=50, b=20)
)

st.plotly_chart(fig, use_container_width=True)

# ACTUAL VS PREDICTED
fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=actual.index,
    y=actual,
    name="Actual",
    line=dict(color="#38BDF8", width=2)
))

fig2.add_trace(go.Scatter(
    x=actual.index,
    y=predicted,
    name="Predicted",
    line=dict(color="#2DD4BF", width=2)
))

fig2.update_layout(
    title="Actual vs Predicted Demand",
    template="plotly_dark",
    height=350,
    paper_bgcolor="#172B40",
    plot_bgcolor="#172B40",
    font=dict(color="#EAF2F8"),
    hovermode="x unified"
)

st.plotly_chart(fig2, use_container_width=True)

# FORECAST TABLE
st.subheader("Future Cash Demand")

st.dataframe(
    forecast.round(2),
    use_container_width=True,
    hide_index=True
)

# DOWNLOAD BUTTON
st.download_button(
    label="Download Forecast CSV",
    data=forecast.to_csv(index=False),
    file_name="ATM_Forecast.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "ATM Cash Intelligence | Python • Pandas • XGBoost • Streamlit • Plotly"
)
