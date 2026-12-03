# ATM Cash Demand Forecasting Using Time Series Analysis and XGBoost

## About the Project

Managing cash in ATMs is important because customers should be able to withdraw money whenever they need it. At the same time, keeping too much cash in an ATM can increase operating costs.

I built this project to analyse historical ATM cash withdrawals and predict future cash demand using Time Series Analysis and Machine Learning.

The project uses Python and XGBoost to forecast upcoming cash requirements. I also created a Streamlit dashboard to make the results easier to understand.

## Project Objectives

- Analyse historical ATM withdrawal data.
- Understand daily and monthly cash withdrawal patterns.
- Create time-based features using dates and previous withdrawal values.
- Predict future ATM cash demand.
- Display historical data and forecasts through a dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Plotly
- Streamlit

## Project Workflow

1. Loaded the ATM cash demand dataset.
2. Checked and cleaned the data.
3. Converted the date column into a proper datetime format.
4. Prepared daily withdrawal data for analysis.
5. Created features such as moving averages, month, day, and lag values.
6. Trained an XGBoost regression model.
7. Evaluated the model using MAE, RMSE and R².
8. Built an interactive dashboard using Streamlit.

## Dashboard Features

- Historical cash withdrawal analysis
- Daily cash demand trends
- Future cash demand forecasting
- Model performance metrics
- Actual vs predicted comparison
- Forecast data table
- CSV download option

## How to Run the Project

**Step 1: Clone the repository**

```bash
git clone https://github.com/your-username/ATM-Cash-Demand-Forecasting-Time-Series.git
```

**Step 2: Open the project folder**

```bash
cd ATM-Cash-Demand-Forecasting-Time-Series
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## What I Learned

While working on this project, I got practical experience with time series data preparation, feature engineering, lag features, moving averages, regression modelling and building an interactive dashboard.

I also learned how historical withdrawal patterns can be used to estimate future cash requirements.

## Future Improvements

- Add ATM-wise cash demand forecasting.
- Compare different forecasting models.
- Improve forecast accuracy with additional features.
- Connect the dashboard to a live database.

---

**Project:** ATM Cash Demand Forecasting Using Time Series Analysis and XGBoost  
**Developed using:** Python, Machine Learning and Streamlit
