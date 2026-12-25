# Demand Forecasting and Inventory Optimization System

Forecasts retail demand with XGBoost and recommends safety stock and reorder points through an interactive Streamlit dashboard.

**[Open the live dashboard](PASTE-YOUR-DASHBOARD-LINK-HERE)**

## Overview

Retailers lose sales when stock runs out and tie up money when they overstock. This project predicts daily demand for each store and item, then turns the forecast into guidance on when to reorder.

## Dataset

913,000 daily sales records from 10 stores and 50 items, covering 2013 to 2017. The forecast covers January to March 2018.

## Project workflow

### 1. Data checks and preparation
- Checked data types, missing values and duplicate rows
- Converted and sorted dates

### 2. Exploratory data analysis (EDA)
- Studied the distribution of daily sales
- Analysed daily, weekly, monthly and yearly trends
- Compared sales by store, item and day of week
- Used heatmaps to find monthly demand patterns across years, stores and items

### 3. Feature engineering
- Calendar features: year, month, week, quarter, weekend, month start and end
- Lag features: 1, 7, 14 and 28 days
- Rolling averages: 7, 14 and 28 days
- Rolling standard deviation: 7 days

### 4. Preprocessing
- Split data by time: up to September 2017 for training, October to December 2017 for validation
- One-hot encoded store, item and day name using a scikit-learn pipeline

### 5. Modelling and evaluation
- Built naive, seasonal naive and moving average baselines
- Trained Random Forest and XGBoost
- Compared models using MAE, RMSE and WAPE

### 6. Explainability
- Used SHAP to identify the features that drive XGBoost predictions

### 7. Forecasting and inventory optimization
- Forecast 90 days ahead, using each prediction as input for later days
- Calculated safety stock and reorder points (7-day lead time, about 95% service level)
- Assigned reorder priority and flagged high-demand days

## Model comparison

Validation scores for one-day-ahead prediction:

| Model | MAE | RMSE | WAPE |
|---|---|---|---|
| **XGBoost (selected)** | **5.94** | **7.69** | **10.9%** |
| Random Forest | 6.56 | 8.53 | 12.0% |
| 7-day moving average | 8.71 | 11.46 | 15.9% |

## Dashboard pages

- **Stock planner:** adjust lead time, service level and current stock
- **Demand forecast:** compare recent sales with the forecast
- **Sales overview:** monthly, store and item trends
- **High-demand days:** forecasts above the historical 90th percentile
- **Model performance:** model scores and feature importance

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP, Streamlit

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
