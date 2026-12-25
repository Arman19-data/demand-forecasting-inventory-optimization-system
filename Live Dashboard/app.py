from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Retail Demand Planner", layout="wide")


@st.cache_data
def load(name):
    df = pd.read_csv(name)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


try:
    history = load("sales_history.csv")
    forecast = load("demand_forecast.csv")
    inventory = load("inventory_optimization.csv")
    risk = load("high_demand_analysis.csv")
    scores = load("model_evaluation.csv")
    importance = load("feature_importance.csv")
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Run the notebook and keep its CSVs next to app.py.")
    st.stop()

st.sidebar.title("Demand Planner")
page = st.sidebar.radio(
    "Page",
    ["Stock planner", "Demand forecast", "Sales overview", "High-demand days", "Model performance"],
)
store = st.sidebar.selectbox("Store", sorted(history["store"].unique()))
item = st.sidebar.selectbox("Item", sorted(history["item"].unique()))


def show(data, title, kind="line", where=st, **kwargs):
    fig, ax = plt.subplots(figsize=(10, 4))
    data.plot(ax=ax, kind=kind, title=title, **kwargs)
    where.pyplot(fig)
    plt.close(fig)


def pick(df):
    return df[(df["store"] == store) & (df["item"] == item)].sort_values("date")


st.title(page)

if page == "Stock planner":
    st.caption(f"Store {store}, item {item}. Change the assumptions to see the effect.")
    a, b, c = st.columns(3)
    lead = a.slider("Supplier lead time (days)", 1, 30, 7)
    service = b.slider("Service level (%)", 80, 99, 95)
    stock = c.number_input("Units in stock now", min_value=0, value=100)

    z = NormalDist().inv_cdf(service / 100)
    rmse = inventory.set_index(["store", "item"])["forecast_rmse"]
    days = forecast[forecast["date"] < forecast["date"].min() + pd.Timedelta(days=lead)]
    plan = days.groupby(["store", "item"])["predicted_sales"].sum().to_frame("lead_demand")
    plan["safety_stock"] = z * rmse * np.sqrt(lead)
    plan["reorder_point"] = np.ceil(plan["lead_demand"] + plan["safety_stock"])

    row = plan.loc[(store, item)]
    x, y, w = st.columns(3)
    x.metric("Expected demand in lead time", f"{row.lead_demand:,.0f}")
    y.metric("Safety stock", f"{np.ceil(row.safety_stock):,.0f}")
    w.metric("Reorder point", f"{row.reorder_point:,.0f}")

    if stock <= row.reorder_point:
        st.warning("Stock is at or below the reorder point. Place an order.")
    else:
        st.success(f"No order needed yet. {stock - row.reorder_point:,.0f} units above the reorder point.")

    st.subheader("All store and item combinations")
    table = plan.round(1).reset_index().sort_values("reorder_point", ascending=False)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("Download plan", table.to_csv(index=False), "stock_plan.csv")

elif page == "Demand forecast":
    past = pick(history).tail(180)[["date", "sales"]].rename(columns={"sales": "units"})
    future = pick(forecast)[["date", "predicted_sales"]].rename(columns={"predicted_sales": "units"})
    both = pd.concat([past.assign(type="Actual"), future.assign(type="Forecast")])
    chart = both.pivot_table(index="date", columns="type", values="units")
    show(chart, "Actual and forecast units")
    a, b = st.columns(2)
    a.metric("Total forecast units", f"{future['units'].sum():,.0f}")
    b.metric("Average per day", f"{future['units'].mean():,.1f}")

elif page == "Sales overview":
    a, b, c = st.columns(3)
    a.metric("Total units sold", f"{history['sales'].sum():,.0f}")
    b.metric("Stores", history["store"].nunique())
    c.metric("Items", history["item"].nunique())

    monthly = history.groupby(history["date"].dt.to_period("M").dt.to_timestamp())["sales"].sum().reset_index()
    show(monthly.set_index("date")["sales"], "Monthly sales, all stores")

    left, right = st.columns(2)
    by_store = history.groupby("store")["sales"].sum().reset_index()
    show(by_store.set_index("store")["sales"], "Sales by store", "bar", left)
    top = history.groupby("item")["sales"].sum().nlargest(10).reset_index()
    top["item"] = top["item"].astype(str)
    show(top.set_index("item")["sales"], "Top 10 items", "bar", right)

elif page == "High-demand days":
    st.caption("Days where the forecast exceeds that store-item's historical 90th percentile.")
    flagged = pick(risk)
    flagged = flagged[flagged["demand_status"] == "High Demand"]
    st.metric("High-demand days for this selection", len(flagged))
    if flagged.empty:
        st.info("None for this store and item. Try another selection.")
    else:
        st.dataframe(flagged[["date", "predicted_sales", "high_demand_threshold"]],
                     hide_index=True, use_container_width=True)

else:
    st.caption("Validation on Oct to Dec 2017, predicting one day ahead. Lower is better.")
    st.dataframe(scores.round(3), hide_index=True, use_container_width=True)
    top = importance.head(10).iloc[::-1]
    show(top.set_index("Feature")["Mean_Absolute_SHAP"],
         "What drives the XGBoost forecast (SHAP)", "barh")
