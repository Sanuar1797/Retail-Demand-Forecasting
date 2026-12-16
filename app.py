import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================
# 1. PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="AI Retail Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Powered Retail Intelligence System")
st.caption(
    "Product-level sales forecasting, demand analysis "
    "and business decision support"
)

# ============================================
# 2. LOAD EXPORTED MODEL PACKAGE
# ============================================

ASSET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "retail_dashboard_assets.joblib"
)

@st.cache_resource
def load_assets(path):
    return joblib.load(path)

if not os.path.exists(ASSET_PATH):
    st.error(
        "Model package not found. Place "
        "retail_dashboard_assets.joblib in the same folder as app.py."
    )
    st.stop()

try:
    assets = load_assets(ASSET_PATH)
except Exception as error:
    st.error(f"Could not load model package: {error}")
    st.stop()

# The current exported package contains Random Forest and XGBoost regressors.
# It does not contain HistGradientBoosting or a separate best_regressor key.
classification_model = assets["classification_model"]
rf_model = assets["random_forest_regressor"]
xgb_model = assets["xgboost_regressor"]
best_model = xgb_model
best_model_name = "XGBoost"
feature_columns = [str(c) for c in assets["feature_columns"]]
monthly_panel = assets["monthly_panel"].copy()

# Load previously calculated regression evaluation metrics, if available.
METRICS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "regression_metrics.csv"
)

@st.cache_data
def load_regression_metrics(path):
    if not os.path.exists(path):
        return None
    metrics = pd.read_csv(path, index_col=0)
    metrics.index = metrics.index.astype(str)
    metrics.columns = metrics.columns.astype(str).str.strip()
    return metrics

regression_metrics = load_regression_metrics(METRICS_PATH)

monthly_panel["StockCode"] = (
    monthly_panel["StockCode"].astype(str).str.strip()
)
monthly_panel["Month_Date"] = pd.to_datetime(
    monthly_panel["Month_Date"]
)

# ============================================
# 3. PREPARE PRODUCT CATALOGUE
# ============================================

catalogue = (
    monthly_panel.groupby("StockCode")
    .agg(
        Product_Name=(
            "Product_Name",
            lambda x: (
                x.dropna().mode().iloc[0]
                if not x.dropna().mode().empty
                else x.iloc[0]
            )
        )
    )
    .reset_index()
)

catalogue["Search_Label"] = (
    catalogue["Product_Name"].astype(str)
    + " | "
    + catalogue["StockCode"]
)

# ============================================
# 4. FEATURE GENERATION
# ============================================

def create_next_month_features(history):

    history = history.sort_values("Month_Date").copy()

    units = history["Units_Sold"].astype(float)
    revenue = history["Revenue"].astype(float)
    invoices = history["Number_of_Invoices"].astype(float)

    latest_date = history["Month_Date"].max()
    next_month = latest_date + pd.offsets.MonthBegin(1)

    if len(history) < 6:
        raise ValueError(
            "At least six months of product history are required."
        )

    month = next_month.month

    row = {
        "Lag_1": units.iloc[-1],
        "Lag_2": units.iloc[-2],
        "Lag_3": units.iloc[-3],
        "Lag_6": units.iloc[-6],
        "Rolling_Mean_3": units.tail(3).mean(),
        "Rolling_Mean_6": units.tail(6).mean(),
        "Revenue_Lag_1": revenue.iloc[-1],
        "Invoice_Lag_1": invoices.iloc[-1],
        "Target_Year": next_month.year,
        "Target_Month_Number": month,
        "Target_Month_Sin": np.sin(2 * np.pi * month / 12),
        "Target_Month_Cos": np.cos(2 * np.pi * month / 12),
        "Christmas_Flag": int(month == 12),
        "Halloween_Flag": int(month == 10),
        "Black_Friday_Flag": int(month == 11),
        "Valentines_Flag": int(month == 2),
        "Easter_Season_Flag": int(month in [3, 4]),
        "Mothers_Day_Flag": int(month == 3)
    }

    feature_frame = pd.DataFrame(
        [row],
        columns=feature_columns
    )

    return feature_frame, next_month


# ============================================
# 5. FORECASTING AND CLASSIFICATION
# ============================================

def analyse_product(stock_code):

    history = monthly_panel[
        monthly_panel["StockCode"] == stock_code
    ].sort_values("Month_Date").copy()

    if history.empty:
        raise ValueError("No historical data found for this product.")

    if len(history) < 6:
        raise ValueError(
            "Insufficient history: this product has fewer than "
            "six monthly records."
        )

    X, forecast_month = create_next_month_features(history)

    # Numerical forecasts from the two regressors in the current package
    rf_forecast = max(0, float(rf_model.predict(X)[0]))
    xgb_forecast = max(0, float(xgb_model.predict(X)[0]))

    # XGBoost is the selected model in the current package
    selected_forecast = max(0, float(best_model.predict(X)[0]))

    # Naive benchmark: last observed month's sales
    baseline_forecast = max(
        0, float(history["Units_Sold"].iloc[-1])
    )

    # Demand classification
    class_prediction = int(
        classification_model.predict(X)[0]
    )

    class_labels = {
        0: "Low",
        1: "Medium",
        2: "High"
    }

    demand_class = class_labels.get(
        class_prediction,
        f"Class {class_prediction}"
    )

    # Show genuine classifier probabilities when the model supports them.
    class_probabilities = None
    if hasattr(classification_model, "predict_proba"):
        probabilities = classification_model.predict_proba(X)[0]
        model_classes = getattr(
            classification_model, "classes_", range(len(probabilities))
        )
        labels = {0: "Low", 1: "Medium", 2: "High"}
        class_probabilities = {
            labels.get(int(class_value), f"Class {class_value}"): float(probability)
            for class_value, probability in zip(model_classes, probabilities)
        }

    # Recent average selling price
    recent_positive = history[
        (history["Units_Sold"] > 0)
        & (history["Revenue"] > 0)
    ].tail(3)

    if not recent_positive.empty:
        average_price = (
            recent_positive["Revenue"].sum()
            / recent_positive["Units_Sold"].sum()
        )
    else:
        average_price = 0

    estimated_revenue = selected_forecast * average_price

    return {
        "history": history,
        "forecast_month": forecast_month,
        "rf_forecast": rf_forecast,
        "xgb_forecast": xgb_forecast,
        "selected_forecast": selected_forecast,
        "best_model_name": best_model_name,
        "baseline_forecast": baseline_forecast,
        "demand_class": demand_class,
        "class_probabilities": class_probabilities,
        "average_price": average_price,
        "estimated_revenue": estimated_revenue
    }


# ============================================
# 6. SIDEBAR: PRODUCT SEARCH
# ============================================

st.sidebar.header("Product Search")

search_term = st.sidebar.text_input(
    "Search product name or StockCode",
    placeholder="e.g. WHITE HANGING HEART"
)

filtered = catalogue.copy()

if search_term.strip():
    mask = (
        filtered["Product_Name"].str.contains(
            search_term, case=False, na=False
        )
        | filtered["StockCode"].str.contains(
            search_term, case=False, na=False
        )
    )
    filtered = filtered[mask]

if filtered.empty:
    st.warning("No matching products found.")
    st.stop()

selected_label = st.sidebar.selectbox(
    "Select a product",
    filtered["Search_Label"].tolist()
)

selected_code = filtered.loc[
    filtered["Search_Label"] == selected_label,
    "StockCode"
].iloc[0]

selected_name = filtered.loc[
    filtered["StockCode"] == selected_code,
    "Product_Name"
].iloc[0]

# ============================================
# 7. PRODUCT ANALYSIS
# ============================================

try:
    result = analyse_product(selected_code)
except Exception as error:
    st.error(f"Product analysis could not be completed: {error}")
    st.stop()

history = result["history"]
forecast_month = result["forecast_month"]
forecast = result["selected_forecast"]

# ============================================
# 8. HEADER AND DATASET NOTICE
# ============================================

st.subheader(str(selected_name))
st.caption(
    f"StockCode: {selected_code} | "
    f"Forecast month: {forecast_month.strftime('%B %Y')}"
)

st.info(
    "Historical demonstration: the Online Retail II dataset "
    "ends in December 2011. Forecasts are based on historical "
    "data and should not be interpreted as current market forecasts."
)

# ============================================
# 9. KEY PERFORMANCE INDICATORS
# ============================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    f"Selected forecast ({result['best_model_name']})",
    f"{forecast:,.0f} units"
)

col2.metric(
    "Demand classification",
    result["demand_class"]
)

col3.metric(
    "Average selling price",
    f"£{result['average_price']:.2f}"
)

col4.metric(
    "Estimated revenue",
    f"£{result['estimated_revenue']:,.2f}"
)

st.divider()

# ============================================
# 10. HISTORICAL SALES CHART
# ============================================

st.subheader("Historical Monthly Sales")

chart_data = history[
    ["Month_Date", "Units_Sold"]
].set_index("Month_Date")

st.line_chart(chart_data)

st.subheader("Historical Monthly Revenue")

revenue_data = history[
    ["Month_Date", "Revenue"]
].set_index("Month_Date")

st.line_chart(revenue_data)

# ============================================
# 11. FORECAST MODEL COMPARISON
# ============================================

st.subheader("Forecast Model Comparison")

comparison = pd.DataFrame({
    "Model": [
        "Random Forest",
        "XGBoost",
        "Naive Baseline"
    ],
    "Predicted Units": [
        result["rf_forecast"],
        result["xgb_forecast"],
        result["baseline_forecast"]
    ]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

st.bar_chart(
    comparison.set_index("Model")
)

st.caption(
    "The two available machine-learning forecasts and the Naive Baseline are "
    "shown side by side. XGBoost is selected for the dashboard; forecasts are "
    "estimates, not guaranteed sales."
)

# ============================================
# 11B. REGRESSION MODEL EVALUATION
# ============================================

st.subheader("Regression Model Evaluation")

if regression_metrics is None:
    st.warning(
        "regression_metrics.csv was not found. Place it in the same folder "
        "as app.py to display the saved evaluation results."
    )
else:
    required_metrics = ["MAE", "RMSE", "WAPE (%)"]
    missing_metrics = [c for c in required_metrics if c not in regression_metrics.columns]

    if missing_metrics:
        st.warning(
            "The metrics file is missing these expected columns: "
            + ", ".join(missing_metrics)
        )
    else:
        display_metrics = regression_metrics.copy()
        display_metrics.index.name = "Model"
        display_metrics = display_metrics.reset_index()

        preferred_order = [
            "Random Forest", "XGBoost",
            "HistGradientBoosting", "Naive Baseline"
        ]
        display_metrics["_order"] = display_metrics["Model"].apply(
            lambda name: preferred_order.index(name)
            if name in preferred_order else len(preferred_order)
        )
        display_metrics = display_metrics.sort_values("_order").drop(columns="_order")

        formatters = {
            col: (lambda value: f"{value:,.2f}%") if col == "WAPE (%)"
            else (lambda value: f"{value:,.2f}")
            for col in display_metrics.columns if col != "Model"
        }
        st.dataframe(
            display_metrics.style.format(formatters),
            use_container_width=True,
            hide_index=True
        )

        metric_choice = st.selectbox(
            "Choose the metric for model ranking",
            ["MAE", "RMSE", "WAPE (%)"],
            help="Lower values indicate better forecast errors for all three metrics."
        )
        valid_metric = pd.to_numeric(regression_metrics[metric_choice], errors="coerce").dropna()
        if not valid_metric.empty:
            best_model = valid_metric.idxmin()
            best_score = float(valid_metric.min())
            st.success(
                f"Best model by {metric_choice}: {best_model} "
                f"(score: {best_score:,.2f}{'%' if metric_choice == 'WAPE (%)' else ''})."
            )

        chart_metric = display_metrics.set_index("Model")[required_metrics]
        st.markdown("**MAE comparison**")
        st.bar_chart(chart_metric[["MAE"]])
        st.markdown("**RMSE comparison**")
        st.bar_chart(chart_metric[["RMSE"]])
        st.markdown("**WAPE comparison**")
        st.bar_chart(chart_metric[["WAPE (%)"]])

        st.info(
            "Interpretation: MAE and RMSE are measured in units of demand; "
            "WAPE is a percentage error. These saved evaluation metrics are read "
            "from regression_metrics.csv and may include models not loaded for "
            "the live product forecast. Interpret them as the evaluation results "
            "recorded in that CSV, not as proof that every listed model is in the "
            "current model package."
        )

        if "MAPE (%)" in regression_metrics.columns:
            st.caption(
                "MAPE is not used for model ranking because it can become "
                "extremely large when actual demand is zero or close to zero. "
                "WAPE is more suitable for this comparison."
            )

        st.warning(
            "The supplied CSV contains aggregate metrics only. An actual-versus-predicted "
            "chart requires row-level test predictions (actual units and each model's "
            "predicted units), which are not included in this file."
        )

# Display predicted class probabilities when available.
st.subheader("Demand Classification Probabilities")
if result.get("class_probabilities"):
    probability_data = pd.DataFrame({
        "Demand category": list(result["class_probabilities"].keys()),
        "Predicted probability": list(result["class_probabilities"].values())
    })
    st.dataframe(
        probability_data.style.format(
            {"Predicted probability": "{:.1%}"}
        ),
        use_container_width=True,
        hide_index=True
    )
    st.bar_chart(
        probability_data.set_index("Demand category")
    )
else:
    st.info(
        "The exported classifier does not provide predict_proba(). "
        "Only the predicted demand category can be displayed."
    )

# ============================================
# 12. RECENT SALES TABLE
# ============================================

st.subheader("Recent Monthly Sales")

st.dataframe(
    history[
        ["Month_Date", "Units_Sold", "Revenue"]
    ].tail(12).sort_values(
        "Month_Date", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

# ============================================
# 13. BUSINESS RECOMMENDATIONS
# ============================================

st.subheader("Business Recommendations")

recent_units = history["Units_Sold"].tail(3)
recent_average = float(recent_units.mean())
latest_units = float(history["Units_Sold"].iloc[-1])

model_values = [
    result["rf_forecast"],
    result["xgb_forecast"],
    result["baseline_forecast"]
]

model_spread = max(model_values) - min(model_values)

if recent_average > 0:
    if latest_units > recent_average * 1.10:
        trend = "increasing"
    elif latest_units < recent_average * 0.90:
        trend = "decreasing"
    else:
        trend = "relatively stable"
else:
    trend = "unclear"

recommendations = []

recommendations.append(
    f"The recent sales trend is {trend}. "
    f"The latest recorded month had {latest_units:,.0f} units sold."
)

recommendations.append(
    f"The dashboard's selected machine-learning model is {result['best_model_name']}, "
    f"with an estimated {forecast:,.0f} units for {forecast_month.strftime('%B %Y')}. "
    "The Naive Baseline is shown separately for comparison; evaluation results "
    "indicate that model performance differs by metric."
)

if model_spread > max(forecast, 1) * 0.30:
    recommendations.append(
        "The available forecasting models disagree substantially. "
        "Use caution and review actual sales before making "
        "large purchasing decisions."
    )
else:
    recommendations.append(
        "The model estimates are relatively close, but actual "
        "sales should still be monitored."
    )

if trend == "increasing":
    recommendations.append(
        "Review stock availability and supplier lead times. "
        "Consider preparing for higher demand."
    )
elif trend == "decreasing":
    recommendations.append(
        "Avoid excessive stock commitments. Review existing "
        "inventory before placing another order."
    )
else:
    recommendations.append(
        "Monitor demand and maintain inventory in line with "
        "recent sales and supplier lead time."
    )

if result["demand_class"] == "High":
    recommendations.append(
        "The classification model identifies high demand. "
        "Prioritise availability monitoring."
    )
elif result["demand_class"] == "Low":
    recommendations.append(
        "The classification model identifies low demand. "
        "Review slow-moving stock and avoid unnecessary overstock."
    )
else:
    recommendations.append(
        "The classification model identifies medium demand. "
        "Continue regular replenishment monitoring."
    )

for i, recommendation in enumerate(recommendations, start=1):
    st.write(f"**{i}.** {recommendation}")

# ============================================
# 14. INVENTORY PLANNING
# ============================================

st.divider()
st.subheader("Inventory Planning Calculator")

st.write(
    "Estimate a reorder point using recent monthly demand variability, "
    "supplier lead time, target service level and outstanding purchase orders."
)

inv_col1, inv_col2, inv_col3, inv_col4 = st.columns(4)

with inv_col1:
    current_stock = st.number_input(
        "Current available stock (units)",
        min_value=0, value=0, step=1
    )

with inv_col2:
    outstanding_orders = st.number_input(
        "Outstanding purchase orders (units)",
        min_value=0, value=0, step=1
    )

with inv_col3:
    lead_time_days = st.number_input(
        "Supplier lead time (days)",
        min_value=1, value=14, step=1
    )

with inv_col4:
    service_level = st.selectbox(
        "Target service level",
        ["90%", "95%", "97.5%", "99%"],
        index=1
    )

z_scores = {"90%": 1.282, "95%": 1.645, "97.5%": 1.960, "99%": 2.326}
z_value = z_scores[service_level]

# Approximate daily demand statistics from the latest 12 monthly observations.
demand_history = history["Units_Sold"].tail(12).astype(float)
mean_monthly_demand = float(demand_history.mean())
std_monthly_demand = (
    float(demand_history.std(ddof=1)) if len(demand_history) >= 2 else 0.0
)
mean_daily_demand = mean_monthly_demand / 30.0
daily_demand_sd_approx = std_monthly_demand / np.sqrt(30.0)

lead_time_demand = mean_daily_demand * lead_time_days
lead_time_demand_sd = daily_demand_sd_approx * np.sqrt(lead_time_days)
safety_stock = z_value * lead_time_demand_sd
reorder_level = lead_time_demand + safety_stock

inventory_position = current_stock + outstanding_orders
suggested_replenishment = max(
    0, int(np.ceil(reorder_level - inventory_position))
)

inv_a, inv_b, inv_c, inv_d = st.columns(4)
inv_a.metric("Average daily demand", f"{mean_daily_demand:,.1f} units")
inv_b.metric("Lead-time demand", f"{lead_time_demand:,.0f} units")
inv_c.metric("Estimated safety stock", f"{safety_stock:,.0f} units")
inv_d.metric("Reorder point", f"{reorder_level:,.0f} units")

st.metric("Suggested replenishment", f"{suggested_replenishment:,} units")

st.caption(
    "Method: reorder point = expected lead-time demand + safety stock; "
    "safety stock = service-level z-score × estimated lead-time demand "
    "standard deviation. Monthly variability is converted to daily variability "
    "using a 30-day-month approximation. This is indicative only: the dataset "
    "contains monthly sales, not daily demand or supplier lead-time history."
)

if inventory_position <= reorder_level:
    st.warning(
        "Inventory position is at or below the estimated reorder point. "
        "Review replenishment with your supplier."
    )
else:
    st.success("Inventory position is above the estimated reorder point.")

# 15. DOWNLOAD PRODUCT REPORT
# ============================================

st.divider()
st.subheader("Download Product Report")

report = pd.DataFrame({
    "Metric": [
        "Product",
        "StockCode",
        "Forecast Month",
        "Random Forest Forecast",
        "XGBoost Forecast",
        "Selected ML Model",
        "Selected ML Forecast",
        "Naive Baseline Forecast",
        "Demand Classification",
        "Average Selling Price",
        "Estimated Revenue",
        "Recent Average Monthly Sales",
        "Latest Monthly Sales",
        "Current Available Stock",
        "Outstanding Purchase Orders",
        "Supplier Lead Time Days",
        "Target Service Level",
        "Estimated Safety Stock",
        "Estimated Reorder Point",
        "Suggested Replenishment"
    ],
    "Value": [
        selected_name,
        selected_code,
        forecast_month.strftime("%B %Y"),
        round(result["rf_forecast"], 2),
        round(result["xgb_forecast"], 2),
        result["best_model_name"],
        round(result["selected_forecast"], 2),
        round(result["baseline_forecast"], 2),
        result["demand_class"],
        round(result["average_price"], 2),
        round(result["estimated_revenue"], 2),
        round(recent_average, 2),
        round(latest_units, 2),
        current_stock,
        outstanding_orders,
        lead_time_days,
        service_level,
        round(safety_stock, 2),
        round(reorder_level, 2),
        suggested_replenishment
    ]
})

csv_data = report.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download product analysis (CSV)",
    data=csv_data,
    file_name=f"retail_report_{selected_code}.csv",
    mime="text/csv"
)

st.caption(
    "Developed as an MSc Data Science retail decision-support "
    "prototype using the Online Retail II dataset."
)

st.caption(
    f"Dashboard generated: {datetime.now().strftime('%d %B %Y, %H:%M')}"
)
