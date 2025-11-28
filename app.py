import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from analysis import load_serverless_data, get_top_80_cost

st.title("FinOps Serverless Cost Analysis Dashboard")

# -------------------------------------------
# Load the data
# -------------------------------------------
df = load_serverless_data("data/Serverless_Data.csv")

st.header("📊 Raw Dataset")
st.dataframe(df)

# -------------------------------------------
# Exercise 1A: Top 80% Cost Contributors
# -------------------------------------------
st.header("🔥 Exercise 1A: Top 80% Cost Contributors")

top80 = get_top_80_cost(df)

st.subheader("Functions that contribute 80% of total cost")
st.dataframe(top80[["FunctionName", "CostUSD", "CumulativePercent"]])

# -------------------------------------------
# Exercise 1B: Plot Cost vs Invocation Frequency
# -------------------------------------------
st.header("📈 Exercise 1B: Cost vs Invocation Frequency")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(df["InvocationsPerMonth"], df["CostUSD"])
ax.set_xlabel("Invocations Per Month")
ax.set_ylabel("Cost (USD)")
ax.set_title("Cost vs Invocation Frequency")

st.pyplot(fig)

# -------------------------------------------
# Exercise 2: Memory Right-Sizing
# -------------------------------------------
st.header("💾 Exercise 2: Memory Right-Sizing")

from analysis import identify_right_sizing_candidates

right_sizing_candidates = identify_right_sizing_candidates(df)

if not right_sizing_candidates.empty:
    st.subheader("Candidates for Memory Downgrade (Target: 128MB)")
    st.markdown("Functions with `AvgDurationMs < 200` and `MemoryMB > 128`.")
    
    # Display summary metrics
    total_savings = right_sizing_candidates["PotentialSavings"].sum()
    st.metric("Total Potential Annual Savings", f"${total_savings:,.2f}")
    
    # Display table
    st.dataframe(right_sizing_candidates[[
        "FunctionName", 
        "MemoryMB", 
        "AvgDurationMs", 
        "CurrentAnnualCost", 
        "ProjectedAnnualCost", 
        "PotentialSavings"
    ]])
else:
    st.info("No candidates found for memory right-sizing.")

# -------------------------------------------
# Exercise 3: Provisioned Concurrency Optimization
# -------------------------------------------
st.header("⚡ Exercise 3: Provisioned Concurrency Optimization")

from analysis import optimize_provisioned_concurrency

pc_candidates = optimize_provisioned_concurrency(df)

if not pc_candidates.empty:
    st.subheader("Provisioned Concurrency Recommendations")
    st.markdown("Functions with Provisioned Concurrency enabled. Recommendations based on traffic and cold start rates.")
    
    # Display summary metrics
    total_monthly_savings = pc_candidates["PotentialMonthlySavings"].sum()
    st.metric("Total Potential Monthly Savings", f"${total_monthly_savings:,.2f}")
    
    # Display table
    st.dataframe(pc_candidates[[
        "FunctionName", 
        "ProvisionedConcurrency", 
        "ColdStartRate", 
        "InvocationsPerMonth", 
        "MonthlyPCCost",
        "Action",
        "PotentialMonthlySavings"
    ]])
else:
    st.info("No functions found with Provisioned Concurrency enabled.")

# -------------------------------------------
# Exercise 4: Detect Unused or Low-Value Workloads
# -------------------------------------------
st.header("🏚️ Exercise 4: Detect Unused or Low-Value Workloads")

from analysis import identify_low_value_workloads

low_value_candidates = identify_low_value_workloads(df)

if not low_value_candidates.empty:
    st.subheader("Potential Zombie Workloads")
    st.markdown("Functions with **< 1%** of total invocations, sorted by cost.")
    
    # Display summary metrics
    total_cost_low_value = low_value_candidates["CostUSD"].sum()
    st.metric("Total Monthly Cost of Low-Value Workloads", f"${total_cost_low_value:,.2f}")
    
    # Display table
    st.dataframe(low_value_candidates[[
        "FunctionName", 
        "InvocationsPerMonth", 
        "InvocationShare", 
        "CostUSD", 
        "AvgDurationMs"
    ]].style.format({
        "InvocationShare": "{:.2%}",
        "CostUSD": "${:.2f}"
    }))
else:
    st.info("No low-value workloads detected.")

# -------------------------------------------
# Exercise 5: Cost Forecasting
# -------------------------------------------
st.header("🔮 Exercise 5: Cost Forecasting")

from analysis import train_cost_model
import numpy as np

# Train the model
model_coeffs, predict_fn = train_cost_model(df)

st.subheader("Implied Pricing Model")
st.markdown("We trained a regression model on your data to derive these pricing factors:")
col1, col2 = st.columns(2)
col1.metric("Cost per GB-Second (Approx)", f"${model_coeffs['ComputeCoeff'] * 1024:.8f}")
col2.metric("Cost per GB Data Transfer", f"${model_coeffs['DataCoeff']:.4f}")

st.subheader("Forecast Future Costs")
growth_pct = st.slider("Projected Traffic Growth (%)", min_value=-50, max_value=200, value=0, step=10)

# Calculate current and forecasted costs
current_total_cost = df["CostUSD"].sum()

# Forecast: We assume Invocations and DataTransfer scale with growth. 
# Duration and Memory stay constant per function.
growth_factor = 1 + (growth_pct / 100.0)

# Vectorized prediction for the whole dataframe
forecasted_costs = predict_fn(
    df["InvocationsPerMonth"] * growth_factor,
    df["AvgDurationMs"],
    df["MemoryMB"],
    df["DataTransferGB"] * growth_factor
)
forecasted_total_cost = forecasted_costs.sum()

st.metric("Current Total Monthly Cost", f"${current_total_cost:,.2f}")
st.metric(
    f"Forecasted Cost at {growth_pct:+}% Growth", 
    f"${forecasted_total_cost:,.2f}",
    delta=f"${forecasted_total_cost - current_total_cost:,.2f}",
    delta_color="inverse"
)

# Visualization
chart_data = pd.DataFrame({
    "Scenario": ["Current", "Forecasted"],
    "Total Cost": [current_total_cost, forecasted_total_cost]
})

fig_forecast, ax_forecast = plt.subplots(figsize=(8, 4))
ax_forecast.bar(chart_data["Scenario"], chart_data["Total Cost"], color=["#1f77b4", "#ff7f0e"])
ax_forecast.set_ylabel("Total Monthly Cost (USD)")
ax_forecast.set_title("Cost Forecast")
st.pyplot(fig_forecast)

# -------------------------------------------
# Exercise 6: Containerization Candidates
# -------------------------------------------
st.header("🐳 Exercise 6: Containerization Candidates")

from analysis import identify_containerization_candidates

container_candidates = identify_containerization_candidates(df)

if not container_candidates.empty:
    st.subheader("Potential for Containerization")
    st.markdown("Functions with **>3s Duration**, **>2GB Memory**, and **Low Frequency**.")
    
    st.dataframe(container_candidates[[
        "FunctionName", 
        "AvgDurationMs", 
        "MemoryMB", 
        "InvocationsPerMonth", 
        "CostUSD"
    ]].style.format({
        "CostUSD": "${:.2f}",
        "AvgDurationMs": "{:,.0f} ms",
        "InvocationsPerMonth": "{:,.0f}"
    }))
else:
    st.info("No containerization candidates found.")