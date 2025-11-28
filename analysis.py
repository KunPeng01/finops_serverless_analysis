import pandas as pd
import io
import numpy as np

def load_serverless_data(path):
    """
    Loads the serverless data from a CSV file.
    Handles cases where the entire line is wrapped in quotes.
    """
    with open(path, 'r') as f:
        lines = f.readlines()
    
    # Strip leading/trailing quotes and whitespace from each line
    cleaned_lines = [line.strip().strip('"') for line in lines]
    
    # Join back into a single string
    cleaned_data = "\n".join(cleaned_lines)
    
    # Read into DataFrame
    return pd.read_csv(io.StringIO(cleaned_data))

def get_top_80_cost(df):
    """
    Identifies the functions that contribute to the top 80% of the total cost.
    """
    # Sort by CostUSD descending
    df_sorted = df.sort_values(by="CostUSD", ascending=False).copy()
    
    # Calculate cumulative sum of cost
    total_cost = df_sorted["CostUSD"].sum()
    df_sorted["CumulativeCost"] = df_sorted["CostUSD"].cumsum()
    
    # Calculate cumulative percentage
    df_sorted["CumulativePercent"] = df_sorted["CumulativeCost"] / total_cost
    
    # Filter for top 80%
    top_80 = df_sorted[df_sorted["CumulativePercent"] <= 0.8]
    
    return top_80

def identify_right_sizing_candidates(df):
    """
    Identifies functions that are candidates for memory right-sizing.
    Criteria: AvgDurationMs < 200 and MemoryMB > 128.
    Calculates potential savings if moved to 128MB.
    """
    # Filter candidates
    candidates = df[
        (df["AvgDurationMs"] < 200) & 
        (df["MemoryMB"] > 128)
    ].copy()
    
    if candidates.empty:
        return pd.DataFrame()
    
    # Calculate current annual cost (extrapolate monthly cost)
    candidates["CurrentAnnualCost"] = candidates["CostUSD"] * 12
    
    # Calculate projected annual cost if moved to 128MB
    # Assumption: Cost scales linearly with memory (GB-seconds)
    candidates["ProjectedAnnualCost"] = candidates["CurrentAnnualCost"] * (128 / candidates["MemoryMB"])
    
    # Calculate potential savings
    candidates["PotentialSavings"] = candidates["CurrentAnnualCost"] - candidates["ProjectedAnnualCost"]
    
    # Sort by potential savings descending
    return candidates.sort_values(by="PotentialSavings", ascending=False)

def optimize_provisioned_concurrency(df):
    """
    Analyzes functions with Provisioned Concurrency (PC) enabled.
    Recommends removing or reducing PC based on traffic and cold start rates.
    """
    # Filter for functions with PC > 0
    pc_functions = df[df["ProvisionedConcurrency"] > 0].copy()
    
    if pc_functions.empty:
        return pd.DataFrame()
    
    # Define pricing constants (approximate)
    cost_per_gb_month = 10.8
    
    pc_functions["MonthlyPCCost"] = pc_functions["ProvisionedConcurrency"] * (pc_functions["MemoryMB"] / 1024) * cost_per_gb_month
    
    def determine_action(row):
        if row["InvocationsPerMonth"] < 10000:
            return "Remove"
        elif row["ColdStartRate"] == 0.0:
            return "Reduce"
        else:
            return "Keep"
            
    pc_functions["Action"] = pc_functions.apply(determine_action, axis=1)
    
    def calculate_savings(row):
        if row["Action"] == "Remove":
            return row["MonthlyPCCost"]
        elif row["Action"] == "Reduce":
            # Assume 50% reduction for "Reduce" recommendation
            return row["MonthlyPCCost"] * 0.5
        else:
            return 0.0
            
    pc_functions["PotentialMonthlySavings"] = pc_functions.apply(calculate_savings, axis=1)
    
    # Sort by savings
    return pc_functions.sort_values(by="PotentialMonthlySavings", ascending=False)

def identify_low_value_workloads(df):
    """
    Identifies functions with < 1% of total invocations but potentially high cost.
    """
    total_invocations = df["InvocationsPerMonth"].sum()
    
    # Calculate invocation share
    df = df.copy()
    df["InvocationShare"] = df["InvocationsPerMonth"] / total_invocations
    
    # Filter for low traffic (< 1%)
    low_value = df[df["InvocationShare"] < 0.01].copy()
    
    if low_value.empty:
        return pd.DataFrame()
        
    # Sort by CostUSD descending to highlight expensive ones
    return low_value.sort_values(by="CostUSD", ascending=False)

def train_cost_model(df):
    """
    Trains a linear regression model to predict CostUSD.
    Features: 
    - ComputeSecondsMB: Invocations * (AvgDurationMs/1000) * MemoryMB
    - DataTransferGB
    
    Returns:
    - coefficients: dict containing 'ComputeCoeff', 'DataCoeff', 'Intercept'
    - predict_fn: function that takes (invocations, duration, memory, data_transfer) and returns cost
    """
    # Feature Engineering
    # Compute metric: GB-seconds * 1024 (since we use MB in formula)
    # Actually, let's just use the raw feature suggested: Invocations * Duration * Memory
    # Duration is in ms, so divide by 1000 to get seconds.
    
    X_compute = df["InvocationsPerMonth"] * (df["AvgDurationMs"] / 1000.0) * df["MemoryMB"]
    X_data = df["DataTransferGB"]
    
    # Stack features: [Compute, Data, Intercept]
    A = np.vstack([X_compute, X_data, np.ones(len(X_compute))]).T
    y = df["CostUSD"].values
    
    # Solve least squares
    # c_compute, c_data, intercept
    coeffs, residuals, rank, s = np.linalg.lstsq(A, y, rcond=None)
    
    model_coeffs = {
        "ComputeCoeff": coeffs[0], # Cost per (Invocation * Second * MB)
        "DataCoeff": coeffs[1],    # Cost per GB Data Transfer
        "Intercept": coeffs[2]
    }
    
    def predict_cost(invocations, duration_ms, memory_mb, data_gb):
        compute_feature = invocations * (duration_ms / 1000.0) * memory_mb
        return (model_coeffs["ComputeCoeff"] * compute_feature) + \
               (model_coeffs["DataCoeff"] * data_gb) + \
               model_coeffs["Intercept"]
               
    return model_coeffs, predict_cost

def identify_containerization_candidates(df):
    """
    Identifies workloads that might be better suited for containerization.
    Criteria:
    - AvgDurationMs > 3000 (3 seconds)
    - MemoryMB > 2048 (2 GB)
    - InvocationsPerMonth < 20000 (Low frequency)
    """
    candidates = df[
        (df["AvgDurationMs"] > 3000) &
        (df["MemoryMB"] > 2048) &
        (df["InvocationsPerMonth"] < 20000)
    ].copy()
    
    if candidates.empty:
        return pd.DataFrame()
        
    return candidates.sort_values(by="CostUSD", ascending=False)
