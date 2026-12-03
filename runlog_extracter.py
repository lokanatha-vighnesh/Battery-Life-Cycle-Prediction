import pandas as pd

# Load the CSV file
df = pd.read_csv("runlog.csv")

target_date = "2026-11-22T11:56:43.405092+05:30"

# Filter rows where the 'date' column matches the exact timestamp
matched_df = df[df["date"] == target_date]

print(f"Found {len(matched_df)} matching rows.")

# Option 1: Display key columns cleanly
cols = [
    "run_id",
    "date",
    "component",
    "condition",
    "test_MAE_cycles",
    "test_RMSE_cycles",
    "test_MAPE_percent",
    "test_R2",
    "test_scored_at",
]
print(matched_df[cols].to_string(index=False))

# Option 2: Convert all matched rows into a list of dictionaries (all columns)
records = matched_df.to_dict(orient="records")

# Option 3: Save extracted rows to a new CSV file
matched_df.to_csv("T04_I3_runlog.csv", index=False)