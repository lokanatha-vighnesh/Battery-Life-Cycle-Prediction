"""
Compute the elapsed-time section of T04_I3_Checkpoint.docx from run-log CSV files.

Usage (from your project root):
    python compute_checkpoint_compute.py

Edit RUNLOG_FILES below if your run logs are in different folders.
The script reads all listed CSVs, combines them, removes duplicate run rows,
and creates:
    results/checkpoint_compute_summary.csv
    results/checkpoint_compute_merged_runlog.csv

IMPORTANT:
- Run-log elapsed_s is used for fit time.
- Preprocessing and repeated inference/evaluation are NOT inferred from fit logs.
  Enter measured seconds in EXTRA_SECONDS below if you recorded them elsewhere.
- Do not enter estimates as measured time. Keep estimates in STILL_TO_RUN below.
"""

from pathlib import Path
import sys

import pandas as pd

# -------------------- EDIT THESE PATHS --------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNLOG_FILES = [
    PROJECT_ROOT / "results" / "previous_runs" / "22AIE304_runlog.csv",
    PROJECT_ROOT / "experiments" / "results" / "run_logs" / "T04_I3_runlog.csv",
]

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results" / "run_logs"

# Measured non-fit time in seconds. Fill these only from actual timing records.
# These activities are usually NOT included in the model run log.
EXTRA_SECONDS = {
    "preprocessing": 0.0,       # MATLAB parsing, extraction, cleaning, merging, feature prep
    "repeated_inference": 0.0,  # validation predictions, bootstrap/uncertainty, repeated evaluation
}

# Planned work remaining: enter counts and estimated minutes per item.
# Example: "required_neural_fits": (4, 8.0) means 4 fits x 8 min each.
# Leave (0, 0) if the work is already complete or you do not have an estimate.
STILL_TO_RUN = {
    "required_neural_fits": (0, 0.0),
    "development_fits": (0, 0.0),
    "classical_fitting": (0, 0.0),
    "preprocessing": (0, 0.0),
    "repeated_inference": (0, 0.0),
}

# -------------------- STAGE CLASSIFICATION --------------------
STAGE_LABELS = {
    "required_neural_fits": "Required neural fits",
    "development_fits": "Development fits",
    "classical_fitting": "Classical fitting",
    "preprocessing": "Preprocessing",
    "repeated_inference": "Repeated inference / evaluation",
}

# The official run-log component values are preferred.
# Older notebook logs may use model names, so common aliases are included.
NEURAL_COMPONENTS = {
    "1d", "2d", "attention", "ablation", "fusion",
    "cnn1d", "cnn2d", "temporalattentioncnn", "noattentioncnn",
    "noattention", "temporalattention", "cnn2d",
    "core1", "core2",
}
BASELINE_COMPONENTS = {
    "baseline", "elastic-net", "elastic_net", "elasticnet",
    "mean-life", "mean_life", "meanlife",
}
DEV_COMPONENTS = {"dev", "development", "trial", "trial_run", "development_fit"}

def normalize(value):
    return str(value).strip().lower().replace(" ", "").replace("-", "").replace("_", "")

def classify_row(row):
    component = normalize(row.get("component", ""))
    condition = normalize(row.get("condition", ""))

    # Explicit development labels take priority over model component.
    if component in {normalize(x) for x in DEV_COMPONENTS}:
        return "development_fits"
    if component in {normalize(x) for x in BASELINE_COMPONENTS}:
        return "classical_fitting"
    if component in {normalize(x) for x in NEURAL_COMPONENTS}:
        return "required_neural_fits"

    # Older logs sometimes record development/trial in the condition field.
    if any(word in condition for word in ("development", "devtrial", "trialrun", "smoke")):
        return "development_fits"
    if any(word in component for word in ("elasticnet", "meanlife", "baseline")):
        return "classical_fitting"
    if any(word in component for word in ("cnn", "attention", "ablation", "fusion")):
        return "required_neural_fits"
    if component == "preprocessing":
        return "preprocessing"
    if component == "validationevaluation":
        return "repeated_inference"

    return "unclassified"

def load_runlogs(paths):
    frames = []
    for path in paths:
        if not path.exists():
            print(f"[SKIP] Run log not found: {path}")
            continue
        df = pd.read_csv(path)
        if "elapsed_s" not in df.columns:
            print(f"[SKIP] No elapsed_s column: {path}")
            continue
        df["source_file"] = str(path)
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "No run-log CSVs found. Edit RUNLOG_FILES at the top of this script."
        )

    data = pd.concat(frames, ignore_index=True, sort=False)

    # Numeric conversion; invalid/missing elapsed times are not counted.
    data["elapsed_s"] = pd.to_numeric(data["elapsed_s"], errors="coerce")
    invalid = data["elapsed_s"].isna() | (data["elapsed_s"] < 0)
    if invalid.any():
        print(f"[WARNING] {int(invalid.sum())} rows have missing/invalid elapsed_s and are excluded.")
    data = data.loc[~invalid].copy()

    # De-duplicate when the same run log is present in multiple files.
    possible_keys = [
        c for c in ["run_id", "date", "commit", "component", "condition", "seed"]
        if c in data.columns
    ]
    if possible_keys:
        before = len(data)
        data = data.drop_duplicates(subset=possible_keys, keep="first")
        if len(data) < before:
            print(f"[INFO] Removed {before - len(data)} duplicate run-log rows.")

    data["stage"] = data.apply(classify_row, axis=1)
    return data

def format_time(seconds):
    seconds = float(seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = seconds % 60
    return f"{hours}h {minutes}m {remaining_seconds:.1f}s"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logs = load_runlogs(RUNLOG_FILES)

    used = {key: 0.0 for key in STAGE_LABELS}
    for stage in used:
        if stage in ("required_neural_fits", "development_fits", "classical_fitting", "preprocessing"):
            used[stage] = float(logs.loc[logs["stage"] == stage, "elapsed_s"].sum())

    used["preprocessing"] += float(EXTRA_SECONDS["preprocessing"])
    used["repeated_inference"] = float(
        logs.loc[logs["stage"] == "repeated_inference", "elapsed_s"].sum()
        + EXTRA_SECONDS["repeated_inference"]
    )

    unclassified = logs.loc[logs["stage"] == "unclassified"]
    if not unclassified.empty:
        print("\n[WARNING] These components were not assigned to a stage:")
        cols = [c for c in ["run_id", "component", "condition", "elapsed_s"] if c in unclassified.columns]
        print(unclassified[cols].to_string(index=False))
        print("Review these rows and update classify_row() if they are genuine fits.")

    rows = []
    for key, label in STAGE_LABELS.items():
        count, minutes_each = STILL_TO_RUN[key]
        remaining_seconds = float(count) * float(minutes_each) * 60
        used_seconds = used[key]
        rows.append({
            "stage": label,
            "used_so_far_seconds": round(used_seconds, 3),
            "used_so_far": format_time(used_seconds),
            "still_to_run_count": int(count),
            "estimated_minutes_each": float(minutes_each),
            "still_to_run_seconds": round(remaining_seconds, 3),
            "still_to_run": format_time(remaining_seconds),
            "projected_total_seconds": round(used_seconds + remaining_seconds, 3),
            "projected_total": format_time(used_seconds + remaining_seconds),
        })

    total_used = sum(used.values())
    total_remaining = sum(
        float(count) * float(minutes_each) * 60
        for count, minutes_each in STILL_TO_RUN.values()
    )
    rows.append({
        "stage": "TOTAL",
        "used_so_far_seconds": round(total_used, 3),
        "used_so_far": format_time(total_used),
        "still_to_run_count": "",
        "estimated_minutes_each": "",
        "still_to_run_seconds": round(total_remaining, 3),
        "still_to_run": format_time(total_remaining),
        "projected_total_seconds": round(total_used + total_remaining, 3),
        "projected_total": format_time(total_used + total_remaining),
    })

    summary = pd.DataFrame(rows)
    summary_path = OUTPUT_DIR / "checkpoint_compute_summary.csv"
    merged_path = OUTPUT_DIR / "checkpoint_compute_merged_runlog.csv"

    summary.to_csv(summary_path, index=False)
    logs.to_csv(merged_path, index=False)

    print("\n========== CHECKPOINT COMPUTE SUMMARY ==========")
    print(summary[["stage", "used_so_far", "still_to_run", "projected_total"]].to_string(index=False))
    print("\nTotal measured time:", format_time(total_used))
    print("24-hour budget used: {:.2f}%".format(total_used / (24 * 3600) * 100))
    print("\nSaved:")
    print(summary_path)
    print(merged_path)

    if used["preprocessing"] == 0:
        print("\n[NOTE] No measured preprocessing duration is present in run logs or EXTRA_SECONDS.")
    if used["repeated_inference"] == 0:
        print("[NOTE] No measured repeated-inference duration is present in run logs or EXTRA_SECONDS.")
    print("[NOTE] Only enter genuine measured durations as used_so_far. Put estimates in STILL_TO_RUN.")

if __name__ == "__main__":
    main()
