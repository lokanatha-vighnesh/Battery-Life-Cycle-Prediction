import pandas as pd

from config import RUN_LOG_ROOT


def append_runlog(rows):
    log_path = RUN_LOG_ROOT / "T04_I3_runlog.csv"
    RUN_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, dict):
        rows = [rows]
    new_rows = pd.DataFrame(rows)
    if log_path.is_file():
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, new_rows], ignore_index=True, sort=False)
    else:
        combined = new_rows
    if "run_id" in combined.columns and combined["run_id"].duplicated().any():
        raise ValueError("Duplicate run_id in T04_I3_runlog.csv.")
    combined.to_csv(log_path, index=False)
