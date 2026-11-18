import pandas as pd

from config import PROJECT_ROOT, RUN_LOG_ROOT


ORIGINAL_RUNLOG = PROJECT_ROOT / "results" / "previous_runs" / "22AIE304_runlog.csv"
CORRECTED_RUNLOG = RUN_LOG_ROOT / "T04_I3_runlog.csv"
OUTPUT = PROJECT_ROOT / "T04_I3_runlog.csv"


def main():
    frames = []
    for path in (ORIGINAL_RUNLOG, CORRECTED_RUNLOG):
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        if "run_id" not in frame.columns:
            raise ValueError(f"{path.name} has no run_id field.")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    if combined["run_id"].duplicated().any():
        duplicates = combined.loc[combined["run_id"].duplicated(), "run_id"].tolist()
        raise ValueError(f"Duplicate run IDs in merged log: {duplicates}")
    combined.to_csv(OUTPUT, index=False)
    combined.to_csv(RUN_LOG_ROOT / "T04_I3_runlog_complete.csv", index=False)
    print(f"Combined {len(combined)} dated and historical rows -> {OUTPUT}")
    print("Historical test-scored runs remain marked as such.")


if __name__ == "__main__":
    main()
