import pandas as pd

from config import COMPACT_ROOT, PROJECT_ROOT


OUTPUT = PROJECT_ROOT / "experiments" / "results" / "corrected_preprocessing"
HORIZONS = (10, 30, 100)


def main():
    split = pd.read_csv(PROJECT_ROOT / "I3_cell_split.csv", dtype=str)
    split["cell"] = split["cell"].str.strip().str.lower()
    split["start_batch"] = pd.to_datetime(split["start_batch"]).dt.strftime("%Y-%m-%d")
    continuing = split[split["records"].fillna("").str.contains(r"\+", regex=True)].copy()
    targets = pd.read_csv(PROJECT_ROOT / "I3_cycle_life_targets.csv", dtype=str)
    targets["cell"] = targets["cell"].str.strip().str.lower()
    targets["start_batch"] = pd.to_datetime(targets["start_batch"]).dt.strftime("%Y-%m-%d")
    targets["cycle_life_target"] = pd.to_numeric(targets["cycle_life_target"], errors="raise")
    continuing = continuing.merge(
        targets[["cell", "start_batch", "cycle_life_target"]],
        on=["cell", "start_batch"],
        how="left",
        validate="one_to_one",
    )
    rows = []
    for horizon in HORIZONS:
        for part in ("train", "val"):
            path = (
                COMPACT_ROOT / "split_files" / f"{horizon}_cycles_split"
                / f"cycles_{horizon}_{part}.csv"
            )
            frame = pd.read_csv(path)
            cycle_col = next(
                (col for col in ("cycle_index", "cycle") if col in frame.columns),
                None,
            )
            if cycle_col is None:
                raise ValueError(f"No cycle-index column in {path}")
            frame["barcode"] = frame["barcode"].astype(str).str.strip().str.lower()
            frame[cycle_col] = pd.to_numeric(frame[cycle_col], errors="coerce")
            for record in continuing[continuing["part"] == part].itertuples(index=False):
                group = frame[frame["barcode"] == record.cell]
                selected = group[group[cycle_col] <= horizon]
                cycle_values = selected[cycle_col].dropna()
                rows.append({
                    "cell": record.cell,
                    "start_batch": record.start_batch,
                    "records": record.records,
                    "part": part,
                    "horizon_cycles": horizon,
                    "first_cycle_number": (
                        int(cycle_values.min()) if not cycle_values.empty else ""
                    ),
                    "cycle_count_at_or_below_horizon": int(cycle_values.nunique()),
                    "cycle_life_target": record.cycle_life_target,
                })
    result = pd.DataFrame(rows)
    if result["cycle_life_target"].isna().any():
        raise ValueError("A continuing cell has no issued target.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "continuing_cell_cycle_evidence.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
