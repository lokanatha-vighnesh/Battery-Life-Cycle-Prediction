import hashlib
import math
from pathlib import Path

import pandas as pd

from config import PROJECT_ROOT


SOURCE_SPLIT = PROJECT_ROOT / "I3_cell_split.csv"
TARGET_FILE = PROJECT_ROOT / "I3_cycle_life_targets.csv"
OUTPUT = PROJECT_ROOT / "experiments" / "results" / "corrected_preprocessing"


def main():
    split = pd.read_csv(SOURCE_SPLIT, dtype=str)
    targets = pd.read_csv(TARGET_FILE, dtype=str)
    for frame in (split, targets):
        frame["cell"] = frame["cell"].str.strip().str.lower()
        frame["start_batch"] = pd.to_datetime(frame["start_batch"]).dt.strftime("%Y-%m-%d")
        frame["part"] = frame["part"].str.strip().str.lower()

    merged = split.merge(
        targets[["cell", "start_batch", "cycle_life_target"]],
        on=["cell", "start_batch"],
        how="left",
        validate="one_to_one",
    )
    if merged["cycle_life_target"].isna().any():
        raise ValueError("Issued target missing for one or more cells.")

    batch_summaries = []
    for batch, group in merged.groupby("start_batch", sort=True):
        ordered_ids = sorted(
            group["cell"].tolist(),
            key=lambda cell_id: hashlib.sha256(
                f"22|{cell_id.lower()}".encode("utf-8")
            ).hexdigest(),
        )
        n_train = math.floor(0.60 * len(ordered_ids))
        n_val = math.floor(0.20 * len(ordered_ids))
        hash_parts = {
            cell_id: (
                "train" if index < n_train
                else "val" if index < n_train + n_val
                else "test"
            )
            for index, cell_id in enumerate(ordered_ids)
        }
        merged.loc[group.index, "hash_rule_part"] = group["cell"].map(hash_parts)
        differences = int(
            (group["part"].to_numpy() != group["cell"].map(hash_parts).to_numpy()).sum()
        )
        counts = group["cell"].map(hash_parts).value_counts()
        batch_summaries.append({
            "start_batch": batch,
            "n_cells": len(group),
            "hash_train": int(counts.get("train", 0)),
            "hash_val": int(counts.get("val", 0)),
            "hash_test": int(counts.get("test", 0)),
            "issued_train": int((group["part"] == "train").sum()),
            "issued_val": int((group["part"] == "val").sum()),
            "issued_test": int((group["part"] == "test").sum()),
            "different_from_issued": differences,
        })

    merged["matches_issued"] = merged["part"] == merged["hash_rule_part"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cell_columns = [
        "cell", "start_batch", "records", "cycles_listed",
        "hash_rule_part", "part", "cycle_life_target", "matches_issued",
    ]
    merged[cell_columns].rename(columns={
        "hash_rule_part": "part",
        "part": "issued_part",
    }).to_csv(OUTPUT / "T04_I3_cells.csv", index=False)
    summary = pd.DataFrame(batch_summaries)
    total = {column: summary[column].sum() for column in summary.columns if column != "start_batch"}
    total["start_batch"] = "TOTAL"
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
    summary.to_csv(OUTPUT / "T04_I3_split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Total assignment differences: {int(summary.iloc[-1]['different_from_issued'])}")


if __name__ == "__main__":
    main()
