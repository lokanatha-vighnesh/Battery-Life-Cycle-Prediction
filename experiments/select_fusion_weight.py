import time
import uuid

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from config import (
    ELASTIC_NET_RESULTS_ROOT,
    FUSION_RESULTS_ROOT,
    NEURAL_RESULTS_ROOT,
)
from run_logging import append_runlog


HORIZON = 100
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main():
    started = time.perf_counter()
    cpu_started = time.process_time()
    enet = pd.read_csv(
        ELASTIC_NET_RESULTS_ROOT / f"elastic_net_{HORIZON}_val_predictions.csv"
    ).sort_values("sample_id").reset_index(drop=True)
    cnn = pd.read_csv(
        NEURAL_RESULTS_ROOT / f"no_attention_{HORIZON}_val_predictions.csv"
    ).sort_values("sample_id").reset_index(drop=True)
    if not np.array_equal(enet["sample_id"].astype(str), cnn["sample_id"].astype(str)):
        raise ValueError("Elastic-Net and CNN validation IDs do not align.")
    if not np.allclose(enet["y_true"], cnn["y_true"]):
        raise ValueError("Elastic-Net and CNN validation targets differ.")

    y = enet["y_true"].to_numpy(dtype=float)
    enet_pred = enet["y_pred"].to_numpy(dtype=float)
    cnn_pred = cnn["y_pred"].to_numpy(dtype=float)
    rows = []
    for cnn_weight in WEIGHTS:
        prediction = cnn_weight * cnn_pred + (1.0 - cnn_weight) * enet_pred
        rows.append({
            "cnn_weight": cnn_weight,
            "elastic_net_weight": 1.0 - cnn_weight,
            "val_RMSE": float(np.sqrt(mean_squared_error(y, prediction))),
        })
    best_rmse = min(row["val_RMSE"] for row in rows)
    tied = [row for row in rows if np.isclose(row["val_RMSE"], best_rmse)]
    selected = min(tied, key=lambda row: (abs(row["cnn_weight"] - 0.5), row["cnn_weight"]))
    FUSION_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FUSION_RESULTS_ROOT / "validation_weight_search.csv", index=False)
    pd.DataFrame([selected]).to_csv(
        FUSION_RESULTS_ROOT / "validation_weight_selection.csv", index=False
    )
    prediction = (
        selected["cnn_weight"] * cnn_pred
        + selected["elastic_net_weight"] * enet_pred
    )
    pd.DataFrame({
        "sample_id": enet["sample_id"],
        "y_true": y,
        "y_pred": prediction,
        "residual": y - prediction,
    }).to_csv(
        FUSION_RESULTS_ROOT / "fusion_100_val_predictions.csv", index=False
    )
    append_runlog({
        "run_id": str(uuid.uuid4()),
        "date": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "component": "validation_evaluation",
        "condition": "100_cycle_fusion_weight_selection;validation_only",
        "elapsed_s": time.perf_counter() - started,
        "cpu_s": time.process_time() - cpu_started,
        "test_scored": False,
    })
    print("Selected 100-cycle validation fusion:", selected)


if __name__ == "__main__":
    main()
