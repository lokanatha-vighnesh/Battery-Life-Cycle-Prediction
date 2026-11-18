import time
import uuid

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import (
    CORRECTED_PREPROCESSING_ROOT,
    ELASTIC_NET_RESULTS_ROOT,
    NEURAL_RESULTS_ROOT,
    PROJECT_ROOT,
)
from run_logging import append_runlog


OUTPUT = PROJECT_ROOT / "experiments" / "results" / "horizon_sweep"
HORIZONS = (10, 30, 100)


def metrics(model, horizon, predictions):
    return {
        "model": model,
        "horizon_cycles": horizon,
        "n_validation_cells": len(predictions),
        "MAE": float(mean_absolute_error(predictions["y_true"], predictions["y_pred"])),
        "RMSE": float(np.sqrt(mean_squared_error(
            predictions["y_true"], predictions["y_pred"]
        ))),
    }


def main():
    started = time.perf_counter()
    cpu_started = time.process_time()
    rows = []
    for horizon in HORIZONS:
        enet_path = ELASTIC_NET_RESULTS_ROOT / f"elastic_net_{horizon}_val_predictions.csv"
        rows.append(metrics("Elastic-Net", horizon, pd.read_csv(enet_path)))

        with np.load(
            CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_train.npz",
            allow_pickle=True,
        ) as train:
            mean_life = float(np.mean(train["y"]))
        with np.load(
            CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_val.npz",
            allow_pickle=True,
        ) as val:
            y = val["y"].astype(float)
            mean_predictions = pd.DataFrame({
                "y_true": y,
                "y_pred": np.full(len(y), mean_life),
            })
        rows.append(metrics("Mean-life", horizon, mean_predictions))

        neural_path = NEURAL_RESULTS_ROOT / f"no_attention_{horizon}_val_predictions.csv"
        rows.append(metrics("No-attention 1-D CNN", horizon, pd.read_csv(neural_path)))
        if horizon == 100:
            for name, label in (
                ("cnn_2d_100", "2-D CNN"),
                ("temporal_attention_100", "Temporal attention"),
            ):
                rows.append(metrics(
                    label, horizon,
                    pd.read_csv(NEURAL_RESULTS_ROOT / f"{name}_val_predictions.csv"),
                ))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows).sort_values(["horizon_cycles", "model"])
    result.to_csv(OUTPUT / "validation_horizon_sweep.csv", index=False)
    append_runlog({
        "run_id": str(uuid.uuid4()),
        "date": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "component": "validation_evaluation",
        "condition": "corrected_validation_horizon_sweep;no_fit",
        "elapsed_s": time.perf_counter() - started,
        "cpu_s": time.process_time() - cpu_started,
        "test_scored": False,
    })
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
