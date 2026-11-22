import uuid

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    CORRECTED_PREPROCESSING_ROOT,
    ELASTIC_NET_RESULTS_ROOT,
    FUSION_RESULTS_ROOT,
    NEURAL_RESULTS_ROOT,
    PROJECT_ROOT,
    RUN_LOG_ROOT,
)
from final_lock import verify_final_lock
from neural_models import build_model
from run_logging import append_runlog


FINAL_TEST_ROOT = PROJECT_ROOT / "experiments" / "results" / "final_test"
TEST_ARRAYS = PROJECT_ROOT / "data" / "processed" / "final_test"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_test(horizon):
    path = TEST_ARRAYS / f"normalized_{horizon}_test.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing locked final test arrays {path}; run build_final_test_arrays.py first."
        )
    with np.load(path, allow_pickle=True) as arrays:
        return {
            "delta": arrays["delta"].astype(np.float32),
            "summary": arrays["summary"].astype(np.float32),
            "image": arrays["image"].astype(np.float32),
            "elastic_features": arrays["elastic_features"].astype(np.float32),
            "y": arrays["y"].astype(np.float32).reshape(-1),
            "ids": arrays["ids"].astype(str),
        }


def metric_row(model_name, horizon, ids, y, prediction, scored_at, lock_id):
    return {
        "model": model_name,
        "horizon_cycles": horizon,
        "n_test_cells": len(ids),
        "MAE": float(mean_absolute_error(y, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y, prediction))),
        "MAPE_percent": float(np.mean(np.abs((y - prediction) / y)) * 100),
        "R2": float(r2_score(y, prediction)),
        "scored_at": scored_at,
        "lock_id": lock_id,
        "test_had_been_inspected_before_final_evaluation": True,
    }


def save_prediction(model_slug, horizon, ids, y, prediction):
    pd.DataFrame({
        "sample_id": ids,
        "y_true": y,
        "y_pred": prediction,
        "residual": y - prediction,
    }).to_csv(
        FINAL_TEST_ROOT / f"{model_slug}_{horizon}_test_predictions.csv",
        index=False,
    )


def predict_neural(name, horizon, data, image=False):
    model = build_model(name, data["summary"].shape[-1]).to(DEVICE)
    checkpoint = torch.load(
        NEURAL_RESULTS_ROOT / f"{name}_{horizon}.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        if image:
            inputs = torch.as_tensor(data["image"], dtype=torch.float32, device=DEVICE)
            output = model(inputs)
        else:
            delta = torch.as_tensor(data["delta"], dtype=torch.float32, device=DEVICE)
            summary = torch.as_tensor(data["summary"], dtype=torch.float32, device=DEVICE)
            output = model(delta, summary)
    return np.exp(np.clip(output.cpu().numpy().reshape(-1), -20, 20))


def historical_rows():
    legacy = PROJECT_ROOT / "results" / "previous_runs" / "original_results"
    locations = [
        legacy / "baselines" / "mean_life_metrics.csv",
        legacy / "baselines" / "elastic_net_metrics.csv",
        legacy / "deep_learning" / "no_attention_test_metrics.csv",
        legacy / "deep_learning" / "cnn_2d_test_metrics.csv",
        legacy / "deep_learning" / "temporal_attention_test_metrics.csv",
        legacy / "deep_learning" / "fusion_test_metrics.csv",
    ]
    rows = []
    for path in locations:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if "split" in frame.columns:
            frame = frame[frame["split"].astype(str).str.lower() == "test"]
        for row in frame.to_dict("records"):
            rows.append({
                "status": "historical_test_scored",
                "model": row.get("model", path.stem),
                "horizon_cycles": row.get("horizon_cycles"),
                "n_test_cells": row.get("n_samples"),
                "MAE": row.get("MAE"),
                "RMSE": row.get("RMSE"),
                "MAPE_percent": row.get("MAPE_percent"),
                "R2": row.get("R2"),
                "scored_at": "2026-11-04 (archived run log)",
                "commit": "not recorded in archived run log",
                "test_had_been_inspected_before_final_evaluation": True,
            })
    return rows


def main():
    lock_id, manifest = verify_final_lock()
    if FINAL_TEST_ROOT.exists() and any(FINAL_TEST_ROOT.iterdir()):
        raise FileExistsError(
            f"Final test evaluation already exists; refusing to score again: {FINAL_TEST_ROOT}"
        )
    final_runlog_path = RUN_LOG_ROOT / "T04_I3_final_test_runlog.csv"
    if final_runlog_path.exists():
        raise FileExistsError(
            f"Final test runlog already exists; refusing to overwrite it: {final_runlog_path}"
        )
    if not TEST_ARRAYS.is_dir():
        raise FileNotFoundError("Final test arrays are absent; run the gated builder first.")

    weight = float(manifest["choices"]["selected_fusion_weight"])
    scored_at = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
    FINAL_TEST_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    run_log = []

    for horizon in (10, 30, 100):
        data = load_test(horizon)
        y = data["y"].astype(float)
        ids = data["ids"]

        with np.load(
            CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_train.npz",
            allow_pickle=True,
        ) as train:
            mean_prediction = np.full(len(y), float(np.mean(train["y"])))
        candidates = [("Mean-life", "mean_life", mean_prediction)]

        enet = joblib.load(ELASTIC_NET_RESULTS_ROOT / f"elastic_net_{horizon}.joblib")
        enet_prediction = np.exp(
            np.clip(enet.predict(data["elastic_features"]), -20, 20)
        )
        candidates.append(("Elastic-Net", "elastic_net", enet_prediction))

        no_attention = predict_neural("no_attention", horizon, data)
        candidates.append(("No-attention 1-D CNN", "no_attention_1d_cnn", no_attention))

        if horizon == 100:
            candidates.append((
                "2-D CNN",
                "cnn_2d",
                predict_neural("cnn_2d", horizon, data, image=True),
            ))
            candidates.append((
                "Temporal-attention 1-D CNN",
                "temporal_attention",
                predict_neural("temporal_attention", horizon, data),
            ))
            fusion_prediction = weight * no_attention + (1.0 - weight) * enet_prediction
            candidates.append(("Elastic-Net + no-attention fusion", "fusion", fusion_prediction))

        for name, slug, prediction in candidates:
            prediction = np.asarray(prediction, dtype=float)
            if len(prediction) != len(y) or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid test predictions for {name}/{horizon}.")
            save_prediction(slug, horizon, ids, y, prediction)
            rows.append(metric_row(name, horizon, ids, y, prediction, scored_at, lock_id))
            run_log.append({
                "run_id": str(uuid.uuid4()),
                "date": scored_at,
                "lock_id": lock_id,
                "component": name,
                "condition": f"horizon={horizon};locked_final_evaluation",
                "elapsed_s": "",
                "test_scored": "yes",
                "test_had_been_inspected_before_final_evaluation": True,
            })

    final_metrics = pd.DataFrame(rows)
    final_metrics.insert(0, "status", "final_test_scored")
    final_metrics.to_csv(FINAL_TEST_ROOT / "final_test_metrics.csv", index=False)
    final_report_rows = [
        {"status": "final_test_scored", **row}
        for row in rows
    ]
    pd.DataFrame(historical_rows() + final_report_rows).to_csv(
        FINAL_TEST_ROOT / "historical_vs_final_test_report.csv", index=False
    )
    RUN_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(run_log).to_csv(final_runlog_path, index=False)
    append_runlog(run_log)
    print(final_metrics[["model", "horizon_cycles", "MAE", "RMSE"]].to_string(index=False))
    print("Final test scoring completed once. Do not tune afterward.")


if __name__ == "__main__":
    main()
