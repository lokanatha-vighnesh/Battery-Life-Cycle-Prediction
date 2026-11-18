import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    CORRECTED_PREPROCESSING_ROOT,
    ELASTIC_NET_RESULTS_ROOT,
    HORIZONS,
    SEED,
)
from run_logging import append_runlog

ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
L1_RATIOS = [0.5]
OUTPUT = ELASTIC_NET_RESULTS_ROOT


def load(horizon, split):
    with np.load(
        CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_{split}.npz",
        allow_pickle=True,
    ) as z:
        if "elastic_features" not in z:
            raise ValueError(
                f"Corrected elastic-net features missing for horizon {horizon}. "
                "Rebuild preprocessing before fitting."
            )
        return {
            "X": z["elastic_features"].astype(float),
            "y": z["y"].astype(float).reshape(-1),
            "ids": z["ids"].astype(str),
        }


def metrics(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAPE_percent": float(np.mean(np.abs((y - pred) / y)) * 100),
    }


search_rows = []
run_rows = []
OUTPUT.mkdir(parents=True, exist_ok=True)
for horizon in HORIZONS:
    train = load(horizon, "train")
    val = load(horizon, "val")
    started = time.perf_counter()
    best = None

    for alpha in ALPHAS:
        for l1_ratio in L1_RATIOS:
            candidate = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(
                    alpha=alpha,
                    l1_ratio=l1_ratio,
                    max_iter=100000,
                    random_state=SEED,
                )),
            ])
            candidate.fit(train["X"], np.log(train["y"]))
            pred = np.exp(np.clip(candidate.predict(val["X"]), -20, 20))
            row = {
                "horizon_cycles": horizon,
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                **metrics(val["y"], pred),
            }
            search_rows.append(row)
            if best is None or row["RMSE"] < best["RMSE"]:
                best = {**row, "model": candidate}

    selected_model = best.pop("model")
    selected_pred = np.exp(
        np.clip(selected_model.predict(val["X"]), -20, 20)
    )
    pd.DataFrame({
        "sample_id": val["ids"],
        "y_true": val["y"],
        "y_pred": selected_pred,
        "residual": val["y"] - selected_pred,
    }).to_csv(OUTPUT / f"elastic_net_{horizon}_val_predictions.csv", index=False)

    selected_model.fit(train["X"], np.log(train["y"]))
    elapsed = time.perf_counter() - started
    joblib.dump(selected_model, OUTPUT / f"elastic_net_{horizon}.joblib")

    run_rows.append({
        "run_id": str(uuid.uuid4()),
        "date": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "component": "Elastic-Net",
        "condition": (
            f"horizon={horizon};6_candidates;l1_ratio=0.5;training_only;"
            "selection=validation_RMSE;test_scoring=disabled"
        ),
        "seed": SEED,
        "n_train": len(train["y"]),
        "n_refit_train_val": 0,
        "elapsed_s": elapsed,
        "val_metric": "RMSE_cycles",
        "val_value": best["RMSE"],
        "test_scored": False,
        "candidate_fits": len(ALPHAS) * len(L1_RATIOS),
        "refit_fits": 1,
    })

pd.DataFrame(search_rows).to_csv(OUTPUT / "elastic_net_validation_search.csv", index=False)
append_runlog(run_rows)
print("Corrected elastic-net fits completed for horizons 10, 30, and 100.")
print("No test predictions were generated.")
