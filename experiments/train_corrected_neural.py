import copy
import random
import time
import uuid

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    CORRECTED_PREPROCESSING_ROOT,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MAX_EPOCHS,
    NEURAL_RESULTS_ROOT,
    SEED,
    WEIGHT_DECAY,
)
from neural_models import BatteryDataset, build_model
from run_logging import append_runlog


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(min(14, torch.get_num_threads()))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(horizon, split):
    path = CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=True) as arrays:
        return {
            "delta": arrays["delta"].astype(np.float32),
            "summary": arrays["summary"].astype(np.float32),
            "image": arrays["image"].astype(np.float32),
            "y": arrays["y"].astype(np.float32).reshape(-1),
            "ids": arrays["ids"].astype(str),
        }


def score(y, prediction):
    return {
        "MAE": float(mean_absolute_error(y, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y, prediction))),
        "MAPE_percent": float(np.mean(np.abs((y - prediction) / y)) * 100),
        "R2": float(r2_score(y, prediction)),
    }


def make_loader(data, image, shuffle):
    return DataLoader(
        BatteryDataset(data, image=image),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )


def predict(model, data, image):
    model.eval()
    predictions = []
    actual = []
    with torch.no_grad():
        for batch in make_loader(data, image, shuffle=False):
            if image:
                x, y = batch
                output = model(x.to(DEVICE))
            else:
                delta, summary, y = batch
                output = model(delta.to(DEVICE), summary.to(DEVICE))
            predictions.extend(output.detach().cpu().numpy().reshape(-1))
            actual.extend(y.numpy().reshape(-1))
    y = np.exp(np.asarray(actual, dtype=float))
    pred = np.exp(np.clip(np.asarray(predictions, dtype=float), -20, 20))
    return y, pred


def fit_one(model_name, horizon, kind="standard"):
    train_data = load_data(horizon, "train")
    val_data = load_data(horizon, "val")
    image = kind == "image"
    set_seed(SEED)
    model = build_model(model_name, train_data["summary"].shape[-1]).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    loss_fn = nn.MSELoss()
    train_loader = make_loader(train_data, image, shuffle=True)
    best_rmse = np.inf
    best_state = None
    best_epoch = 0
    wait = 0
    history = []
    started = time.perf_counter()
    cpu_started = time.process_time()
    timed_out = False

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            if image:
                x, target = batch
                output = model(x.to(DEVICE))
            else:
                delta, summary, target = batch
                output = model(delta.to(DEVICE), summary.to(DEVICE))
            target = target.to(DEVICE)
            loss = loss_fn(output.reshape(-1), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))

        y_val, pred_val = predict(model, val_data, image)
        val_metrics = score(y_val, pred_val)
        scheduler.step(val_metrics["RMSE"])
        history.append({
            "epoch": epoch,
            "train_log_mse": float(np.mean(losses)),
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if val_metrics["RMSE"] < best_rmse:
            best_rmse = val_metrics["RMSE"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"{model_name} {horizon}: epoch={epoch}, val RMSE={val_metrics['RMSE']:.3f}")
        if wait >= EARLY_STOPPING_PATIENCE:
            break
        if time.perf_counter() - started >= 15 * 60:
            timed_out = True
            break

    if best_state is None:
        raise RuntimeError(f"No best checkpoint produced for {model_name}/{horizon}.")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    cpu_seconds = time.process_time() - cpu_started
    name = f"{model_name}_{horizon}"

    NEURAL_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "best_val_rmse": best_rmse,
        "model_name": name,
        "seed": SEED,
    }, NEURAL_RESULTS_ROOT / f"{name}.pth")
    history_df = pd.DataFrame(history)
    history_df.to_csv(NEURAL_RESULTS_ROOT / f"{name}_history.csv", index=False)

    y_val, pred_val = predict(model, val_data, image)
    pd.DataFrame({
        "sample_id": val_data["ids"],
        "y_true": y_val,
        "y_pred": pred_val,
        "residual": y_val - pred_val,
    }).to_csv(NEURAL_RESULTS_ROOT / f"{name}_val_predictions.csv", index=False)
    val_metrics = score(y_val, pred_val)

    run_row = {
        "run_id": str(uuid.uuid4()),
        "date": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "component": model_name,
        "condition": (
            f"horizon={horizon};batch_size={BATCH_SIZE};lr={LEARNING_RATE};"
            "max_epochs=300;patience=35;test_scoring=disabled"
        ),
        "seed": SEED,
        "n_train": len(train_data["y"]),
        "epochs": len(history),
        "updates": len(history) * int(np.ceil(len(train_data["y"]) / BATCH_SIZE)),
        "stop_reason": (
            "15_minute_check" if timed_out
            else "early_stopping" if len(history) < MAX_EPOCHS
            else "max_epochs"
        ),
        "elapsed_s": elapsed,
        "cpu_s": cpu_seconds,
        "peak_mem_mb": "",
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "val_metric": "RMSE_cycles",
        "val_value": val_metrics["RMSE"],
        "best_epoch": best_epoch,
        "test_scored": False,
    }
    append_runlog(run_row)
    return {
        "model": model_name,
        "horizon_cycles": horizon,
        "best_epoch": best_epoch,
        **val_metrics,
        "elapsed_s": elapsed,
    }


def main():
    specs = [
        ("no_attention", 10, "standard"),
        ("no_attention", 30, "standard"),
        ("no_attention", 100, "standard"),
        ("cnn_2d", 100, "image"),
        ("temporal_attention", 100, "standard"),
    ]
    results = [fit_one(*spec) for spec in specs]
    pd.DataFrame(results).to_csv(
        NEURAL_RESULTS_ROOT / "corrected_validation_metrics.csv", index=False
    )
    print(pd.DataFrame(results).to_string(index=False))
    print("All five corrected fits used only training/validation data.")


if __name__ == "__main__":
    main()
