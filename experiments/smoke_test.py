import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from config import CORRECTED_PREPROCESSING_ROOT, SEED
from neural_models import build_model


def load_training_subset(horizon, count=2):
    with np.load(
        CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_train.npz",
        allow_pickle=True,
    ) as arrays:
        return {
            key: arrays[key][:count].astype(np.float32)
            for key in ("delta", "summary", "image", "y")
        }


def smoke_model(name, horizon, image=False):
    data = load_training_subset(horizon)
    model = build_model(name, data["summary"].shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    target = torch.tensor(np.log(data["y"]), dtype=torch.float32)
    optimizer.zero_grad()
    if image:
        features = torch.tensor(data["image"], dtype=torch.float32)
        if features.ndim == 3:
            features = features.unsqueeze(1)
        prediction = model(features)
    else:
        delta = torch.tensor(data["delta"], dtype=torch.float32)
        summary = torch.tensor(data["summary"], dtype=torch.float32)
        prediction = model(delta, summary)
    loss = nn.MSELoss()(prediction.reshape(-1), target.reshape(-1))
    loss.backward()
    optimizer.step()
    if not torch.isfinite(prediction).all():
        raise RuntimeError(f"{name} produced non-finite smoke predictions.")

    model.eval()
    with torch.no_grad():
        if image:
            model(torch.tensor(data["image"], dtype=torch.float32)[:2])
        else:
            model(torch.tensor(data["delta"][:2], dtype=torch.float32),
                  torch.tensor(data["summary"][:2], dtype=torch.float32))


def smoke_elastic_net():
    data = load_training_subset(10, count=8)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=SEED)),
    ])
    model.fit(data["delta"], np.log(data["y"]))
    prediction = model.predict(data["delta"])
    if not np.isfinite(prediction).all():
        raise RuntimeError("Elastic-Net produced non-finite smoke predictions.")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    started = time.perf_counter()
    smoke_elastic_net()
    smoke_model("no_attention", 10)
    smoke_model("cnn_2d", 100, image=True)
    smoke_model("temporal_attention", 100)
    elapsed = time.perf_counter() - started
    print(f"Real-cell sample: 8 elastic-net training rows; 2 rows per neural component.")
    print(f"Smoke elapsed time: {elapsed:.3f} seconds.")
    print("Real-component smoke test passed on training-cell subsets.")
    print("It loaded no validation or test partition and saved no fit artifacts.")


if __name__ == "__main__":
    main()
