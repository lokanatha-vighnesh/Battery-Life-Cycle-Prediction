import numpy as np
import pandas as pd

from config import PROJECT_ROOT
from final_lock import verify_final_lock


FINAL_TEST_ROOT = PROJECT_ROOT / "experiments" / "results" / "final_test"
OUTPUT = PROJECT_ROOT / "experiments" / "results" / "bootstrap"
HORIZONS = (10, 30, 100)
N_DRAWS = 1000
SEED = 22
MODEL_FILES = {
    "Elastic-Net": "elastic_net",
    "No-attention 1-D CNN": "no_attention_1d_cnn",
}


def load_pair(horizon):
    pair = {}
    for model, slug in MODEL_FILES.items():
        path = FINAL_TEST_ROOT / f"{slug}_{horizon}_test_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Final prediction file missing: {path}")
        frame = pd.read_csv(path).sort_values("sample_id").reset_index(drop=True)
        pair[model] = frame
    enet, cnn = pair["Elastic-Net"], pair["No-attention 1-D CNN"]
    if not np.array_equal(enet["sample_id"].astype(str), cnn["sample_id"].astype(str)):
        raise ValueError(f"Test cell IDs do not pair at horizon {horizon}.")
    if not np.allclose(enet["y_true"], cnn["y_true"]):
        raise ValueError(f"Test targets differ at horizon {horizon}.")
    return enet, cnn


def main():
    verify_final_lock()
    rng = np.random.default_rng(SEED)
    pairs = {horizon: load_pair(horizon) for horizon in HORIZONS}
    ids_by_horizon = {
        horizon: tuple(pair[0]["sample_id"].astype(str))
        for horizon, pair in pairs.items()
    }
    if len(set(ids_by_horizon.values())) != 1:
        raise ValueError("Held-out cell IDs differ across horizons.")
    n_cells = len(next(iter(ids_by_horizon.values())))
    draws = [rng.integers(0, n_cells, size=n_cells) for _ in range(N_DRAWS)]
    draw_rows = []
    summary_rows = []

    for horizon, (enet, cnn) in pairs.items():
        y = enet["y_true"].to_numpy(dtype=float)
        enet_pred = enet["y_pred"].to_numpy(dtype=float)
        cnn_pred = cnn["y_pred"].to_numpy(dtype=float)
        enet_rmse, cnn_rmse, difference = [], [], []
        for draw_number, sampled_ids in enumerate(draws, start=1):
            e = float(np.sqrt(np.mean((y[sampled_ids] - enet_pred[sampled_ids]) ** 2)))
            c = float(np.sqrt(np.mean((y[sampled_ids] - cnn_pred[sampled_ids]) ** 2)))
            enet_rmse.append(e)
            cnn_rmse.append(c)
            difference.append(c - e)
            draw_rows.append({
                "horizon_cycles": horizon,
                "draw": draw_number,
                "seed": SEED,
                "elastic_net_RMSE": e,
                "no_attention_cnn_RMSE": c,
                "paired_difference_cnn_minus_elastic_net": c - e,
            })

        lo_e, hi_e = np.quantile(enet_rmse, [0.025, 0.975])
        lo_c, hi_c = np.quantile(cnn_rmse, [0.025, 0.975])
        lo_d, hi_d = np.quantile(difference, [0.025, 0.975])
        summary_rows.append({
            "horizon_cycles": horizon,
            "n_test_cells": n_cells,
            "elastic_net_RMSE": float(np.sqrt(np.mean((y - enet_pred) ** 2))),
            "elastic_net_RMSE_CI_2.5": lo_e,
            "elastic_net_RMSE_CI_97.5": hi_e,
            "no_attention_cnn_RMSE": float(np.sqrt(np.mean((y - cnn_pred) ** 2))),
            "no_attention_cnn_RMSE_CI_2.5": lo_c,
            "no_attention_cnn_RMSE_CI_97.5": hi_c,
            "paired_difference_cnn_minus_elastic_net": float(
                np.sqrt(np.mean((y - cnn_pred) ** 2))
                - np.sqrt(np.mean((y - enet_pred) ** 2))
            ),
            "difference_CI_2.5": lo_d,
            "difference_CI_97.5": hi_d,
            "n_paired_bootstrap_draws": N_DRAWS,
            "seed": SEED,
            "resampling": "same_test_cell_IDs_for_both_models_and_all_horizons",
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(draw_rows).to_csv(OUTPUT / "paired_bootstrap_1000_draws.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUTPUT / "paired_bootstrap_summary.csv", index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
