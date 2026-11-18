import numpy as np
import pandas as pd

from config import ELASTIC_NET_RESULTS_ROOT, NEURAL_RESULTS_ROOT, BOOTSTRAP_RESULTS_ROOT


HORIZONS = (10, 30, 100)
N_DRAWS = 1000
SEED = 22


def load_pair(horizon):
    elastic = pd.read_csv(
        ELASTIC_NET_RESULTS_ROOT / f"elastic_net_{horizon}_val_predictions.csv"
    ).sort_values("sample_id").reset_index(drop=True)
    cnn = pd.read_csv(
        NEURAL_RESULTS_ROOT / f"no_attention_{horizon}_val_predictions.csv"
    ).sort_values("sample_id").reset_index(drop=True)
    if not np.array_equal(elastic["sample_id"].astype(str), cnn["sample_id"].astype(str)):
        raise ValueError(f"Validation IDs do not pair at horizon {horizon}.")
    if not np.allclose(elastic["y_true"], cnn["y_true"]):
        raise ValueError(f"Validation targets differ at horizon {horizon}.")
    return elastic, cnn


def main():
    rng = np.random.default_rng(SEED)
    pairs = {horizon: load_pair(horizon) for horizon in HORIZONS}
    ids = next(iter(pairs.values()))[0]["sample_id"].astype(str).to_numpy()
    n_cells = len(ids)
    draws = [rng.integers(0, n_cells, size=n_cells) for _ in range(N_DRAWS)]
    summary_rows = []
    draw_rows = []

    for horizon, (elastic, cnn) in pairs.items():
        y = elastic["y_true"].to_numpy(dtype=float)
        elastic_pred = elastic["y_pred"].to_numpy(dtype=float)
        cnn_pred = cnn["y_pred"].to_numpy(dtype=float)
        elastic_rmse = []
        cnn_rmse = []
        differences = []
        for draw_number, indices in enumerate(draws, start=1):
            e = float(np.sqrt(np.mean((y[indices] - elastic_pred[indices]) ** 2)))
            c = float(np.sqrt(np.mean((y[indices] - cnn_pred[indices]) ** 2)))
            elastic_rmse.append(e)
            cnn_rmse.append(c)
            differences.append(c - e)
            draw_rows.append({
                "horizon_cycles": horizon,
                "draw": draw_number,
                "seed": SEED,
                "elastic_net_RMSE": e,
                "no_attention_cnn_RMSE": c,
                "paired_difference_cnn_minus_elastic_net": c - e,
                "partition": "validation",
            })

        lo_e, hi_e = np.quantile(elastic_rmse, [0.025, 0.975])
        lo_c, hi_c = np.quantile(cnn_rmse, [0.025, 0.975])
        lo_d, hi_d = np.quantile(differences, [0.025, 0.975])
        summary_rows.append({
            "horizon_cycles": horizon,
            "partition": "validation",
            "n_cells": n_cells,
            "elastic_net_RMSE": float(np.sqrt(np.mean((y - elastic_pred) ** 2))),
            "elastic_net_RMSE_CI_2.5": lo_e,
            "elastic_net_RMSE_CI_97.5": hi_e,
            "no_attention_cnn_RMSE": float(np.sqrt(np.mean((y - cnn_pred) ** 2))),
            "no_attention_cnn_RMSE_CI_2.5": lo_c,
            "no_attention_cnn_RMSE_CI_97.5": hi_c,
            "paired_difference_cnn_minus_elastic_net": float(
                np.sqrt(np.mean((y - cnn_pred) ** 2))
                - np.sqrt(np.mean((y - elastic_pred) ** 2))
            ),
            "difference_CI_2.5": lo_d,
            "difference_CI_97.5": hi_d,
            "n_paired_bootstrap_draws": N_DRAWS,
            "seed": SEED,
            "resampling": "same_validation_cell_IDs_for_both_models_and_all_horizons",
        })

    BOOTSTRAP_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(draw_rows).to_csv(
        BOOTSTRAP_RESULTS_ROOT / "validation_paired_bootstrap_1000_draws.csv",
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        BOOTSTRAP_RESULTS_ROOT / "validation_paired_bootstrap_summary.csv",
        index=False,
    )
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
