import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import (
    CORRECTED_PREPROCESSING_ROOT,
    ELASTIC_NET_RESULTS_ROOT,
    FUSION_RESULTS_ROOT,
    NEURAL_RESULTS_ROOT,
    PROJECT_ROOT,
)


LOCK_PATH = PROJECT_ROOT / "experiments" / "final_choices.lock.json"
FINAL_TEST_ROOT = PROJECT_ROOT / "experiments" / "results" / "final_test"
FINAL_TEST_ARRAYS_ROOT = PROJECT_ROOT / "data" / "processed" / "final_test"
FINAL_RUNLOG_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "results"
    / "run_logs"
    / "T04_I3_final_test_runlog.csv"
)
LOCKED_FILES = [
    PROJECT_ROOT / "experiments" / "config.py",
    PROJECT_ROOT / "experiments" / "corrected_elastic_net.py",
    PROJECT_ROOT / "experiments" / "train_corrected_neural.py",
    PROJECT_ROOT / "experiments" / "neural_models.py",
    PROJECT_ROOT / "experiments" / "select_fusion_weight.py",
    PROJECT_ROOT / "experiments" / "build_corrected_preprocessing.py",
    PROJECT_ROOT / "experiments" / "build_final_test_arrays.py",
    PROJECT_ROOT / "experiments" / "evaluate_final_once.py",
    PROJECT_ROOT / "experiments" / "final_lock.py",
    PROJECT_ROOT / "experiments" / "lock_final_choices.py",
    PROJECT_ROOT / "experiments" / "run_logging.py",
    PROJECT_ROOT / "notebooks" / "image_preprocessing.ipynb",
    CORRECTED_PREPROCESSING_ROOT / "preprocessors.pkl",
    ELASTIC_NET_RESULTS_ROOT / "elastic_net_10.joblib",
    ELASTIC_NET_RESULTS_ROOT / "elastic_net_30.joblib",
    ELASTIC_NET_RESULTS_ROOT / "elastic_net_100.joblib",
    NEURAL_RESULTS_ROOT / "no_attention_10.pth",
    NEURAL_RESULTS_ROOT / "no_attention_30.pth",
    NEURAL_RESULTS_ROOT / "no_attention_100.pth",
    NEURAL_RESULTS_ROOT / "cnn_2d_100.pth",
    NEURAL_RESULTS_ROOT / "temporal_attention_100.pth",
    FUSION_RESULTS_ROOT / "validation_weight_selection.csv",
    PROJECT_ROOT / "I3_cell_split.csv",
    PROJECT_ROOT / "I3_cycle_life_targets.csv",
]
LOCKED_FILES.extend(
    CORRECTED_PREPROCESSING_ROOT / f"normalized_{horizon}_{split}.npz"
    for horizon in (10, 30, 100)
    for split in ("train", "val")
)
LOCKED_FILES.extend(
    PROJECT_ROOT
    / "data"
    / "compact"
    / "split_files"
    / f"{horizon}_cycles_split"
    / f"cycles_{horizon}_{split}.csv"
    for horizon in (10, 30, 100)
    for split in ("train", "val", "test")
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_lock_id(manifest):
    payload = {key: value for key, value in manifest.items() if key != "lock_id"}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh the content lock before final scores exist.",
    )
    args = parser.parse_args()
    if LOCK_PATH.exists() and not args.refresh:
        raise FileExistsError(f"Choices are already locked: {LOCK_PATH}")
    if args.refresh and not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Cannot refresh a missing lock: {LOCK_PATH}")
    if args.refresh and (
        (FINAL_TEST_ROOT.exists() and any(FINAL_TEST_ROOT.iterdir()))
        or FINAL_RUNLOG_PATH.exists()
    ):
        raise FileExistsError(
            "Cannot refresh after final test outputs or the final runlog exist."
        )

    test_array_paths = [
        FINAL_TEST_ARRAYS_ROOT / f"normalized_{horizon}_test.npz"
        for horizon in (10, 30, 100)
    ]
    existing_test_arrays = [path for path in test_array_paths if path.is_file()]
    if existing_test_arrays and len(existing_test_arrays) != len(test_array_paths):
        raise FileNotFoundError(
            "Final test array set is incomplete:\n"
            + "\n".join(str(path) for path in test_array_paths if not path.is_file())
        )
    if existing_test_arrays:
        LOCKED_FILES.extend(test_array_paths)

    missing = [str(path) for path in LOCKED_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required final-choice artifacts missing:\n" + "\n".join(missing))

    selected = pd.read_csv(FUSION_RESULTS_ROOT / "validation_weight_selection.csv")
    if len(selected) != 1 or not {
        "cnn_weight",
        "elastic_net_weight",
    }.issubset(selected.columns):
        raise ValueError("Lock requires exactly one selected fusion weight.")
    cnn_weight = float(selected.iloc[0]["cnn_weight"])
    elastic_net_weight = float(selected.iloc[0]["elastic_net_weight"])
    if (
        not math.isfinite(cnn_weight)
        or not math.isfinite(elastic_net_weight)
        or not 0.0 <= cnn_weight <= 1.0
        or not math.isclose(cnn_weight + elastic_net_weight, 1.0)
    ):
        raise ValueError("Selected fusion weights must be finite and sum to one.")
    manifest = {
        "format_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "lock_type": "sha256_content_lock",
        "choices": {
            "seed": 22,
            "max_epochs": 300,
            "patience": 35,
            "batch_size": 16,
            "learning_rate": 0.001,
            "weight_decay": 0.00001,
            "cycle_filter": "cycle_number <= horizon",
            "selected_fusion_weight": cnn_weight,
            "fusion_horizon": 100,
            "test_scoring_before_lock": False,
        },
        "sha256": {
            path.relative_to(PROJECT_ROOT).as_posix(): sha256(path)
            for path in LOCKED_FILES
        },
        "instructions": (
            "Do not modify locked code, data, or model artifacts after creating this "
            "manifest. Final test arrays and scores may be generated once."
        ),
    }
    if args.refresh:
        previous_manifest = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        manifest["supersedes_lock_id"] = previous_manifest.get("lock_id")
    manifest["lock_id"] = manifest_lock_id(manifest)
    LOCK_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Choices locked in {LOCK_PATH}")
    print(f"Lock ID: {manifest['lock_id']}")
    print(f"Locked {len(LOCKED_FILES)} source, data, and artifact files.")


if __name__ == "__main__":
    main()
