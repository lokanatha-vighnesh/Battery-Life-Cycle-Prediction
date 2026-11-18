import hashlib
import json
import subprocess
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
LOCKED_FILES = [
    PROJECT_ROOT / "experiments" / "config.py",
    PROJECT_ROOT / "experiments" / "corrected_elastic_net.py",
    PROJECT_ROOT / "experiments" / "train_corrected_neural.py",
    PROJECT_ROOT / "experiments" / "neural_models.py",
    PROJECT_ROOT / "experiments" / "select_fusion_weight.py",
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


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if LOCK_PATH.exists():
        raise FileExistsError(f"Choices are already locked: {LOCK_PATH}")
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    if status:
        raise RuntimeError(
            "Commit all corrected code and results before locking choices. "
            "The worktree must be clean."
        )
    missing = [str(path) for path in LOCKED_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required final-choice artifacts missing:\n" + "\n".join(missing))

    selected = pd.read_csv(FUSION_RESULTS_ROOT / "validation_weight_selection.csv")
    if len(selected) != 1 or float(selected.iloc[0]["horizon_cycles"]) != 100:
        raise ValueError("Lock requires exactly one selected 100-cycle fusion weight.")
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "choices_prelock_commit": commit,
        "choices": {
            "seed": 22,
            "max_epochs": 300,
            "patience": 35,
            "batch_size": 16,
            "learning_rate": 0.001,
            "weight_decay": 0.00001,
            "cycle_filter": "cycle_number <= horizon",
            "selected_fusion_weight": float(selected.iloc[0]["cnn_weight"]),
            "fusion_horizon": 100,
            "test_scoring_before_lock": True,
        },
        "sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path)
            for path in LOCKED_FILES
        },
        "instructions": (
            "Commit this lock manifest before generating final-test arrays "
            "or scoring test. The final evaluator requires a clean worktree."
        ),
    }
    LOCK_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Choices locked in {LOCK_PATH}")
    print(f"Base commit: {commit}")
    print("Commit this manifest before any final test evaluation.")


if __name__ == "__main__":
    main()
