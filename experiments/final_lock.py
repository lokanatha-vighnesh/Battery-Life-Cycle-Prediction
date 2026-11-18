import json
import subprocess

from config import PROJECT_ROOT
from lock_final_choices import LOCK_PATH, sha256


def verify_final_lock():
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            "Final choices are not locked. Commit experiments/final_choices.lock.json "
            "before any final test data is generated or scored."
        )
    commit = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if status:
        raise RuntimeError("Final evaluation requires a clean committed worktree.")
    manifest = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    mismatches = []
    for relative_path, expected_hash in manifest["sha256"].items():
        path = PROJECT_ROOT / relative_path
        if not path.is_file() or sha256(path) != expected_hash:
            mismatches.append(relative_path)
    if mismatches:
        raise RuntimeError(
            "Locked choices or artifacts changed: " + ", ".join(mismatches)
        )
    return commit, manifest
