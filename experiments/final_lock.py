import json
from pathlib import Path

from config import PROJECT_ROOT
from lock_final_choices import LOCK_PATH, manifest_lock_id, sha256


def verify_final_lock():
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            "Final choices are not locked. Run experiments/lock_final_choices.py "
            "before generating final test data or scores."
        )
    manifest = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported final-choice lock format.")
    if manifest.get("lock_type") != "sha256_content_lock":
        raise ValueError("Final-choice lock is not a SHA-256 content lock.")
    if manifest.get("lock_id") != manifest_lock_id(manifest):
        raise ValueError("Final-choice lock manifest was modified after creation.")
    if manifest.get("choices", {}).get("test_scoring_before_lock") is not False:
        raise ValueError("Final-choice lock must be created before test scoring.")

    project_root = PROJECT_ROOT.resolve()
    mismatches = []
    for relative_name, expected_hash in manifest.get("sha256", {}).items():
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            mismatches.append(relative_name)
            continue
        path = (project_root / relative_path).resolve()
        try:
            path.relative_to(project_root)
        except ValueError:
            mismatches.append(relative_name)
            continue
        if not path.is_file() or sha256(path) != expected_hash:
            mismatches.append(relative_name)
    if not manifest.get("sha256"):
        raise ValueError("Final-choice lock contains no file hashes.")
    if mismatches:
        raise RuntimeError(
            "Locked choices or artifacts changed: " + ", ".join(mismatches)
        )
    return manifest["lock_id"], manifest
