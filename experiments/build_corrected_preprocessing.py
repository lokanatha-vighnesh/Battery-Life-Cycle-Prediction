import time
import uuid
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient

from config import CORRECTED_PREPROCESSING_ROOT, PROJECT_ROOT
from run_logging import append_runlog


NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "image_preprocessing.ipynb"
DATA_ROOT = PROJECT_ROOT / "data"


def configure_notebook(include_test=False, persist=True):
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    notebook.cells[0].cell_type = "code"
    notebook.cells[0].source = (
        "import os\nimport ast\nimport json\nimport copy\nimport random\nimport warnings\nimport re\n"
        "from pathlib import Path\n"
        "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
        "import torch\nimport torch.nn as nn\n"
        "from torch.utils.data import TensorDataset, DataLoader\n"
        "from sklearn.impute import SimpleImputer\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.linear_model import ElasticNet, LinearRegression\n"
        "from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error\n"
        "import joblib\nwarnings.filterwarnings(\"ignore\")\n"
        "\nDELTA_LOG_EPSILON = 1e-12\n"
        "\ndef elastic_features(raw_delta, raw_summary, horizon):\n"
        "    raw_delta = np.asarray(raw_delta, dtype=np.float64)\n"
        "    raw_summary = np.asarray(raw_summary, dtype=np.float64)\n"
        "    rows = []\n"
        "    for index, curve in enumerate(raw_delta):\n"
        "        finite = np.isfinite(curve)\n"
        "        curve_finite = curve[finite]\n"
        "        if curve_finite.size:\n"
        "            log_curve = np.log(np.abs(curve_finite) + DELTA_LOG_EPSILON)\n"
        "            log_variance = float(np.var(log_curve))\n"
        "            mean_value = float(np.mean(curve_finite))\n"
        "            minimum = float(np.min(curve_finite))\n"
        "            maximum = float(np.max(curve_finite))\n"
        "        else:\n"
        "            log_variance = mean_value = minimum = maximum = np.nan\n"
        "        capacity = raw_summary[index, :, 0]\n"
        "        valid = np.isfinite(capacity)\n"
        "        cycle_numbers = np.arange(1, horizon + 1, dtype=np.float64)[valid]\n"
        "        capacity_values = capacity[valid]\n"
        "        if len(capacity_values) >= 2:\n"
        "            slope = float(np.polyfit(cycle_numbers, capacity_values, 1)[0])\n"
        "        else:\n"
        "            slope = np.nan\n"
        "        rows.append([log_variance, mean_value, minimum, maximum, slope])\n"
        "    return np.asarray(rows, dtype=np.float32)\n"
    )
    notebook.cells[0].outputs = []
    notebook.cells[0].execution_count = None
    split_names = ["train", "val", "test"] if include_test else ["train", "val"]
    expected_counts = (
        {"train": 75, "val": 24, "test": 29}
        if include_test else {"train": 75, "val": 24}
    )
    output_folder = "final_test" if include_test else "corrected"
    result_folder = "final_test_preprocessing" if include_test else "corrected_preprocessing"
    notebook.cells[1].source = (
        'PROJECT_ROOT = Path.cwd()\n'
        'if not (PROJECT_ROOT / "I3_cell_split.csv").is_file():\n'
        '    PROJECT_ROOT = PROJECT_ROOT.parent\n\n'
        'SPLIT_ROOT = PROJECT_ROOT / "data" / "compact" / "split_files"\n'
        'SPLIT_FILE = PROJECT_ROOT / "I3_cell_split.csv"\n'
        'TARGET_FILE = PROJECT_ROOT / "I3_cycle_life_targets.csv"\n'
        f'IMAGE_ROOT = PROJECT_ROOT / "data" / "processed" / "{output_folder}"\n'
        f'RESULT_ROOT = PROJECT_ROOT / "experiments" / "results" / "{result_folder}"\n'
        f'PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "{output_folder}"\n'
        'HORIZONS = [10, 30, 100]\n'
        f'SPLITS = {split_names!r}\n'
        f'EXPECTED_COUNTS = {expected_counts!r}\n'
        'VOLTAGE_LENGTH = 1000\n'
        'SUMMARY_FEATURES = [\n'
        '    "capacity", "duration", "temperature_mean", "temperature_max",\n'
        '    "current_mean", "voltage_mean",\n'
        '    "capacity_missing", "duration_missing", "temperature_mean_missing",\n'
        '    "temperature_max_missing", "current_mean_missing", "voltage_mean_missing"\n'
        ']\n'
        'SEED = 22\n'
        'for folder in [IMAGE_ROOT, RESULT_ROOT, PROCESSED_ROOT]:\n'
        '    folder.mkdir(parents=True, exist_ok=True)\n'
        'print("Configuration completed.")\n'
    )

    source = notebook.cells[10].source
    old_selection = (
        "        selected = group[group[cycle_col] <= horizon].copy()\n"
        "        if len(selected) != horizon:\n"
        "            raise ValueError(\n"
        '                f"{cell_id}: expected {horizon} distinct cycles <= {horizon}, "\n'
        '                f"found {len(selected)}"\n'
        "            )\n"
    )
    new_selection = (
        "        selected = group[group[cycle_col] <= horizon].copy()\n"
        "        if selected.empty:\n"
        "            raise ValueError(f\"{cell_id}: no cycles <= {horizon}\")\n"
        "        selected_by_cycle = {\n"
        "            int(row[cycle_col]): row\n"
        "            for _, row in selected.iterrows()\n"
        "        }\n"
    )
    if old_selection in source:
        source = source.replace(old_selection, new_selection)
    elif "selected_by_cycle" not in source:
        raise RuntimeError("Could not locate cycle selection in preprocessing notebook.")
    old_q_matrix = (
        "        q_matrix = np.stack([\n\n"
        "            get_qdlin(row)\n\n"
        "            for _, row in selected.iterrows()\n\n"
        "        ]).astype(np.float32)\n"
    )
    new_q_matrix = (
        "        q_matrix = np.stack([\n"
        "            get_qdlin(selected_by_cycle[cycle_number])\n"
        "            if cycle_number in selected_by_cycle\n"
        "            else np.full(VOLTAGE_LENGTH, np.nan, dtype=np.float32)\n"
        "            for cycle_number in range(1, horizon + 1)\n"
        "        ]).astype(np.float32)\n"
    )
    if old_q_matrix not in source and "get_qdlin(selected_by_cycle[cycle_number])" not in source:
        raise RuntimeError("Could not locate cycle-image construction in preprocessing notebook.")
    source = source.replace(old_q_matrix, new_q_matrix)
    old_summaries = (
        "        summaries = np.stack([\n\n"
        "            extract_cycle_summary(row)\n\n"
        "            for _, row in selected.iterrows()\n\n"
        "        ]).astype(np.float32)\n"
    )
    new_summaries = (
        "        summaries = np.stack([\n"
        "            extract_cycle_summary(selected_by_cycle[cycle_number])\n"
        "            if cycle_number in selected_by_cycle\n"
        "            else np.full(len(SUMMARY_FEATURES), np.nan, dtype=np.float32)\n"
        "            for cycle_number in range(1, horizon + 1)\n"
        "        ]).astype(np.float32)\n"
    )
    if old_summaries not in source and "extract_cycle_summary(selected_by_cycle[cycle_number])" not in source:
        raise RuntimeError("Could not locate summary construction in preprocessing notebook.")
    notebook.cells[10].source = source.replace(old_summaries, new_summaries)

    notebook.cells[12].source = notebook.cells[12].source.replace(
        'assert np.isfinite(data["image"]).all()',
        'assert not np.isinf(data["image"]).any()',
    )

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if "def extract_cycle_summary(row):" not in cell.source:
            continue
        start = cell.source.index("def extract_cycle_summary(row):")
        end_marker = "def get_cycle_index_column"
        end = cell.source.find(end_marker, start)
        if end < 0:
            end = len(cell.source)
        summary_function = '''def extract_cycle_summary(row):
    Qd = get_array(row, "Qd")
    t = get_array(row, "t")
    T = get_array(row, "T")
    I = get_array(row, "I")
    V = get_array(row, "V")
    values = np.array([
        get_last_valid(Qd),
        get_duration(t),
        safe_mean(T),
        safe_max(T),
        safe_mean(I),
        safe_mean(V),
    ], dtype=np.float32)
    missing = (~np.isfinite(values)).astype(np.float32)
    return np.concatenate([values, missing]).astype(np.float32)
'''
        cell.source = cell.source[:start] + summary_function + cell.source[end:]
        cell.source = cell.source.replace(
            "np.full(len(SUMMARY_FEATURES), np.nan, dtype=np.float32)",
            "np.concatenate([np.full(6, np.nan, dtype=np.float32), np.ones(6, dtype=np.float32)])",
        )

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if 'f"normalized_{horizon}_{split}.npz"' in cell.source:
            elastic_line = '            elastic_features=elastic_features(DATA[horizon][split]["delta"], DATA[horizon][split]["summary"], horizon).astype(np.float32),'
            lines = [
                line for line in cell.source.splitlines()
                if "elastic_features=" not in line
            ]
            delta_index = next(
                (index for index, line in enumerate(lines)
                 if 'delta=data["delta"]' in line),
                None,
            )
            if delta_index is None:
                raise RuntimeError("Could not locate normalized save delta field.")
            lines.insert(delta_index + 1, elastic_line)
            cell.source = "\n".join(lines)

    source = notebook.cells[15].source
    source = source.replace(
        "    image_mean = float(\n"
        "        np.mean(train[\"image\"])\n"
        "    )\n\n"
        "    image_std = float(\n"
        "        np.std(train[\"image\"])\n"
        "    )",
        "    finite_image_values = train[\"image\"][np.isfinite(train[\"image\"])]\n"
        "    if finite_image_values.size == 0:\n"
        "        raise ValueError(f\"No finite training image values for horizon {horizon}.\")\n"
        "    image_mean = float(np.mean(finite_image_values))\n"
        "    image_std = float(np.std(finite_image_values))",
    )
    source = source.replace(
        "        image = (\n"
        "            data[\"image\"] - image_mean\n"
        "        ) / image_std\n\n"
        "        image = image[:, None, :, :]",
        "        image = (data[\"image\"] - image_mean) / image_std\n"
        "        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)\n"
        "        image = image[:, None, :, :]",
    )
    notebook.cells[15].source = source

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cell.source = cell.source.replace(
            "print(\"All nine normalized datasets saved.\")",
            "print(\"Training and validation datasets saved; test data was not loaded.\")",
        )
    if persist:
        nbformat.write(notebook, NOTEBOOK_PATH)
    return notebook


def main():
    started = time.perf_counter()
    cpu_started = time.process_time()
    CORRECTED_PREPROCESSING_ROOT.mkdir(parents=True, exist_ok=True)
    notebook = configure_notebook()
    NotebookClient(
        notebook,
        timeout=1200,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute()
    elapsed = time.perf_counter() - started
    append_runlog({
        "run_id": str(uuid.uuid4()),
        "date": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "component": "preprocessing",
        "condition": "corrected_train_validation_only;cycle_number<=horizon",
        "elapsed_s": elapsed,
        "cpu_s": time.process_time() - cpu_started,
        "test_scored": False,
    })
    print(f"Corrected train/validation arrays saved in: {CORRECTED_PREPROCESSING_ROOT}")
    print("The test partition was not loaded or written.")


if __name__ == "__main__":
    main()
