# ENDSEM Battery Cycle-Life Study

## Project layout

- `data/raw/`: retained extracted CSVs and barcode/channel maps. The original MATLAB struct files are not present.
- `data/compact/`: merged and partitioned cycle tables. The issued split files and target file at the project root are authoritative and must not be changed.
- `data/processed/corrected/`: corrected train/validation arrays and fitted preprocessing objects. Final-test arrays are generated once by the locked evaluation workflow and are not inputs to model selection.
- `data_processing_src/`: source extraction, cleaning, mapping, merging, and split utilities.
- `notebooks/`: active development notebooks use train/validation data only.
- `experiments/`: corrected fitting and validation-only analysis scripts. Existing corrected outputs are under `experiments/results/`.
- `results/previous_runs/`: preserved historical artifacts, including earlier test-scored results. Do not use these to tune or claim corrected performance.
- `feedback_evidence/`: dated run-log reconciliation, train/validation data evidence, historical filename inventory, readiness report, checklist, and email draft.

## Research question and required experiments

**Research question:** How does early-life capacity-fade information predict cycle life at 10-, 30-, and 100-cycle endpoints, and at the 100-cycle endpoint do alternative neural representations or a validation-only combination improve on the Elastic-Net baseline?

The corrected scope has two core experiments:

1. **Horizon comparison:** compare training-selected Elastic Net and no-attention 1-D CNN at endpoints 10, 30, and 100.
2. **100-cycle architecture comparison:** compare no-attention 1-D CNN, temporal-attention 1-D CNN, and 2-D CNN. Also report the required validation-only weighted fusion of the 1-D CNN and Elastic Net (0.75 / 0.25); no fusion head is fitted.

The 100-cycle attention and fusion analyses are required, not optional. The required neural fits are no-attention 1-D CNN at 10/30/100, 2-D CNN at 100, and temporal-attention 1-D CNN at 100. Their saved run IDs and settings are in `feedback_evidence/current_neural_artifact_evidence.csv` and `feedback_evidence/current_elastic_net_artifact_evidence.csv`.

At endpoint `k`, only original cycle IDs `<= k` are eligible. Cycle IDs are not renumbered. A missing cycle 1 remains missing and is represented with missing-value padding; evidence exported from the train/validation tables is in `feedback_evidence/cycle_availability_train_val.csv`. The issued split is 75 training, 24 validation, and 29 test cells; this submission's corrected evidence uses only train and validation content.

### Limits of claims

- Corrected model selection is validation-only. Final-test scores are computed once after the model and evaluation inputs are content-locked; they must not be used for tuning.
- Results apply to this fixed cohort, issued split, feature construction, and endpoints; they do not establish causal effects, generalization to other cells/batches, or superiority across datasets.
- The validation paired bootstrap describes uncertainty on the validation cells only. It is not a test-set confidence interval.
- Historical test-scored artifacts remain preserved but are not corrected results, and it cannot be reconstructed whether they influenced every earlier decision.
- The original MATLAB structs are absent, so raw-source interpolation accuracy and some acquisition/processing measurements cannot be independently recovered.
- During the initial review, a pre-existing generated split-evidence table inadvertently displayed held-out test identifiers and target values. These were not used for modeling, selection, scoring, or the evidence package; no test prediction or metric contents were opened. This access is disclosed in the updated checkpoint report.

## Safe evidence command

Run from the repository root:

```powershell
python feedback_evidence/build_feedback_evidence.py
```

This command reads only the train/validation cycle tables, corrected validation artifacts, run-log metadata, and historical file names/statistics. It does not open test split files, test predictions, test metrics, or test labels; it does not train models or modify the issued split/target files.

The corrected preprocessing, Elastic-Net, neural, fusion, and validation analysis outputs already exist. Do not rerun fitting commands or change model artifacts before final evaluation. The final test run is explicitly separate from model selection. The following commands document the completed procedure; final outputs now exist, so do not rerun them:

```powershell
python experiments\lock_final_choices.py
python experiments\build_final_test_arrays.py
python experiments\evaluate_final_once.py
```

The lock script hashes the final model artifacts, preprocessing, source code, and train/validation/test cycle inputs into `experiments/final_choices.lock.json`; it does not require Git. The builder verifies these hashes before generating test arrays. The evaluator verifies them again, refuses to overwrite an existing final evaluation or final runlog, and writes its separate final runlog while appending the same scored rows to the primary runlog. This procedure completed on 22 November 2026; final outputs already exist, so do not rerun the commands or tune based on test results. The final paired-bootstrap script is a separate optional analysis and has not been run.

## Run logs and historical results

The locked final evaluation completed once on 22 November 2026 and scored 12 model/horizon combinations on 29 held-out cells. Its rows are in `experiments/results/run_logs/T04_I3_final_test_runlog.csv` and were appended with `test_scored=yes` to both `experiments/results/run_logs/T04_I3_runlog.csv` and the root `T04_I3_runlog.csv`, preserving all prior rows. The root and nested primary logs had different historical rows and were not reconciled; only the 12 final run IDs were mirrored between them. The final metrics and interpretation are in `experiments/results/model_experiments_report.md`. The dated supplement and reconciliation distinguish the 18 November final fit IDs from earlier superseded candidate rows and retain their original `test_scored` values.

The historical filename/stat inventory is `feedback_evidence/historical_test_output_inventory.csv`. Historical artifact contents were not opened for this inventory. Nineteen dated historical run IDs are explicitly marked test-scored; the legacy filled log also contains 69 artifact-level `test_scored=True` entries without recoverable scoring dates or unique run provenance.

See `feedback_evidence/updated_checkpoint_report.md` for the item-by-item checklist, remaining external evidence requests, readiness details, compute-time reconciliation, and email draft.
