# Team 04 – I3: Feedback Checkpoint Update

**Checkpoint date:** 18 November 2026  
**Project state:** Corrected train/validation artifacts and documentation are prepared for manual review and Git submission. No Git operation, new fit, test prediction, or test scoring was performed. During the initial review, a pre-existing generated split-evidence table unexpectedly displayed test identifiers and target values; that information was not used for modeling, selection, scoring, or this evidence package. No historical test-prediction or test-metric file contents were opened. This inadvertent access is disclosed here rather than represented as no test access.

**Status note:** The findings below describe the project as of 18 November. The dated addendum at the end records the later no-Git content lock and final test evaluation.

## Executive status

| Feedback area | Status | Outcome |
|---|---|---|
| Notebook scope and README | Complete | The required 100-cycle attention and fusion analyses are explicit. Archived test-scoring cells are disabled and their cached outputs cleared; separate historical result files remain preserved. |
| Run-log reconciliation | Complete | A dated supplement keeps actual `test_scored` flags, separates superseded 02:00 runs from matched 18:38–18:39 corrected artifacts, and provides current run IDs and output paths. Original logs were not changed. |
| Compute table | Partial, honestly bounded | Measured durations and retained data sizes are summarized. Acquisition, MATLAB parsing, compaction, historical inference, temporary-storage peak, and a complete 24-hour projection are unavailable. |
| Data/preprocessing evidence | Complete for available train/validation files | Per-cell original cycle IDs and horizon counts are exported. The common 1000-point grid and vector alignment were verified on 9,868 eligible train/validation rows. Raw MATLAB interpolation accuracy cannot be independently rechecked. |
| Reference run/readiness | Partial | Corrected 2-D CNN run details were recovered from its matching log/history. Hardware model, peak memory, actual thread count, two instructor-flagged cell IDs, and named owners/reviewers are unavailable. |
| Historical results/provenance | Inventory complete; provenance partial | Fifty test/bootstrap-named historical files are inventoried by name and filesystem metadata only. Nineteen dated run IDs have `test_scored=True`; the filled legacy log has 69 artifact-level true flags without unique dated run provenance. Historical decision influence cannot be reconstructed. |
| Submission package/email | Complete except external inputs | The checklist, evidence files, updated report, and email draft are present. Remaining items are listed below and are not fabricated. |

## Corrected study scope

**Research question:** How does early-life capacity-fade information predict cycle life at 10-, 30-, and 100-cycle endpoints, and at 100 cycles do the alternate neural representations or a validation-only combination improve on Elastic Net?

1. **Horizon comparison:** Elastic Net and no-attention 1-D CNN at endpoints 10, 30, and 100.
2. **100-cycle architecture comparison:** no-attention 1-D CNN, temporal-attention 1-D CNN, and 2-D CNN, with the required validation-only 0.75 CNN / 0.25 Elastic-Net weighted average. No fusion head is fitted.

Only original cycle IDs `<= k` are used at endpoint `k`; IDs are never shifted or renumbered. In the 99 available train/validation cells, cycle 1 is absent in 24 training cells and 8 validation cells; absent observations remain padded/missing. The official split and target files were not edited.

At the 18 November checkpoint, claims were limited to validation performance and no corrected test result was included. The later final test results and their limitations are documented in the 22 November addendum. Validation bootstrap intervals remain validation-only and do not establish causal effects, cross-dataset generalization, or universal model superiority.

## Corrected runs and saved outputs

The current 18 November fit IDs, configurations, elapsed/CPU times, epochs, updates, parameter counts, validation metrics, and artifact paths are recorded in:

- `current_neural_artifact_evidence.csv`
- `current_elastic_net_artifact_evidence.csv`
- `runlog_reconciliation_supplement_2026-11-18.csv`
- `reference_2d_cnn_run_evidence.csv`

The five corrected neural runs are no-attention 1-D CNN at 10/30/100, 2-D CNN at 100, and temporal-attention 1-D CNN at 100. Their saved run IDs match the history and validation-metric artifacts. The three corrected Elastic-Net runs use six alpha candidates, `l1_ratio=0.5`, validation selection, and a final training-only fit; there is no train-plus-validation refit. Fusion is a validation analysis, not a model fit.

Earlier 18 November 02:00–02:02 corrected-candidate rows are explicitly marked superseded by the later 18:38–18:39 run set; their actual flags remain `False`. The 4 November historical rows retain their actual `True` values. Historical logs were not edited.

### 100-cycle 2-D CNN reference run

The corrected saved artifact is run `397e093a-8dee-431a-aaee-e54ef28ae871` (18 November 2026, `test_scored=False`): 60 epochs, 300 updates, early stopping, 14,769 trainable parameters, 25.332 s elapsed, and 351.688 s CPU time. First/last training log-MSE are 41.6296 / 0.8901; first/last validation RMSE are 961.8939 / 633.6120 cycles; best epoch is 25 (422.0471-cycle validation RMSE). The script caps Torch threads at 14, but actual threads are not recorded. Hardware model and peak memory were not logged.

The older 4 November 2-D run is separate and superseded: it has a different 294,113-parameter configuration, is explicitly `test_scored=True`, and is not the corrected reference. Its logged 14 threads, 73.925 s elapsed, 1,026.938 s CPU time, 79 epochs/395 updates, and 1,438.844 MB peak memory are preserved as historical data only. Neither run has a recoverable hardware model.

## Data, preprocessing, and readiness evidence

- `cycle_availability_train_val.csv` records the actual cycle-ID list, minimum/maximum cycle number, count, and cycle-1 presence for every train/validation cell and horizon.
- `continuing_cell_cycle_evidence.csv` under `experiments/results/corrected_preprocessing/` records the continuing-cell issued targets and their cycle evidence; the three continuing training targets match 2160, 1709, and 1434, and the continuing validation target is 2237.
- `voltage_grid_resampling_checks_train_val.csv` checks `Qdlin`, `Vdlin`, and `discharge_dQdV` lengths, raw `Qd`/`V`/time-series lengths, voltage monotonicity, alignment, and common-grid deviation. For the 100-cycle eligible rows, train has 7,476 and validation has 2,392 rows; every checked resampled vector is 1,000 points and the maximum grid deviation from the first row is zero.
- This verifies the retained extracted/compact train/validation arrays, not the original source MATLAB interpolation implementation. Source structs are absent.
- `readiness_evidence.csv`, `cell_pool_train_val_only.csv`, `cleaning_exclusion_rules.csv`, `retained_data_size_evidence.csv`, and `component_owners_reviewers.csv` contain readiness evidence. Train/validation IDs are listed; test IDs are intentionally excluded.
- Existing split summary records 128 total cells (75/24/29) and zero hash-assignment differences. Five batch-specific barcode exclusions and the configured channel exclusions are listed in source code; these do not identify the instructor's two separately flagged cells.

At audit time, retained extracted CSVs total 3,128,332,242 bytes; `data/compact/` totals 8,859,394,752 bytes; `data/processed/` totals 88,492,839 bytes. These are filesystem sizes, not acquisition-transfer or peak-temporary measurements.

## Compute time and environment

`compute_time_reconciliation.csv` separates measured and unavailable stages. The known measured subset (including superseded and historical fit time) is 599.887 seconds, or 0.6943% of 24 hours. This is a lower bound, not a complete projection: acquisition/download, MATLAB parsing, compaction/cleaning, historical test inference, and temporary-storage peak are not measured. No defensible total-budget projection can be derived.

`environment_provenance.csv` records versions observed in the current audit environment but correctly marks the versions used by the historical runs as unavailable. The `.mlx` document metadata identifies MATLAB R2025a; this is not proof of the MATLAB version used during extraction. No unverified package pins were added.

## Historical test-result inventory and provenance

`historical_test_output_inventory.csv` contains 50 test- or bootstrap-named file entries under `results/previous_runs/`; only paths, byte counts, filesystem modification times, and filename-based categories were read. Prediction, metric, weight, and bootstrap contents were not opened. A bootstrap filename alone does not establish which partition it used.

`historical_test_scored_run_flags.csv` lists 19 dated 4 November run IDs with `test_scored=True`; the associated commit fields are blank. `historical_filled_log_test_scoring_flags.csv` separately preserves 69 legacy artifact-level true flags whose dates/unique run identities are unavailable. Some historical result files have November 9 filesystem timestamps, but no matching run IDs or scoring dates can be reconstructed from that metadata. Filesystem timestamps are not asserted as scoring dates.

The checkpoint's earlier statement that historical test outputs could not be inventoried is corrected: the existing workspace inventory is now documented. Whether any historical test result influenced prior choices cannot be established; the report makes no claim that it did or did not. The Week-1 2-D CNN, proposal Elastic-Net, and 802.32 baseline runs remain non-reconstructable.

## Feedback-item completion checklist

The full 35-item mapping, with implementation, evidence path, and status for each instructor checkpoint item, is in `submission_checklist.csv`.

| ID | Status | Item |
|---:|---|---|
| 1 | BLOCKED | Commit/tag identification; no Git metadata, and Git actions were prohibited. |
| 2 | PARTIAL | Acquisition route is code-documented; source files and transfer/temp measurements are absent. |
| 3 | NOT RECONSTRUCTABLE | Week-1/proposal/baseline runs are not recoverable. |
| 4 | SOLVED | Corrected Elastic-Net configuration and run evidence reconciled. |
| 5 | PARTIAL | Measured run times are documented; acquisition/parser/historical inference times are unavailable. |
| 6 | SOLVED | Existing real-component smoke-test evidence retained; no rerun performed. |
| 7 | SOLVED | Corrected outputs linked; historical test-named files now inventoried. |
| 8 | SOLVED | Historical test-scoring cells guarded; final bootstrap notebook code removed. |
| 9 | SOLVED (22 Nov) | Final test was run once under the SHA-256 content lock without Git; see the dated addendum and final metrics. |
| 10 | SOLVED | Cycle-number filtering and original numbering documented with per-cell evidence. |
| 11 | SOLVED | Per-cell cycle IDs/counts exported for all train/validation horizons. |
| 12 | SOLVED | Existing corrected Elastic-Net feature implementation retained. |
| 13 | SOLVED | Six-candidate validation selection and training-only final fit documented. |
| 14 | SOLVED | Corrected 2-D CNN has 14,769 trainable parameters. |
| 15 | SOLVED | Existing attention/no-attention encoder parity retained. |
| 16 | SOLVED | Three no-attention endpoints and one required 100-cycle attention run documented. |
| 17 | SOLVED | Summary/missing-indicator preprocessing retained. |
| 18 | SOLVED | Archived attention/fusion labels corrected; 100-cycle analyses required. |
| 19 | SOLVED | Existing 15-minute training-loop check retained; no extra training run. |
| 20 | SOLVED | All five corrected neural fits have matched run IDs and validation artifacts. |
| 21 | SOLVED | 100-cycle 0.75/0.25 fusion choice is validation-only and saved. |
| 22 | SOLVED | Existing validation horizon table retained. |
| 23 | SOLVED | Existing validation paired bootstrap retained; no test bootstrap performed. |
| 24 | BLOCKED | Final test bootstrap requires a future authorized locked test evaluation. |
| 25 | SOLVED | Dated run-log reconciliation supplement created; originals unchanged. |
| 26 | PARTIAL | Compute stages tabulated; missing historical/acquisition stages remain unmeasured. |
| 27 | SOLVED | Existing split summary records zero hash-assignment differences. |
| 28 | SOLVED | Existing split summary/cell evidence retained; no issued split or target edits. |
| 29 | SOLVED | Research question, core experiments, endpoints, and claim limits documented. |
| 30 | PARTIAL | Train/validation cycle-1 and grid checks exported; original-source interpolation accuracy unavailable. |
| 31 | PARTIAL | Corrected reference run recovered; hardware, actual threads, and peak memory unavailable. |
| 32 | PARTIAL | Pool/exclusion/size evidence added; two flagged IDs and named owners/reviewers unavailable. |
| 33 | SOLVED | README commands are repository-root-relative and test-safe. |
| 34 | PARTIAL | Current package versions recorded; historical training pins unavailable; MATLAB document metadata only. |
| 35 | SOLVED | Existing split summary supports the issued assignment/hash check; official files unchanged. |

## Remaining external items and specific requests

No further implementation is possible without external evidence or input for:

1. A verified Git commit/tag after manual submission; no Git operations were performed.
2. The two instructor-flagged cell IDs and any authoritative mapping from those flags to exclusion rules.
3. Names for each component owner and a different named reviewer for each component.
4. Original MATLAB struct files and acquisition/transfer, parsing, compaction, and temporary-disk measurements if those values are required.
5. Historical execution environment/package lock, actual hardware model, actual thread count, and corrected-run peak-memory measurements.
6. Original Week-1, proposal, and baseline run records, and any decision log establishing whether earlier test results informed choices.
7. (Resolved 22 November) Final test evaluation was completed under the SHA-256 content lock; no Git commit was required.

## Ready-to-send email

The draft is in `final_feedback_email_draft.txt`. It summarizes the corrections, attached evidence, limitations, and the remaining external requests without claiming a corrected test result as of the 18 November checkpoint.

## 22 November 2026 addendum: final test evaluation

After the dated checkpoint above, the final choices were locked with a SHA-256 content manifest rather than Git. The final lock ID is `ea61e062ada78cb15092a9d9edab152bb69db6822946b2847ce8ead5d83fc2a1`; it covers 42 source, model, preprocessing, split-input, and generated-array files. No model architecture, weights, or fit was changed.

The locked evaluator scored the 29 held-out cells once for 12 model/horizon combinations. The separate `experiments/results/run_logs/T04_I3_final_test_runlog.csv` was created, and its 12 rows marked `test_scored=yes` were appended to both the nested runlog and root `T04_I3_runlog.csv`; all pre-existing rows were preserved. The two primary-log copies had differing historical rows and were not reconciled beyond mirroring these final run IDs.

Key final test RMSEs (cycles): no-attention CNN 241.029 at 10 cycles and 185.143 at 30; at 100 cycles, Elastic-Net 152.436, temporal attention 177.847, fusion 257.514, no-attention CNN 335.965, 2-D CNN 408.860, and mean-life 338.712. The validation-selected 0.75/0.25 fusion did not outperform Elastic-Net on test. Full MAE, RMSE, MAPE, R², and model-by-horizon results are in `experiments/results/final_test/final_test_metrics.csv` and interpreted in `experiments/results/model_experiments_report.md`.

The first evaluator attempt halted on an Elastic-Net input-shape error before writing predictions or metrics. The scorer was corrected to use the locked five-feature Elastic-Net representation, the content lock was refreshed before any score artifacts existed, and the final run then completed. No model tuning followed. The runlog marks `test_had_been_inspected_before_final_evaluation=True`, reflecting the previously disclosed display of test identifiers and target values; therefore these results should not be characterized as a completely blind evaluation. The optional final paired bootstrap remains unrun.
