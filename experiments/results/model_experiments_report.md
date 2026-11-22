# Corrected Model Experiments Report

## Status and scope

This report includes the corrected validation results and the one-time final test evaluation completed on 22 November 2026. No model architecture, weights, or fit was changed. A SHA-256 content lock (ID `ea61e062ada78cb15092a9d9edab152bb69db6822946b2847ce8ead5d83fc2a1`) covered the model artifacts, preprocessing, evaluation code, split inputs, and generated final-test arrays. The evaluator initially stopped on an Elastic-Net feature-shape mismatch before writing any predictions or metrics; the scorer was corrected to pass the already-saved engineered Elastic-Net features, the lock was refreshed before scores existed, and the evaluation then completed. No tuning followed the final scores.

The evaluation scored the 29 held-out test cells for 12 model/horizon combinations. The separate final runlog was created and the same 12 rows, marked `test_scored=yes`, were appended to both runlog copies without removing their previous rows. Historical `True` flags remain historical, not corrected final scores.

The corrected study uses the issued 75/24/29 train/validation/test split. Validation metrics below use 24 cells and final test metrics use 29 cells; corrected fits use 75 training cells. At horizon `k`, only original cycle IDs `<= k` are eligible. Missing cycle IDs are not renumbered and remain represented as missing/padded. The target is cycle life, measured in cycles; lower MAE/RMSE/MAPE is better and higher R² is better.

## Validation results

| Model | Endpoint (cycles) | MAE (cycles) | RMSE (cycles) | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| Mean-life baseline | 10 | 315.77 | 434.75 | — | — |
| Elastic-Net | 10 | 268.35 | 421.46 | 27.47 | — |
| No-attention 1-D CNN | 10 | 216.47 | 366.39 | 21.18 | 0.285 |
| Mean-life baseline | 30 | 315.77 | 434.75 | — | — |
| Elastic-Net | 30 | 235.15 | 372.13 | 27.04 | — |
| No-attention 1-D CNN | 30 | 167.75 | 285.96 | 15.97 | 0.564 |
| Mean-life baseline | 100 | 315.77 | 434.75 | — | — |
| Elastic-Net | 100 | 155.34 | 292.95 | 14.19 | — |
| No-attention 1-D CNN | 100 | 158.34 | **230.17** | 19.11 | **0.718** |
| Temporal-attention 1-D CNN | 100 | **145.97** | 241.96 | **15.67** | 0.688 |
| 2-D CNN | 100 | 309.90 | 422.05 | 39.29 | 0.051 |
| 75% no-attention CNN + 25% Elastic-Net | 100 | — | **227.24** | — | — |

“—” means that metric is not included in the existing result artifact, not zero. Fusion selection reports validation RMSE; it is a fixed weighted average of saved predictions, not a separately trained model.

## Final test results

| Model | Endpoint (cycles) | Test cells | MAE (cycles) | RMSE (cycles) | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|---:|
| Mean-life baseline | 10 | 29 | 250.69 | 338.71 | 37.40 | -0.029 |
| Elastic-Net | 10 | 29 | 227.71 | 323.54 | 30.39 | 0.061 |
| No-attention 1-D CNN | 10 | 29 | **140.73** | **241.03** | 16.70 | 0.479 |
| Mean-life baseline | 30 | 29 | 250.69 | 338.71 | 37.40 | -0.029 |
| Elastic-Net | 30 | 29 | 187.90 | 276.52 | 26.49 | 0.314 |
| No-attention 1-D CNN | 30 | 29 | **114.43** | **185.14** | **12.77** | **0.693** |
| Mean-life baseline | 100 | 29 | 250.69 | 338.71 | 37.40 | -0.029 |
| Elastic-Net | 100 | 29 | **113.57** | **152.44** | 14.56 | **0.792** |
| No-attention 1-D CNN | 100 | 29 | 227.01 | 335.97 | 27.77 | -0.012 |
| 2-D CNN | 100 | 29 | 284.31 | 408.86 | 43.99 | -0.499 |
| Temporal-attention 1-D CNN | 100 | 29 | 117.22 | 177.85 | **14.07** | 0.716 |
| 75% no-attention CNN + 25% Elastic-Net | 100 | 29 | 173.39 | 257.51 | 21.02 | 0.405 |

### Interpretation

- The no-attention 1-D CNN has the lowest test RMSE at 10 and 30 cycles. At 100 cycles, Elastic-Net is best on MAE, RMSE, and R²; temporal attention has the lowest MAPE. The best-performing model therefore depends on endpoint and metric.
- The 100-cycle validation ranking did not carry over unchanged: no-attention CNN and the 75/25 fusion were validation-RMSE leaders, but their final test RMSEs are 335.97 and 257.51, compared with 152.44 for Elastic-Net. The CNN's validation performance was not a reliable estimate of its 100-cycle test performance on this split. The test set is for reporting only; these results must not be used to adjust or rerun model selection.
- The 2-D CNN is weakest at 100 cycles on both validation and test. The fixed mean-life baseline is identical across endpoints, as expected for a predictor that ignores cycle features.
- All test metrics use 29 cells. They are point estimates on this held-out partition, not evidence of performance on other cohorts.

## Per-experiment interpretation

### Mean-life baseline

The baseline predicts the training-set mean target for every cell, without using cycle measurements. Its MAE/RMSE are identical across endpoints because the target and constant prediction do not change with the available feature horizon. It provides a deliberately simple reference: all learned models beat it on validation RMSE, while the 100-cycle 2-D CNN does not beat it on final test RMSE.

### Elastic-Net horizon comparison

Elastic-Net is a regularized linear model on the corrected engineered features. Each endpoint selects among six alpha values (`l1_ratio=0.5`) by validation RMSE; imputing and scaling are performed in the saved pipeline. The selected settings are alpha 0.1 at 10 cycles, 0.0001 at 30 cycles, and 0.001 at 100 cycles. The final estimator for each endpoint is fit on the 75 training cells only; validation is used for selection, and there is no train-plus-validation refit.

Its RMSE improves from 421.46 (10 cycles) to 372.13 (30) to 292.95 (100). More observed early-life cycles provide more feature information in this cohort, but this trend is an observation on this fixed validation split, not proof of generalization to other cells or cohorts.

### No-attention 1-D CNN horizon comparison

The 1-D CNN processes the capacity-fade curve with convolutional layers and encodes per-cycle summary features with a dense branch. The branches are combined for a cycle-life prediction. It has about 32.4k trainable parameters in the current definition. Training used seed 22, batch size 16, learning rate 0.001, a maximum of 300 epochs, and patience 35; each run stopped early.

At 10, 30, and 100 cycles, validation RMSE is 366.39, 285.96, and 230.17 respectively. It outperforms Elastic-Net on validation RMSE at all three horizons. On final test it has lower RMSE than Elastic-Net at 10 and 30 cycles, but substantially higher RMSE at 100 cycles (335.97 versus 152.44). At 100 cycles its validation MAE (158.34) is also slightly higher than Elastic-Net's (155.34). These differences show why the held-out results must be reported separately and why rankings can vary across splits and metrics.

### 100-cycle architecture comparison

- **Temporal-attention 1-D CNN:** Shares the 1-D curve branch and summary encoder with the no-attention model, but learns weights over per-cycle summary representations. It has lower validation MAE/MAPE than the no-attention network but higher validation RMSE. On final test its MAE/RMSE (117.22/177.85) are close to but worse than Elastic-Net (113.57/152.44), while its MAPE (14.07%) is slightly lower. The metric-specific differences and 29-cell test size do not establish universal architecture superiority.
- **2-D CNN:** Processes the image representation with 2-D convolutions and has about 14.8k trainable parameters in the corrected artifact. It scores much worse than the 1-D alternatives on validation and test (test RMSE 408.86; R² -0.499) and costs more recorded compute (25.33 s elapsed versus about 2–4 s for the 1-D runs). A plausible explanation is that the 2-D representation and model are less well matched to this small training set or discard/use the signal differently; the available experiment does not isolate a cause, so this is not established as the reason. This result is evidence against preferring this configuration here, not against all 2-D approaches.

### Validation-only weighted fusion

The fusion experiment checks five CNN weights (0, 0.25, 0.5, 0.75, 1.0) against the same validation cells and targets. The selected combination is 0.75 no-attention CNN plus 0.25 Elastic-Net, giving validation RMSE 227.24, versus 230.17 for CNN alone and 292.95 for Elastic-Net alone. On test, this fixed blend has RMSE 257.51, worse than Elastic-Net alone (152.44). The held-out result shows that selecting weights on validation did not ensure improvement on test; do not alter the blend based on this test outcome.

## Selection uncertainty and limitations

The existing paired bootstrap resamples the same 24 validation cell IDs for the no-attention CNN and Elastic-Net at each horizon (1,000 draws, seed 22). The 95% intervals for the paired RMSE difference (CNN minus Elastic-Net) include zero at every horizon: approximately [-153.88, 66.58] cycles at 10, [-178.07, 1.64] at 30, and [-137.33, 61.34] at 100. The point estimates favor the CNN, but this validation-only uncertainty is broad and does not establish a reliable difference. It is not a test-set interval.

The cohort and partitions are small, and all conclusions are specific to the issued split, feature construction, and endpoints. These experiments do not establish causal effects, performance on other batteries or batches, or universal superiority. The workspace previously disclosed an inadvertent display of held-out test identifiers and target values during an earlier review. The final runlog therefore records `test_had_been_inspected_before_final_evaluation=True`; the results should not be presented as a completely blind evaluation. The models were not tuned or refit using these test results. Historical test-scored artifacts remain separate and were not used for corrected model selection.

## Run and artifact provenance

The reported corrected runs and settings are recorded in `feedback_evidence/current_elastic_net_artifact_evidence.csv` and `feedback_evidence/current_neural_artifact_evidence.csv`. Validation metrics and selection artifacts are in:

- `experiments/results/horizon_sweep/validation_horizon_sweep.csv`
- `experiments/results/elastic_net/elastic_net_validation_search.csv`
- `experiments/results/neural_models/corrected_validation_metrics.csv`
- `experiments/results/fusion/validation_weight_search.csv`
- `experiments/results/fusion/validation_weight_selection.csv`
- `experiments/results/bootstrap/validation_paired_bootstrap_summary.csv`

The final metrics are `experiments/results/final_test/final_test_metrics.csv`; per-cell predictions and the historical comparison are in `experiments/results/final_test/`. The separate final runlog is `experiments/results/run_logs/T04_I3_final_test_runlog.csv`. Its 12 rows were appended to `experiments/results/run_logs/T04_I3_runlog.csv` and to the legacy root `T04_I3_runlog.csv`; previous rows in both files were preserved. All 12 new rows use `test_scored=yes` and carry the final lock ID.

## Finalization status

The final content lock and one-time evaluation completed without Git. The lock covers 42 source, model, preprocessing, data, and generated-array files. Final scores are written; do not rerun scoring, rebuild test arrays, change locked inputs, or tune models based on the test results. The final paired bootstrap remains unrun.
