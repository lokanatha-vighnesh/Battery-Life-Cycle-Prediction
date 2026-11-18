from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "I3_feedback_checkpoint_2026-11-18.docx"


checkpoints = [
    ("1", "Commit/tag identification", "BLOCKED", "No .git metadata exists in this workspace snapshot. The tag and commit cannot be verified or moved."),
    ("2", "Acquisition route and transfer sizes", "BLOCKED", "Original MATLAB struct/acquisition files are absent. No transfer, peak temporary, or retained bytes are available; report “not measured”."),
    ("3", "Missing historical fits", "NOT RECONSTRUCTABLE", "Week-1 2-D CNN, proposal elastic net, and 802.32 baseline records are absent; no surviving dates/settings/times/outputs were found."),
    ("4", "Elastic-net stage/timing clarification", "SOLVED", "The original log is historical and retained. Corrected elastic net uses six training-only alpha candidates, l1_ratio 0.5, validation selection, no train+validation refit."),
    ("5", "Run-log measurement provenance", "PARTLY SOLVED", "Corrected scripts measure wall and CPU time. Acquisition/MATLAB/struct parsing and some historical peak-memory values are unavailable or not measured."),
    ("6", "Smoke test script/run", "SOLVED", "A real-component smoke test is present. It completed in 1.755 s and loaded only real training subsets."),
    ("7", "Saved outputs and test scoring", "PARTLY SOLVED", "Corrected .joblib, .pth, histories, and validation predictions exist. Test outputs and older historical fit artifacts may remain external and could not be inventoried."),
    ("8", "Remove/guard test scoring", "SOLVED", "The corrected command scripts do not load or score test data."),
    ("9", "Lock before final test evaluation", "BLOCKED", "Git metadata and the held-out test evaluation lock are absent, so no final test scoring is performed."),
    ("10", "Cycle-number filtering", "SOLVED", "Corrected preprocessing selects cycle numbers <= horizon and pads absent cycle IDs with missing values."),
    ("11", "Cycle evidence", "SOLVED", "Evidence lists first cycle 2 and 9/29/99 available cycles for horizon 10/30/100 in rebuilt continuing-cell rows."),
    ("12", "Elastic-Net raw ΔQ features", "SOLVED", "Code declares epsilon 1e-12 and adds log variance, raw mean, minimum, maximum, and capacity-trend slope features."),
    ("13", "Elastic-Net training-only fitting", "SOLVED", "The corrected script fits selected l1_ratio 0.5 Elastic Net on training only and does not refit on validation."),
    ("14", "2-D CNN parameter cap", "SOLVED", "Corrected 2-D CNN trainable parameters are 14,769, below 250,000."),
    ("15", "Attention/no-attention ablation parity", "SOLVED", "Both host encoders use ReLU and the attention variant differs through its attention/context branch."),
    ("16", "One no-attention 1-D model", "SOLVED", "The corrected run trains no_attention at 10, 30, and 100; attention only at 100."),
    ("17", "Summary branch / missing indicators", "SOLVED", "Six summary values plus six missing indicators are declared; padding is indicated with missing=1."),
    ("18", "Notebook optional-label correction", "PARTLY SOLVED", "The README defines 100-cycle 2-D and attention fits as required. Notebook labels in archived development notebooks were not edited."),
    ("19", "15-minute fit check", "SOLVED", "The neural training loop has a 15-minute wall-time check and stop_reason 15_minute_check."),
    ("20", "Five corrected neural fits", "SOLVED", "Three no-attention 1-D, 2-D 100, and attention 100 runs completed on train/validation only."),
    ("21", "Fusion weight", "SOLVED", "Validation-only selection chose CNN weight 0.75 / Elastic-Net 0.25; no fusion fit was performed."),
    ("22", "Preliminary validation table", "SOLVED", "The 24-cell horizon sweep is filled from corrected predictions."),
    ("23", "Validation paired bootstrap", "SOLVED", "1,000 seed-22 paired draws reuse the same validation cell IDs across horizons and report model differences."),
    ("24", "Final paired bootstrap", "BLOCKED", "Requires locked final test predictions; test scoring has not been performed."),
    ("25", "Run-log supplement", "PARTLY SOLVED", "Dated rows exist for corrected runs. Original historical log is preserved; full superseded labels and historical provenance remain documentation work."),
    ("26", "Compute table", "PARTLY SOLVED", "Measured corrected run stages exist. Acquisition, struct parsing, repeated historical inference, and hardware/acquisition totals remain unavailable."),
    ("27", "Hash-rule reproduction", "SOLVED", "The split check reports 0 cells differing across all batches."),
    ("28", "T04_I3_cells and split summary", "SOLVED", "Both CSV reports exist under experiments/results/corrected_preprocessing."),
    ("29", "Core-experiment question/horizon scope", "PARTLY SOLVED", "README and scripts identify corrected scope; named-owner/reviewer and formal limits-of-claim documentation are incomplete."),
    ("30", "Cycle 1 / voltage grid evidence", "PARTLY SOLVED", "Cycle 1 is absent in the rebuilt continuing batch and is represented by padding; source grid-length/check evidence was not exported."),
    ("31", "Reference-run hardware/report", "BLOCKED", "Hardware/thread/CPU and first/last-loss evidence may be recoverable from corrected histories, but hardware/peak-memory acquisition evidence is not recorded."),
    ("32", "Readiness items/owners/risks", "BLOCKED", "Pool/exclusion IDs, two flagged cells, transferred sizes, package provenance, owner/reviewer assignments, and risk requests need named follow-up evidence."),
    ("33", "README command order", "SOLVED", "README lists commands from project root and documents the corrected development sequence."),
    ("34", "Environment/package pinning", "PARTLY SOLVED", "requirements.txt exists but versions are unpinned; MATLAB version is undocumented."),
    ("35", "Preflight protocol header check", "SOLVED", "The issued split and target files are present and validate_split confirms the issued headers/assignments."),
]


def add_status_paragraph(document, status):
    paragraph = document.add_paragraph()
    paragraph.add_run(status + ". ").bold = True
    return paragraph


document = Document()
section = document.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.75)
section.right_margin = Inches(0.75)

title = document.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("I3 Feedback Checkpoint")
run.bold = True
run.font.size = Pt(18)

subtitle = document.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.add_run("Dated 18 November 2026").bold = True

summary = document.add_table(rows=1, cols=2)
summary.style = "Table Grid"
summary.rows[0].cells[0].text = "Status"
summary.rows[0].cells[1].text = "Count"
counts = {}
for _, _, status, _ in checkpoints:
    counts[status] = counts.get(status, 0) + 1
for status in ("SOLVED", "PARTLY SOLVED", "BLOCKED", "NOT RECONSTRUCTABLE"):
    if status in counts:
        row = summary.add_row().cells
        row[0].text = status
        row[1].text = str(counts[status])

document.add_heading("Executive result", level=1)
document.add_paragraph(
    "Corrected code and validation evidence now cover preprocessing, elastic-net fitting, "
    "the five neural fits, fusion, and validation bootstrap. Items requiring archived external "
    "files, Git metadata, named owners, or final test lock remain explicitly blocked rather than inferred."
)

document.add_heading("Checkpoint results", level=1)
for number, name, status, evidence in checkpoints:
    document.add_heading(f"{number}. {name}", level=2)
    p = document.add_paragraph()
    p.add_run(status).bold = True
    document.add_paragraph(evidence)

document.add_heading("Key corrected validation results", level=1)
document.add_paragraph(
    "Elastic Net RMSE: 421.461 (10), 372.133 (30), 292.954 (100). "
    "Mean-life RMSE: 434.754 at all horizons. "
    "No-attention 1-D CNN RMSE: 366.393 (10), 285.962 (30), 230.170 (100). "
    "2-D CNN 100 RMSE: 422.047. Attention 100 RMSE: 241.965."
)
document.add_paragraph(
    "Selected fusion for 100 cycles: 0.75 CNN + 0.25 Elastic Net, validation RMSE 227.241."
)
document.add_paragraph(
    "Validation paired-bootstrap 95% intervals: horizon 10 difference -55.068 [-153.878, 66.581]; "
    "horizon 30 -86.170 [-178.074, 1.642]; horizon 100 -62.784 [-137.326, 61.344] "
    "(CNN minus Elastic Net RMSE)."
)

document.add_heading("Evidence files", level=1)
for path in [
    "experiments/results/horizon_sweep/validation_horizon_sweep.csv",
    "experiments/results/fusion/validation_weight_selection.csv",
    "experiments/results/bootstrap/validation_paired_bootstrap_summary.csv",
    "experiments/results/corrected_preprocessing/T04_I3_split_summary.csv",
    "experiments/results/corrected_preprocessing/T04_I3_cells.csv",
    "experiments/results/corrected_preprocessing/continuing_cell_cycle_evidence.csv",
]:
    document.add_paragraph(path)

document.save(OUTPUT)
print(OUTPUT)
