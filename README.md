# Process-tree Label Reconstruction for CICAPT-IIoT

Dataset refinement and reproducibility materials for the manuscript:

**Process-tree Label Reconstruction: Refined Attack Labels for Child Processes of Unrecorded Parents in CICAPT-IIoT**

Senja Putra Sundara and Vera Suryani, Telkom University, Indonesia  
International Journal of Intelligent Engineering and Systems (IJIES)

## Overview

Missing parent-process records can interrupt attack-label propagation in provenance datasets. This study proposes a deterministic process-tree reconstruction method that preserves the official CICAPT-IIoT labels and recovers potentially unlabeled campaign members without tuning a PID-gap threshold. Campaign command evidence and annotation validation are evaluated separately from the reconstruction rule. Detector predictions are not used to assign refined labels.

The reconstruction recovers 7,052 process keys (14,104 process records). Campaign command evidence corroborates 7,051 of these processes. The refined labels represent campaign membership, not necessarily a malicious action or a verified historical parent-child edge.

The repository focuses on dataset reconstruction, annotation validation, robustness experiments, and evaluation of the refined labels. Detector evaluation uses fixed, archived predictions; detector training notebooks, model weights, feature encoders, input-preparation code, and inference implementations are not included.

## Repository structure

```text
data/
  original/                         # Original labels, corrected CSV parsing
  refined/                          # Refined labels from the current reconstruction
  historical/                       # Exact historical classifier input
core/                               # Reconstruction, corroboration, Figures 2–3
experiments/
  independent_audit/                # Example response from one auditor
  random_anchor/                    # Random-anchor and PID-gap comparisons
  anchor_contamination/             # Anchor contamination and action-level analysis
  controlled_missing_record_and_temporal/
  Detector Evaluation/               # Original confusion-matrix evaluation
  comparative_classifier/           # Grouped and tactic-holdout experiments
  darpa_applicability/               # THEIA and TRACE applicability checks
```

This README provides the instructions for all components. Preserve their input files, expected results, dependency specifications, checksums, internal directory structure and original CSV delimiters. A separate README for each component is not required.

## Data

The original dataset is CICAPT-IIoT 2024, released by the Canadian Institute for Cybersecurity at the University of New Brunswick.

- **Dataset:** [CIC APT IIoT Dataset 2024 — official download page](https://www.unb.ca/cic/datasets/iiot-dataset-2024.html).
- **Dataset publication:** E. Ghiasvand, S. Ray, S. Iqbal, S. Dadkhah, and A. A. Ghorbani, “Resilience Against APTs: A Provenance-Based IIoT Dataset for Cybersecurity Research,” in *Mobile and Ubiquitous Systems: Computing, Networking and Services (MobiQuitous 2024)*, LNICST, vol. 634, pp. 121–144, Springer, 2026. [DOI: 10.1007/978-3-032-10554-7_7](https://doi.org/10.1007/978-3-032-10554-7_7).
- **Thesis:** E. Ghiasvand, *Resilience Against APTs: A Provenance-Based Dataset and Attack Detection Framework*, Master of Computer Science thesis, University of New Brunswick, June 2024. [UNB Scholar](https://unbscholar.lib.unb.ca/handle/1882/38065).

| Path relative to repository root | Purpose |
| --- | --- |
| `data/original/Phase1_Provenance.csv` | Phase 1 benign capture |
| `data/original/Phase2_Provenance.csv` | Phase 2 capture with corrected CSV parsing and unchanged official labels |
| `data/refined/Phase2_Provenance_corrected.csv` | Current complete refined export |
| `data/historical/Phase2_Provenance_corrected.csv` | Historical exact input for comparative classifiers (also retained in the classifier package) |

The official label column is preserved; the new label is stored in `label_corrected`. The current and historical refined exports have different schemas and must not be substituted for one another.

### Dataset SHA-256

```text
195f3180f0853d23bade70517b4a3edb81d905b86bfc0f0eae249a0df61edfe4  data/original/Phase1_Provenance.csv
7f858f479e90ccbe27c3d4f487ddf2f15a26ad0bfa7f472abff3aa68e332976d  data/original/Phase2_Provenance.csv
64a267b4c4930083855433329924165639c24a5b926edc7e8bdf193947335ac8  data/refined/Phase2_Provenance_corrected.csv
86471035603e93b6044eb2d6dc29637f0020ec84ce8027f29a84f17734164386  data/historical/Phase2_Provenance_corrected.csv
```

Obtain third-party datasets from their authorized sources and preserve their original attribution and redistribution conditions. The large DARPA captures are external inputs; see Section 6 below for capture names, preparation and verification.

## Requirements

- Python 3.12 for the core reconstruction and shared anchor experiments.
- Python 3.10+ for controlled missing-record and temporal experiments.
- Python 3.10.12 and the pinned dependencies for comparative classifiers.
- Python 3.10+ and pandas for the original confusion-matrix evaluation.

Use separate virtual environments where package versions differ. Install the dependencies from the corresponding requirements file, where provided.

## Reproducing the results

### 1. Process-tree label reconstruction

Run from the repository root:

```bash
python -m pip install -r core/requirements.txt
python core/scripts/tree_reconstruction.py --self-test
python core/scripts/tree_reconstruction.py data/original/Phase2_Provenance.csv --out core/results/reconstruction
python core/scripts/corroboration_analysis.py data/original/Phase2_Provenance.csv --reconstruction-dir core/results/reconstruction --out core/results/corroboration
python core/scripts/plot_figures.py core/results/reconstruction/process_labels.csv --out core/results/figures
```

The reconstruction generates `ghost_decisions.csv`, `promoted_processes.csv`, `process_labels.csv` and `Phase2_Provenance_corrected.csv`. Corroboration reads the saved label and missing-parent ledgers and the original capture, and writes its six evidence/summary CSVs and a run manifest separately. Corroboration never changes the reconstruction output.

### 2. Independent annotation validation

The manuscript reports three auditors evaluating the same 64 stratified process cases (MOE 20%): 31 recovered processes, 17 rejected-family children and 16 matched benign controls. Sampling used a 90% confidence level, a conservative proportion of 0.5, and the Cochran finite population correction for the applicable strata. Agreement was calculated before majority-vote aggregation.

The public repository provides an anonymized example response from one auditor in `experiments/independent_audit/`, to illustrate the annotation format and individual assessment. The sampling and analysis scripts, complete auditor response set, and researcher-only case maps are not included. The example alone cannot reproduce the aggregate agreement statistics or majority-vote results in Table 6. The full annotation methodology and reported findings are described in Section 5.3 of the manuscript.

### 3. Reconstruction robustness experiments

These experiments evaluate the robustness, limitations, and applicability of the proposed reconstruction rule.

#### 3.1 Random-anchor test — Section 5.4.1 / Table 7

This experiment evaluates unintended label propagation when randomly selected PIDs are used instead of official attack anchors.

Run from the repository root:

```bash
export PYTHONPATH="$PWD/core/scripts:${PYTHONPATH:-}"

python experiments/random_anchor/scripts/random_anchor_test.py \
  --phase2 data/original/Phase2_Provenance.csv \
  --phase1 data/original/Phase1_Provenance.csv \
  --draws 1000 \
  --seed 42 \
  --out experiments/random_anchor/results
```

The experiment selects 110 distinct anchors per draw from 4,941 Phase 1 and 5,281 Phase 2 candidate PIDs. Phase 2 excludes originally labeled and recovered PIDs.

Each phase uses 1,000 draws, with seed 42 for Phase 2 and seed 43 for Phase 1. All compared rules use the same random draws. Promoted processes are counted using distinct (PID, PPID) keys.

Overlap with the corroboration set K does not constitute independent ground-truth validation. Unintended promotions are not necessarily false-positive labels.

**Outputs:**

- `placebo_draws_phase1.csv` — individual Phase 1 draws.
- `placebo_draws_phase2.csv` — individual Phase 2 draws, including overlap with K and official anchors.
- `placebo_summary.csv` — aggregate statistics.
- `table7_rows.md` — results formatted for Table 7.

The `_d0` variants are inclusive diagnostic comparisons, not the comparators reported in Table 7. The 95th percentile follows the archived implementation's integer conversion.

#### 3.2 Anchor contamination — Section 5.4.1 / Tables 8–10

This experiment evaluates the effect of incorrect anchors on process recovery, unintended promotions, and campaign-action recovery.

Run from the repository root:

```bash
export PYTHONPATH="$PWD/core/scripts:${PYTHONPATH:-}"

python experiments/anchor_contamination/scripts/anchor_contamination.py \
  data/original/Phase2_Provenance.csv \
  experiments/anchor_contamination/inputs/ground_truth_phase2.csv \
  experiments/anchor_contamination/inputs/attack_info.csv \
  --draws 1000 \
  --seed 42 \
  --out experiments/anchor_contamination/results
```

Each condition uses 1,000 draws and 110 total anchors. Partial contamination replaces 6, 11, or 22 official anchors with randomly selected PIDs, corresponding to nominal contamination levels of 5%, 10%, and 20%.

The experiment evaluates recovery of the 7,051 corroborated processes in K and additional promotions outside the official and recovered PID sets.

Campaign-action recovery is evaluated across 45 reference actions covering all 7,052 recovered processes. Action identity is established using PID and normalized tactic. Thirteen cleanup entries without recovered reference groups are excluded from the macro-action denominator.

**Outputs:**

- `anchor_draws.csv` — individual random and contaminated-anchor draws.
- `anchor_summary.csv` — aggregate recovery and promotion statistics.
- `campaign_action_mapping.csv` — recovered-process mapping to campaign actions.
- `campaign_action_reference.csv` — reference campaign-action groups.
- `attack_info_coverage.csv` — coverage of documented campaign actions.
- `action_draws.csv` — per-draw action-level recovery.
- `action_summary.csv` — aggregate action-level recovery.
- `contamination_action_summary.csv` — action recovery across contamination levels.
- `macro_action_draws.csv` — equal-weight action recovery per draw.
- `macro_action_summary.csv` — aggregate macro-action recovery.
- `run_manifest.json` — input checksums, configuration, and software versions.
- `tables_8_10.md` — results formatted for Tables 8–10.

The campaign-action mapping is also used as an input to the comparative classifier experiment.

#### 3.3 Controlled missing-record experiment — Section 5.4.2 / Table 11

This experiment evaluates tree continuity and PID proximity under controlled removal of recorded parent processes.

The input file `inputs/missing_parent_reference_cases.csv` (originally named `R22_reference_cases_candidates.csv`) contains a fixed inventory of 353 recorded parent processes selected from CICAPT-IIoT Phase 2: 41 officially labeled attack parents and 312 routine background candidates. Four cases without a preceding official anchor are reported as abstentions, leaving 349 primary evaluation cases.

The inventory records parent and child PID–PPID relationships, original labels, record IDs, and the preceding official anchor. The supplied scripts validate this fixed inventory against the provenance records and official ground truth; they do not regenerate the inventory. Rename the original reference CSV to `missing_parent_reference_cases.csv` without changing its contents. For each trial, the target parent records are removed and positive labels of recorded descendants are masked. The original reference labels are retained only for evaluation.

Run from the repository root:

```bash
cd experiments/controlled_missing_record_and_temporal

python scripts/controlled_missing_record.py \
  ../../data/original/Phase2_Provenance.csv \
  inputs/missing_parent_reference_cases.csv \
  inputs/ground_truth_phase2.csv \
  --output results/controlled

cd ../..
```

**Outputs:**

- `case_results.csv` — individual reference-case decisions.
- `metrics.csv` — precision, coverage, and confusion matrix counts.
- `paired_comparison.csv` — comparison between reconstruction rules.
- `run_metadata.json` — configuration, input checksums, and verification results.

Table 11 uses the primary parent-case evaluation. The routine NetworkManager candidates are negative reference proxies, not independently verified benign ground truth.

#### 3.4 Exploratory temporal extension — Section 5.4.2 / Table 11

This experiment investigates whether local timestamp information improves the discrimination of structural continuity.

The evaluation uses the same controlled missing-record reference cases. Four temporal thresholds (1, 2, 4, and 10 seconds) are evaluated alongside a temporal-only comparator at 4 seconds.

The temporal width is calculated using the timestamps of the nearest recorded processes below and above the missing parent PID. The removed parent's timestamp is not used to make reconstruction decisions.

Run from the repository root:

```bash
cd experiments/controlled_missing_record_and_temporal

python scripts/temporal_extension.py \
  ../../data/original/Phase2_Provenance.csv \
  inputs/missing_parent_reference_cases.csv \
  inputs/ground_truth_phase2.csv \
  --output results/temporal

cd ../..
```

The temporal extension imports `controlled_missing_record.py`. Both scripts must remain in the same directory. The two experiments use the same fixed reference-case inventory.

**Outputs:**

- `temporal_case_results.csv` — individual temporal reconstruction decisions.
- `temporal_metrics.csv` — precision, coverage, and confusion matrix counts.
- `temporal_baseline.csv` — verification against the unmodified capture.
- `temporal_run_metadata.json` — configuration, assumptions, and input checksums.
- `table11_temporal_rows.md` — temporal results formatted for Table 11.

All four combined temporal thresholds preserve the original 51 accepted parents and 7,052 recovered process keys on the unmodified capture.

The temporal extension is exploratory and does not replace the original parameter-free reconstruction rule or modify the primary refined labels.

#### Verification

Each experiment uses the original provenance captures with corrected CSV parsing and unchanged official labels, rather than the refined-label dataset.

Generated results are stored under `results/`. The supplied `expected/` directories contain archived reference outputs and verification records for comparison.


### 4. Detector evaluation — Section 5.5 / Table 14

The original script evaluates the same archived DualSTGNN-HFA predictions against the official and refined labels. It does not perform detector training or inference.

Use the existing `experiments/Detector Evaluation/` folder. Place the two archived prediction files in its existing `inputs/` directory alongside the supplied ground-truth files:

```text
Detector Evaluation/
  full_confusion_matrix_eval.py
  inputs/
    ground_truth_phase2.csv
    ground_truth_phase2_corrected.csv
    inference_alerts_phase1_default.jsonl
    inference_alerts_phas2_default.jsonl
  expected/
    official.txt
    refined.txt
```

The Phase 1 and Phase 2 JSONL files contain 10,117 and 29,591 archived decisions, respectively, including non-alerts. Preserve the historical spelling `phas2` in the Phase 2 filename. Do not substitute a different Phase 2 prediction run.

From the repository root:

```bash
cd "experiments/Detector Evaluation"
python -m pip install pandas

python full_confusion_matrix_eval.py \
  --ground-truth inputs/ground_truth_phase2.csv \
  --phase2-alerts inputs/inference_alerts_phas2_default.jsonl \
  --phase1-alerts inputs/inference_alerts_phase1_default.jsonl > official.txt

python full_confusion_matrix_eval.py \
  --ground-truth inputs/ground_truth_phase2_corrected.csv \
  --phase2-alerts inputs/inference_alerts_phas2_default.jsonl \
  --phase1-alerts inputs/inference_alerts_phase1_default.jsonl > refined.txt

cd ../..
```

Compare the generated `official.txt` and `refined.txt` with those in `expected/`. Use the record-level Phase 1 and Phase 2 confusion matrices for Table 14. Tables 12–13 (detector configuration and offline testing), Table 15 (sensitivity analysis), and the full Table 16 residual-alert breakdown are outside the reproduction scope of this original script. No additional detector package is required for Table 14.

The archived prediction files have the following SHA-256 checksums:

```text
3bd09599c9f503a522e4f1f3b725746de29c3f9b2855e07cf3e7497bb496ab00  inputs/inference_alerts_phase1_default.jsonl
ad06d0add6ea365c91c07533785560ba6dcc3e4c48ecba66f1ca5fe1161f88a0  inputs/inference_alerts_phas2_default.jsonl
```

### 5. Comparative classifiers

From the repository root:

```bash
cd experiments/comparative_classifier
python -m pip install -r requirements.txt
python comparative_classifier_experiment.py inputs/Phase2_Provenance_corrected.csv inputs/campaign_action_mapping.csv inputs/attack_info.csv --out results
cd ../..
```

Use the original historical dataset retained in this component. The supplied `inputs/campaign_action_mapping.csv` is identical to `experiments/anchor_contamination/results/campaign_action_mapping.csv`, generated by `anchor_contamination.py`. It associates recovered processes with campaign actions for action-level and process-family evaluation. The archived `expected/run_manifest.json` retains the original execution paths and script hash. Add `--prepare-only` for data preparation and split verification only (use a separate output directory). The original experiment compares official and refined training labels across representations, eight classifiers and grouped/tactic-holdout protocols.

### 6. DARPA applicability checks

Obtain the external extracted DARPA Transparent Computing E3 capture CSVs and place them in `experiments/darpa_applicability/inputs/`:

- `theia-full.csv`: THEIA, extracted from `ta1-theia-e3-official-6r.json`.
- `trace-full.csv`: TRACE, 13 April 2018 slice, from `ta1-trace-e3-official-1.json` and its .1–.6 members.

The exact extracted CSV checksums are in `input_checksums.sha256`. To reproduce the THEIA extraction when the original archive is available, use the supplied `scripts/theia_extract_full.py`:

```bash
cd experiments/darpa_applicability
python scripts/theia_extract_full.py inputs/theia-full.csv /path/to/ta1-theia-e3-official-6r.json.tar.gz
cd ../..
```

For the diagnostics, run from the repository root:

```bash
cd experiments/darpa_applicability
python -m pip install -r requirements.txt
sha256sum -c checksums.sha256
sha256sum -c input_checksums.sha256
python scripts/theia_gap_diagnose.py inputs/theia-full.csv results/theia_diag
python scripts/gap_origin_check.py inputs/theia-full.csv results/theia_origin
python scripts/theia_gap_diagnose.py inputs/trace-full.csv results/trace_diag
python scripts/gap_origin_check.py inputs/trace-full.csv results/trace_origin
cd ../..
```

The TRACE CSV is large; the original diagnostic scripts filter to SUBJECT_PROCESS. The extracted CSVs and diagnostic outputs were verified; raw JSON extraction was not independently validated. This experiment checks the assumptions of the reconstruction rule rather than applying label reconstruction to DARPA.

## Mapping to the manuscript

| Component | Manuscript results |
| --- | --- |
| Core reconstruction and corroboration | Sections 4, 5.1–5.2; Tables 3–5; Figures 2–3 |
| Independent annotation validation (example only) | Section 5.3; Table 6 |
| Random anchor and anchor contamination | Section 5.4.1; Tables 7–10 |
| Controlled missing-record and temporal extension | Section 5.4.2; Table 11 |
| Original detector evaluation (archived predictions) | Section 5.5; Table 14 |
| Comparative classifier experiment | Section 5.7; Tables 17–24 |
| DARPA applicability checks | Section 5.8; Table 25 |

## Verification scope

- The reconstruction, corroboration, anchor experiments, controlled missing-record and temporal results, archived prediction evaluation and DARPA diagnostics have been checked against the corresponding archived outputs or manuscript results.
- The exploratory temporal implementation was reconstructed from the documented method and verified against the reported results. Annotation sampling and aggregation were checked separately using the retained research artifacts, but the public annotation example does not permit independent reproduction of Table 6.
- The original detector evaluation reproduces Table 14 from archived predictions. Training, inference, offline testing, label-error sensitivity, and the complete residual-alert breakdown are outside this repository's detector-evaluation scope.
- Comparative classifier preparation reproduces the archived splits and mapping. The archived model results were checked; all classifier fits were not rerun.
- DARPA diagnostics were rerun on extracted capture records; original raw JSON extraction was not rerun.

Use fresh output directories when repeating experiments and retain the supplied checksums and expected results. Small differences in numerical rounding or training environments should not be confused with changes in label assignments.

## Citation and attribution

If you use these materials, please cite:

> S. P. Sundara and V. Suryani, “Process-tree Label Reconstruction: Refined Attack Labels for Child Processes of Unrecorded Parents in CICAPT-IIoT,” manuscript submitted to the International Journal of Intelligent Engineering and Systems (IJIES).

Please also cite the published CICAPT-IIoT dataset paper and the associated thesis listed in the Data section. When using the archived predictions, cite the original DualSTGNN research. The final publication details and DOI can be added once assigned.
