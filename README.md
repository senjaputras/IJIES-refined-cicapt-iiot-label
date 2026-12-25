# Process-tree Label Reconstruction for CICAPT-IIoT

Dataset refinement and reproducibility materials for the manuscript:

**Process-tree Label Reconstruction: Refined Attack Labels for Child Processes of Unrecorded Parents in CICAPT-IIoT**

Senja Putra Sundara and Vera Suryani, Telkom University, Indonesia  
International Journal of Intelligent Engineering and Systems (IJIES)

## Overview

Missing parent-process records can interrupt attack-label propagation in provenance datasets. This study proposes a deterministic process-tree reconstruction method that preserves the official CICAPT-IIoT labels and recovers potentially unlabeled campaign members without tuning a PID-gap threshold. Campaign command evidence and annotation validation are evaluated separately from the reconstruction rule. Detector predictions are not used to assign refined labels.

The reconstruction recovers 7,052 process keys (14,104 process records). Campaign command evidence corroborates 7,051 of these processes. The additional labels are candidate annotations of campaign membership, not necessarily malicious actions or operationally verified historical parent-child relationships. The available evidence supports the assignments but does not conclusively establish all operational preconditions.

The repository provides reconstruction code, precondition diagnostics, independent annotation audit materials, robustness experiments, and fixed-prediction evaluation. The adapted DualSTGNN-HFA training notebook, checkpoint, feature encoders, inference implementation, and graph inputs are provided separately. Exact regeneration of the archived predictions has not been independently verified.

## Repository structure

```text
data/
  original/                         # Original labels, corrected CSV parsing
  refined/                          # Official labels plus candidate annotations
core/                               # Reconstruction, corroboration, Figures 2–3
experiments/
  tree-out/                         # Archived sampling inputs
  independent_audit/                # 64 cases, three auditors, sampling and analysis
  precondition_checks/              # P1–P4 diagnostics and assignment ledger
  random_anchor/                    # Random-anchor and PID-gap comparisons
  anchor_contamination/             # Anchor contamination and action-level analysis
  controlled_missing_record_and_temporal/
  Detector Evaluation/               # Original confusion-matrix evaluation
  comparative_classifier/           # Grouped and tactic-holdout experiments
  darpa_applicability/               # THEIA and TRACE applicability checks
```

Run commands from the repository root unless stated otherwise. Preserve input files, expected results, dependency specifications, checksums, internal directory structure, row ordering, and original CSV delimiters.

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

The official label column is preserved; the candidate annotation is stored separately in `label_corrected`. A change from 0 to 1 represents a reconstruction assignment conditional on the available evidence, not an operationally verified label. The current and historical refined exports have different schemas and must not be substituted for one another.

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
- Python 3.10+ for the independent audit (standard library only), controlled missing-record and temporal experiments.
- Python with pandas, NumPy and SciPy for precondition checks (verified with Python 3.12).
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

#### 1.1 Precondition checks — Sections 4.4, 5.1 and Table 25

Run from the repository root:

```bash
python3 -m pip install -r experiments/precondition_checks/requirements.txt
python3 experiments/precondition_checks/precondition_checks.py \
  data/original/Phase2_Provenance.csv \
  --out experiments/precondition_checks/reproduced_results
```

The script examines the original Phase 2 export and reconstructs candidate assignments without using existing corrected labels. It identifies PIDs with multiple PPIDs, executable images or disconnected same-PID provenance components automatically.

| Check | Phase 2 result |
| --- | --- |
| P1 — PID reuse | 12,443 distinct PIDs; one with multiple PPIDs, 224 with multiple executable images, none with disconnected same-PID components |
| P2 — PID namespace | 24,839 syscall process records; no namespace field; capture-specific mapping not independently verified |
| P3 — Timestamp ordering | 57 adjacent start-time reversals overall; none within accepted families; no available lower-PID start-time inversion at the 50 distinct accepted anchors |
| P4 — Capture-boundary screening | Earliest recorded child among 51 accepted missing parents appears 711.902 s after capture onset |

Compare with the archived CSVs in `experiments/precondition_checks/results/`:

- `summary.csv`: aggregate precondition and reconstruction diagnostics.
- `recorded_pid_identity_checks.csv`, `identity_review_records.csv`, `identity_review_edges.csv`: identity continuity and automatically identified records and edges requiring review.
- `namespace_checks.csv`: namespace fields and coverage, if present.
- `missing_parent_checks.csv`: ordering and boundary evidence for all 485 missing parents.
- `candidate_assignment_checks.csv`: the 7,052 individual recovered assignments, including anchor, missing parent, local timing, corroboration, and unresolved identity and namespace checks.

Same-PID provenance connectivity does not rule out unrecorded reuse. Observed execution times do not establish PID allocation times, and missing-parent identities and allocation times remain unobserved. The boundary distances are reported without introducing a tuned onset threshold. The ledger distinguishes candidate annotations from operationally verified labels; operational assignment remains abstained where the preconditions cannot be established. The diagnostic helper reproduces the same 51 accepted parent-to-anchor mappings as the archived reconstruction output on this capture.

### 2. Independent annotation validation

Three auditors independently assessed the same 64 stratified cases (nominal MOE 20%): 31 recovered processes, 17 rejected-family children and 16 executable-matched benign controls. Sampling without replacement used seed 20261201, a 90% confidence level, a conservative proportion of 0.5 and Cochran's finite population correction for the applicable strata. The nominal margin of error does not apply to the entire recovered population or to agreement statistics.

The auditors used identical case evidence and guidelines without access to the official or refined labels or the other auditors' judgments before submission. Assessments distinguish campaign membership (Q1), malicious action (Q2), and process-family attribution (Q3). Responses are Yes, No or Cannot determine; Q3 is not applicable when no reference process is provided. Agreement is calculated before majority voting, which requires at least two matching judgments.

#### 2.1 Sampling

The archived reconstruction outputs are retained in their original row order:

```text
experiments/
  tree-out/
    ghost_decisions.csv
    process_labels.csv
    promoted_processes.csv
  independent_audit/
    audit_sampling.py
    AUDITOR_GUIDE.docx
    ANSWERS-template.xlsx
    Technical Reference – MITRE Caldera.docx
    case/                           # 64 case evidence documents
    audit_result/
      analyze_audit.py
      MOE_20/
        PRIVATE_CASE_MAP.csv
        A1.csv
        A2.csv
        A3.csv
```

Run from the repository root:

```bash
python3 experiments/independent_audit/audit_sampling.py
```

The script reads the three CSVs from `experiments/tree-out/` and writes `experiments/independent_audit/sampling_results/MOE_20/PRIVATE_CASE_MAP.csv`. It preserves the historical nested draws internally to reproduce the original case identifiers; only the final 64-case sample is written. The regenerated map matches the archived map by case identifier, PID, reference PID, group and other sampling fields. Do not renumber the cases or overwrite the archived audit inputs.

The historical filename `PRIVATE_CASE_MAP.csv` identifies the researcher-only map used during the audit; it is released after the assessment for reproducibility. It contains the original and refined labels and the mapping between anonymized case identifiers and process records.

#### 2.2 Analysis — Section 5.3 / Table 6

The complete individual judgments are provided as A1, A2 and A3, together with their case evidence and guidelines. Run:

```bash
python3 experiments/independent_audit/audit_result/analyze_audit.py 20
```

The script validates the 64 case identifiers and individual responses, then writes the following under `audit_result/MOE_20/`:

- `agreement.csv` — pre-aggregation pairwise agreement and Fleiss' kappa.
- `initial_counts.csv` and `relationship_counts_initial.csv` — counts before voting.
- `majority_votes.csv` and `final_counts.csv` — individual votes and final majority counts.
- `table6.md` — reproduced manuscript table.

Expected overall agreement:

| Question | Eligible cases | Pairwise agreement | Fleiss' kappa |
| --- | ---: | ---: | ---: |
| Q1 | 64 | 92.71% | 0.8647 |
| Q2 | 64 | 87.50% | 0.7289 |
| Q3 | 57 | 76.61% | 0.6077 |

Seven cases without reference processes are excluded from Q3. The recovered group yields Q1 = 30/0/1, Q2 = 19/12/0 and Q3 = 30/0/1 (Yes/No/Cannot determine). The audit supports candidate annotations in the sampled cases; it does not establish exact historical ancestry or population-wide annotation accuracy.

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

Compare the generated `official.txt` and `refined.txt` with those in `expected/`. Use the record-level Phase 1 and Phase 2 confusion matrices for Table 14. Tables 12–13 (detector configuration and offline diagnostic testing), Table 15 (sensitivity analysis), and the full Table 16 residual-alert breakdown are outside the reproduction scope of this original script. No additional detector package is required for Table 14. For Table 15, the 10% hypothetical error scenario gives 12,862 true-positive records out of 14,534 alerts, or 88.50% precision (rounded to two decimal places).

The archived prediction files have the following SHA-256 checksums:

```text
3bd09599c9f503a522e4f1f3b725746de29c3f9b2855e07cf3e7497bb496ab00  inputs/inference_alerts_phase1_default.jsonl
ad06d0add6ea365c91c07533785560ba6dcc3e4c48ecba66f1ca5fe1161f88a0  inputs/inference_alerts_phas2_default.jsonl
```

#### 4.1 Adapted DualSTGNN-HFA materials (provided separately)

The downstream case study uses an adapted DualSTGNN-HFA model from a preliminary multi-stage detection study. It is not an exact reproduction of the original DualSTGNN paper. The adapted model uses a macro-stage head and a binary head, with class-stratified random splitting after augmentation rather than the temporal splitting described in the original study.

Table 13 reports **offline diagnostic results on a contaminated test split**, not independent held-out performance. The adapted implementation has training and validation label collisions, augmented training copies of 30.1% of test source windows, and cross-split node identities. Augmentation before splitting poses a potential risk in the original study as well, but the extent of overlap in that study cannot be established from its published description. These limitations do not change the fixed predictions used for Table 14.

The separate training notebook (`DualSTGNN_HFA_MacroStage_APT_v1_1_augfirst.ipynb`) and inference archive contain the adapted training implementation, trained checkpoint, feature encoders, inference scripts, four graph input CSVs and archived predictions. Keep the inference archive's internal directory layout.

For an attempted inference run, extract the separate inference archive and run from its root:

```bash
python3 -m pip install -r requirements.txt
sha256sum -c checksums.sha256
mkdir -p results
python3 run_inference_patched.py --model dualstgnn_hfa_macrostage_best.pt --encoders feature_encoders.pkl --nodes inputs/live_nodes_phase1.csv --edges inputs/live_edges_phase1.csv --once --centres all --lookback 4400 --threshold 0.75 --out results/phase1.jsonl
python3 run_inference_patched.py --model dualstgnn_hfa_macrostage_best.pt --encoders feature_encoders.pkl --nodes inputs/live_nodes_phase2.csv --edges inputs/live_edges_phase2.csv --once --centres all --lookback 4327 --threshold 0.75 --out results/phase2.jsonl
```

Use a compatible PyTorch/PyTorch Geometric environment and new output filenames because the script appends to existing JSONL files. These commands are provisional: the original invocation and exact regeneration of the archived JSONL files have not been independently verified. The four bundled graph inputs have the following checksums:

```text
e50a51503b92ab85ab0cf195f96a5459dbe07345f95a8273e0f3db6c0444c9a7  inputs/live_nodes_phase1.csv
77cef3aac2e8acfe3bbbe30fc582e1ddef8659df869bb6286b7a9723b0d3c2e8  inputs/live_edges_phase1.csv
08a409f65e01231412df7a8eb0ae51d51008ed6b9801f4e730294463e223fb30  inputs/live_nodes_phase2.csv
b671fa408d0fd6703b1c6e58ac7125f549495af861ea41b27be292db0111b0e1  inputs/live_edges_phase2.csv
```

The archived inference records remain the authoritative inputs for the reproducible fixed-prediction rescore in Section 4 above.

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
| CICAPT-IIoT precondition checks and assignment ledger | Sections 4.4, 5.1; CICAPT-IIoT column of Table 25 |
| Independent annotation validation (sampling, all three responses and analysis) | Section 5.3; Table 6 and agreement statistics |
| Random anchor and anchor contamination | Section 5.4.1; Tables 7–10 |
| Controlled missing-record and temporal extension | Section 5.4.2; Table 11 |
| Original detector evaluation (archived predictions) | Section 5.5; Table 14 |
| Adapted detector materials (separate; offline diagnostic only) | Sections 5.5–5.5.1; Tables 12–13 |
| Comparative classifier experiment | Section 5.7; Tables 17–24 |
| DARPA applicability checks | Section 5.8; Table 25 |


## Citation and Attribution

This repository accompanies the manuscript:

> S. P. Sundara and V. Suryani, “Process-tree Label Reconstruction: Refined Attack Labels for Child Processes of Unrecorded Parents in CICAPT-IIoT,” currently under review.

The formal citation and DOI will be added upon publication.

Users of these materials should also acknowledge the original CICAPT-IIoT dataset publication and the associated thesis listed in the Data section, as well as the DualSTGNN research when using the archived detector predictions.
