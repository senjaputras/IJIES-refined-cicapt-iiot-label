# Process-tree Label Reconstruction for CICAPT-IIoT

Reproducibility materials for the manuscript:

**Process-tree Label Reconstruction: Refined Attack Labels for Child Processes of Unrecorded Parents in CICAPT-IIoT**

Senja Putra Sundara and Vera Suryani, Telkom University, Indonesia  
International Journal of Intelligent Engineering and Systems (IJIES)

## Overview

Missing parent-process records can interrupt attack-label propagation in provenance datasets. This study proposes a deterministic process-tree reconstruction method that preserves the official CICAPT-IIoT labels and recovers potentially unlabeled campaign members without tuning a PID-gap threshold. Campaign command evidence and annotation validation are evaluated separately from the reconstruction rule. Detector predictions are not used to assign refined labels.

The reconstruction recovers 7,052 process keys (14,104 process records). Campaign command evidence corroborates 7,051 of these processes. The refined labels represent campaign membership, not necessarily a malicious action or a verified historical parent-child edge.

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
  detector/
    training/                       # Original DualSTGNN-HFA notebook
    input_preparation/              # Provenance replay and CSV separation
    inference/                      # Checkpoint, feature encoders and predictions
    confusion_matrix/               # Original detector evaluation
    sensitivity_analysis/           # Label-error and residual-alert analysis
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
- A compatible PyTorch and PyTorch Geometric environment for detector training and inference (scikit-learn 1.6.1 for the original encoders).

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

The reconstruction generates `ghost_decisions.csv`, `promoted_processes.csv`, `process_labels.csv` and `Phase2_Provenance_corrected.csv`. Corroboration analyzes these outputs without modifying their labels.

### 2. Independent annotation validation

The manuscript reports three auditors evaluating the same 64 stratified process cases (MOE 20%): 31 recovered processes, 17 rejected-family children and 16 matched benign controls. Sampling used a 90% confidence level, a conservative proportion of 0.5, and the Cochran finite population correction for the applicable strata. Agreement was calculated before majority-vote aggregation.

The public repository provides an anonymized example response from one auditor in `experiments/independent_audit/`, to illustrate the annotation format and individual assessment. The sampling and analysis scripts, complete auditor response set, and researcher-only case maps are not included. The example alone cannot reproduce the aggregate agreement statistics or majority-vote results in Table 6. The full annotation methodology and reported findings are described in Section 5.3 of the manuscript.

### 3. Reconstruction robustness experiments

From the repository root, make the shared core modules available to both anchor scripts (Bash):

```bash
export PYTHONPATH="$PWD/core/scripts:${PYTHONPATH:-}"
python experiments/random_anchor/scripts/random_anchor_test.py --phase2 data/original/Phase2_Provenance.csv --phase1 data/original/Phase1_Provenance.csv --draws 1000 --seed 42 --out experiments/random_anchor/results
python experiments/anchor_contamination/scripts/anchor_contamination.py data/original/Phase2_Provenance.csv experiments/anchor_contamination/inputs/ground_truth_phase2.csv experiments/anchor_contamination/inputs/attack_info.csv --draws 1000 --seed 42 --out experiments/anchor_contamination/results
```

For the controlled missing-record and exploratory temporal experiments:

```bash
cd experiments/controlled_missing_record_and_temporal
python scripts/controlled_missing_record.py ../../data/original/Phase2_Provenance.csv inputs/R22_reference_cases_candidates.csv inputs/ground_truth_phase2.csv --output results/controlled
python scripts/temporal_extension.py ../../data/original/Phase2_Provenance.csv inputs/R22_reference_cases_candidates.csv inputs/ground_truth_phase2.csv --output results/temporal
cd ../..
```

The temporal extension is exploratory and does not alter the primary refined labels.

### 4. Detector evaluation

Use the original training notebook, `DualSTGNN_HFA_MacroStage_APT_v1_1_augfirst.ipynb`, in `experiments/detector/training/`. It trains on the official labels, despite the filename of its Phase 2 input. Its archived configuration and checkpoint metadata agree; exact retraining requires the original `phase2_refined_scenario1_nr_benign.csv` input, which has not yet been verified. Adapt the notebook's Google Colab paths to your environment.

**Input preparation.** The original `provenance_replay.py` separates provenance records into node and edge CSV files. From the repository root:

```bash
cd experiments/detector/input_preparation
mkdir -p results
python provenance_replay.py --input ../../../data/original/Phase1_Provenance.csv --batch-rows 300000 --sleep 0 --nodes-out results/live_nodes_phase1.csv --edges-out results/live_edges_phase1.csv
python provenance_replay.py --input ../../../data/original/Phase2_Provenance.csv --batch-rows 300000 --sleep 0 --nodes-out results/live_nodes_phase2.csv --edges-out results/live_edges_phase2.csv
cd ../../..
```

Phase 1 outputs match the archived inference inputs byte for byte. Phase 2 outputs match all 35 shared original columns; the archived files additionally contain 14 LCALA metadata columns that are not model features. For exact historical inference, use the four archived graph CSVs (from `live_phase.zip`) in `experiments/detector/inference/inputs/`:

```text
e50a51503b92ab85ab0cf195f96a5459dbe07345f95a8273e0f3db6c0444c9a7  live_nodes_phase1.csv
77cef3aac2e8acfe3bbbe30fc582e1ddef8659df869bb6286b7a9723b0d3c2e8  live_edges_phase1.csv
08a409f65e01231412df7a8eb0ae51d51008ed6b9801f4e730294463e223fb30  live_nodes_phase2.csv
b671fa408d0fd6703b1c6e58ac7125f549495af861ea41b27be292db0111b0e1  live_edges_phase2.csv
```

**Inference.** Use a compatible environment with PyTorch and PyTorch Geometric. The original checkpoint and feature encoders are retained in the inference folder. From the repository root:

```bash
cd experiments/detector/inference
python -m pip install -r requirements.txt
sha256sum -c checksums.sha256
mkdir -p results
python run_inference_patched.py --model dualstgnn_hfa_macrostage_best.pt --encoders feature_encoders.pkl --nodes inputs/live_nodes_phase1.csv --edges inputs/live_edges_phase1.csv --once --centres all --lookback 4400 --threshold 0.75 --out results/phase1.jsonl
python run_inference_patched.py --model dualstgnn_hfa_macrostage_best.pt --encoders feature_encoders.pkl --nodes inputs/live_nodes_phase2.csv --edges inputs/live_edges_phase2.csv --once --centres all --lookback 4327 --threshold 0.75 --out results/phase2.jsonl
cd ../../..
```

These settings reproduce the archived candidate-window structures but have not been verified through a fresh model forward pass. The original archived predictions contain 10,117 Phase 1 decisions (103 alerts) and 29,591 Phase 2 decisions (14,534 alerts). Use fresh output files, because the original inference script appends to existing JSONL.

For Table 14, copy the archived prediction JSONL files from `inference/expected/` into `confusion_matrix/inputs/` alongside its original ground truth CSVs. From the repository root:

```bash
cd experiments/detector/confusion_matrix
python full_confusion_matrix_eval.py --ground-truth inputs/ground_truth_phase2.csv --phase2-alerts inputs/inference_alerts_phas2_default.jsonl --phase1-alerts inputs/inference_alerts_phase1_default.jsonl
python full_confusion_matrix_eval.py --ground-truth inputs/ground_truth_phase2_corrected.csv --phase2-alerts inputs/inference_alerts_phas2_default.jsonl --phase1-alerts inputs/inference_alerts_phase1_default.jsonl
cd ../../..
```

The Phase 2 log filename intentionally retains its historical spelling. Do not substitute a different prediction file.

For Tables 15–16, use the sensitivity-analysis package, which contains the same archived predictions:

```bash
cd experiments/detector/sensitivity_analysis
python detector_evaluation.py --phase1-data ../../../data/original/Phase1_Provenance.csv --phase2-refined ../../../data/refined/Phase2_Provenance_corrected.csv --out results
cd ../../..
```

These evaluations keep predictions fixed and compare them under the official and refined labels on the training capture. They are not independent tests of detector generalization.

### 5. Comparative classifiers

From the repository root:

```bash
cd experiments/comparative_classifier
python -m pip install -r requirements.txt
python R15_R24_classifier_experiment.py inputs/Phase2_Provenance_corrected.csv inputs/R17_action_mapping.csv inputs/attack_info.csv --out results
cd ../..
```

Use the original historical input retained in this component. Add `--prepare-only` for data preparation and split verification only (use a separate output directory). The original experiment compares official and refined training labels across representations, eight classifiers and grouped/tactic-holdout protocols.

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
| Detector training, inference and evaluation | Sections 5.5–5.6; Tables 12–16 |
| Comparative classifier experiment | Section 5.7; Tables 17, 19–24 |
| DARPA applicability checks | Section 5.8; Table 25 |

## Verification scope

- The reconstruction, corroboration, anchor experiments, controlled missing-record and temporal results, archived prediction evaluation and DARPA diagnostics have been checked against the corresponding archived outputs or manuscript results.
- The exploratory temporal implementation was reconstructed from the documented method and verified against the reported results. Annotation sampling and aggregation were checked separately using the retained research artifacts, but the public annotation example does not permit independent reproduction of Table 6.
- The training notebook and checkpoint metadata match the reported configuration. Inference graph structures were verified; fresh model training and probability regeneration were not performed in the verification environment.
- Comparative classifier preparation reproduces the archived splits and mapping. The archived model results were checked; all classifier fits were not rerun.
- DARPA diagnostics were rerun on extracted capture records; original raw JSON extraction was not rerun.

Use fresh output directories when repeating experiments and retain the supplied checksums and expected results. Small differences in numerical rounding or training environments should not be confused with changes in label assignments.

## Citation and attribution

If you use these materials, please cite:

> S. P. Sundara and V. Suryani, “Process-tree Label Reconstruction: Refined Attack Labels for Child Processes of Unrecorded Parents in CICAPT-IIoT,” manuscript submitted to the International Journal of Intelligent Engineering and Systems (IJIES).

Please also cite the published CICAPT-IIoT dataset paper and the associated thesis listed in the Data section, as well as the original DualSTGNN research when using the model components. The final publication details and DOI can be added once assigned.
