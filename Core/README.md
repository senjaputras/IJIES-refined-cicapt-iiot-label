# CICAPT-IIoT — separated core (Sections 4, 5.1 and 5.2)

This package separates Algorithm 1 from its corroboration analysis. It is a
tested core component, not the full paper reproduction package.

## Run

Use a new output directory and the original capture matching checksums.sha256.
Raw captures are not bundled. Install requirements.txt in Python 3.12.

```bash
pip install -r requirements.txt
python scripts/tree_reconstruction.py --self-test
python scripts/tree_reconstruction.py data/Phase2_Provenance.csv --out results/reconstruction
python scripts/corroboration_analysis.py data/Phase2_Provenance.csv --reconstruction-dir results/reconstruction --out results/corroboration
python scripts/plot_figures.py results/reconstruction/process_labels.csv --out results/figures
```

## Output

Algorithm 1 writes exactly four CSVs:
- ghost_decisions.csv — missing-parent acceptance decisions
- promoted_processes.csv — promoted process keys
- process_labels.csv — official and reconstructed labels
- Phase2_Provenance_corrected.csv — complete export (omit with --no-full)

The rule does not use command-line or temporal criteria. The CLI retains
command lines and timestamps for reporting and the Section 5.1 PID-order check.

Corroboration reads the saved label and missing-parent ledgers and the original
capture, and writes its six evidence/summary CSVs and a run manifest separately.
Corroboration never changes the reconstruction output.

## Tested results

- Algorithm 1: 51 accepted missing parents, 7,052 promoted process keys,
  14,104 changed process records.
- Corrected CSV SHA-256: 64a267b4c4930083855433329924165639c24a5b926edc7e8bdf193947335ac8.
- The decision ledger and corrected export match the preceding integrated
  implementation byte for byte. The two process tables match after removing
  the corroboration-only in_K column.
- All six corroboration CSVs match the preceding implementation byte for byte.
  C1=7,005, C2=46, K=7,051, with 7,051/7,052 recovered processes in K.
- Figures 2 and 3 generated from the separated process_labels.csv.

The historical classifier export in compatibility/ is kept only for the exact
archived R15 input (SHA-256
86471035603e93b6044eb2d6dc29637f0020ec84ce8027f29a84f17734164386).
It is not the primary Algorithm 1 implementation. Run it separately only if
needed to reproduce the older classifier schema.

## Remaining planned scripts

| Script | Manuscript scope |
|---|---|
| random_anchor_test.py | 5.4.1, Table 7, Phase 1/2 random anchors and PID baselines |
| anchor_contamination.py | 5.4.1, Tables 8–10, contamination, campaign-action recovery, sampling-pool comparison |
| controlled_missing_record.py | 5.4.2, Table 11, original rule and PID-gap comparators |
| temporal_extension.py | 5.4.2, Table 11, temporal-only and combined exploratory variants |
| audit_analysis.py | 5.3, human audit |
| detector_evaluation.py | 5.5–5.6, fixed predictions re-scoring |
| classifier_experiment.py | 5.7 |
| darpa_applicability.py | 5.8 |

These planned scripts are not yet included or verified in this package.
