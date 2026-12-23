# Random-anchor test — Section 5.4.1 / Table 7

Add scripts/random_anchor_test.py to the existing scripts/ folder with
tree_reconstruction.py and corroboration_analysis.py from the separated core.
No additional Python dependencies are needed.

## Run

```bash
python scripts/random_anchor_test.py \
  --phase2 data/Phase2_Provenance.csv \
  --phase1 data/Phase1_Provenance.csv \
  --draws 1000 --seed 42 --out results/random_anchor
```

Use the exact provenance captures (SHA-256):
- Phase 1: 195f3180f0853d23bade70517b4a3edb81d905b86bfc0f0eae249a0df61edfe4
- Phase 2: 7f858f479e90ccbe27c3d4f487ddf2f15a26ad0bfa7f472abff3aa68e332976d

The script selects 110 distinct anchors per draw from 4,941 Phase 1 and
5,281 Phase 2 PIDs. Phase 2 excludes all originally labeled and recovered PIDs.
Seed 42 for Phase 2; 43 for Phase 1. Each rule uses the same draws.
All statistics count distinct (PID, PPID) process keys; anchor pools use distinct
PIDs. K is corroboration, not verified true/false labeling. Promoted counts
are not verified false positives.

## Important correction

The old plain PID proximity implementation used the distance to the nearest
*non-identical* anchor. Consequently, a child of a drawn anchor could still
be counted if a second anchor happened to be nearby. The manuscript specifies
that direct children are excluded. The corrected test requires the distance
to the nearest anchor to be positive and <=2 in both phases.

The Phase 2 Table 7 values (199.8 mean, 333 p95) already reflect that exclusion.
Phase 1 must be corrected from 188.3/344 to 184.7/342 to apply the same rule.

This fixes the comparator only; Algorithm 1 is imported unmodified.

## Output

- placebo_draws_phase1.csv and placebo_draws_phase2.csv (per-draw counts;
  Phase 2 also records overlap with K and with official-anchor PIDs)
- placebo_summary.csv (summary statistics; *_d0 is an inclusive diagnostic,
  not the Table 7 comparator)
- table7_rows.md (Table 7)

The 95th percentile uses the archived script's integer conversion.

## Full verification

All 1,000 draws in each phase were rerun using the separated R1.1 Algorithm 1.
The archived Phase 1 tree mean changes from 31.0 to 31.1 (16 of 1,000 draw
counts differ); p95 is still 48. Phase 2 tree counts match the archived draws
exactly. The corrected R1.1 implementation is used rather than preserving
historical outputs. All other Table 7 entries match, except the Phase 1 plain
PID comparator correction described above. The archived plain comparator
per-draw counts change in both phases; the corrected Phase 2 values already
match the current manuscript. The following checks also match the manuscript:
- Phase 2 tree: 0 draws with corroboration overlap;
- Phase 2 tree: 49 draws with originally labeled anchor PID overlap;
- gap 10 and 50: 120 and 600 draws with K overlap.
See expected/placebo_summary.csv and per-draw files for the actual rerun.

Manuscript edits (Section 5.4.1):
- Table 7, tree reconstruction P1 mean: 31.0 -> 31.1.
- Table 7, PID gap <=2 P1 mean: 188.3 -> 184.7; P1 p95: 344 -> 342.
- Narrative immediately after Table 7: "31.0 PIDs per draw in Phase 1"
  -> "31.1 process keys per draw in Phase 1".
