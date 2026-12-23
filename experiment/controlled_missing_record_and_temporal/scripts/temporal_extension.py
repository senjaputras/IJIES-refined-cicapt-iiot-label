#!/usr/bin/env python3
"""Exploratory temporal extension of the controlled missing-record experiment.

Section 5.4.2, Table 11. Runs the temporal-only comparator (4 s)
and tree + temporal variants (1, 2, 4, 10 s) on the same fixed references.
No deleted-parent timestamp is available to the decision rule.
Python 3.10+; standard library only. Requires controlled_missing_record.py
(the verified original controlled missing-record implementation) alongside.
"""
import argparse
import bisect
import csv
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import controlled_missing_record as cm

THRESHOLDS = (1, 2, 4, 10)
METHODS = ("temporal_only_4s",) + tuple(f"tree_temporal_{x}s" for x in THRESHOLDS)


def load_timestamps(path):
    """Earliest per-PID observation, seen time or fallback start time."""
    times = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if (row.get("type") or "").strip() != "Process":
                continue
            pid = cm.pid_int(row["pid"])
            for field in ("seen time", "start time"):
                try:
                    value = Decimal((row.get(field) or "").strip())
                except InvalidOperation:
                    continue
                if value.is_finite():
                    times[pid] = min(times.get(pid, value), value)
                    break
    return times


def temporal_bounds(p, a, p_sorted, times):
    """Return recorded immediate PID neighbors and ordering/width validity."""
    i = bisect.bisect_left(p_sorted, p)
    l = p_sorted[i - 1] if i > 0 else None
    u = p_sorted[i] if i < len(p_sorted) else None
    ta, tl, tu = (times.get(x) for x in (a, l, u))
    width = tu - tl if tl is not None and tu is not None else None
    ordered = (a is not None and l is not None and u is not None
               and ta is not None and tl is not None and tu is not None
               and ta <= tl <= tu)
    return l, u, ta, tl, tu, width, ordered


def evaluate_rules(labels, times):
    """Independent sequential tree state for each threshold.

    All inputs derive from the observed (possibly corrupted) table.
    A temporally rejected candidate cannot extend any tree. Temporal-only
    skips the structural predicates, but still requires a lower anchor and
    valid recorded neighbors. A rejected candidate does not extend its tree.
    """
    parents, children = cm.graph(labels)
    recorded = set(parents)
    p_sorted = sorted(recorded)
    ghosts = sorted(set(children) - recorded)
    a_sorted = cm.anchors(labels)
    # Only timestamps of recorded processes may be used for inference.
    observed_times = {p: times[p] for p in recorded if p in times}
    trees = {tau: {a: {a} for a in a_sorted} for tau in THRESHOLDS}
    selected = {method: set() for method in METHODS}
    bounds = {}
    for p in ghosts:
        a = cm.lower_anchor(a_sorted, p)
        l, u, ta, tl, tu, width, ordered = temporal_bounds(
            p, a, p_sorted, observed_times)
        bounds[p] = (a, l, u, ta, tl, tu, width, ordered)
        if not ordered:
            continue
        if width <= 4:
            selected["temporal_only_4s"].add(p)
        eligible = [tau for tau in THRESHOLDS if width <= tau]
        if not eligible:
            continue
        q_set = p_sorted[bisect.bisect_right(p_sorted, a):bisect.bisect_left(p_sorted, p)]
        g_set = ghosts[bisect.bisect_right(ghosts, a):bisect.bisect_left(ghosts, p)]
        for tau in eligible:
            tree = trees[tau][a]
            if any(q not in tree and not parents[q] & tree for q in q_set):
                continue
            if any(g not in tree for g in g_set):
                continue
            selected[f"tree_temporal_{tau}s"].add(p)
            tree.update(q_set)
            tree.add(p)
            tree.update(children[p])
    return selected, bounds


def self_test():
    cm.self_test()
    # A missing parent with both recorded neighbors and ordered timestamps.
    labels = {(10, 1): 1, (12, 11): 0}
    times = {10: Decimal("1"), 12: Decimal("3")}
    selected, _ = evaluate_rules(labels, times)
    cm.require(11 not in selected["tree_temporal_1s"]
               and 11 in selected["tree_temporal_2s"], "Boundary threshold failed")
    # Deleted-parent timestamp must never change a decision.
    altered = dict(times, **{})
    altered[11] = Decimal("999")
    cm.require(evaluate_rules(labels, altered) == evaluate_rules(labels, times),
               "Deleted timestamp leakage")
    # Timestamp ordering must reject an inverted interval.
    inverted = {10: Decimal("3"), 12: Decimal("1")}
    cm.require(all(not v for v in evaluate_rules(labels, inverted)[0].values()),
               "Inverted interval accepted")
    # If the first missing parent is rejected temporally, it cannot extend
    # an anchor tree and make a second candidate structurally eligible.
    chain = {(10,1):1, (13,11):0, (15,14):0}
    chain_times = {10:Decimal("0"),13:Decimal("8"),15:Decimal("9")}
    result, _ = evaluate_rules(chain, chain_times)
    cm.require(14 in result["temporal_only_4s"] and 14 not in result["tree_temporal_4s"],
               "Temporal rejection incorrectly extended tree")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase2_csv", type=Path)
    ap.add_argument("reference_csv", type=Path)
    ap.add_argument("ground_truth_csv", type=Path)
    ap.add_argument("--output", type=Path, default=Path("temporal_results"))
    args = ap.parse_args()
    self_test()
    labels, ids, exes, cmds, n_records = cm.load_processes(args.phase2_csv)
    gt = cm.positive_gt_keys(args.ground_truth_csv)
    cm.require(gt == {k for k,y in labels.items() if y == 1}, "Official positive GT mismatch")
    cases = cm.validate_reference_cases(args.reference_csv, labels, ids, exes, cmds, gt)
    times = load_timestamps(args.phase2_csv)
    _, original_children = cm.graph(labels)
    rows = []
    for key, child_keys, truth, kind in cases:
        p = key[0]
        trial, masked = cm.corrupt(labels, p, original_children)
        cm.require(all(k in trial and trial[k] == 0 for k in child_keys)
                   and not any(pid == p for pid, _ in trial), f"Corruption failed: {p}")
        selected, bounds = evaluate_rules(trial, times)
        a, l, u, ta, tl, tu, width, ordered = bounds[p]
        # Evaluation-only check, performed AFTER decisions. The removed
        # parent's timestamp is not passed to the inference rule as an observation.
        deleted_t = times.get(p)
        inside = deleted_t is not None and tl is not None and tu is not None and tl <= deleted_t <= tu
        row = dict(parent_pid=p, parent_ppid=key[1], reference_class=kind,
                   reference_label=truth, child_count=len(child_keys),
                   masked_positive_process_keys=len(masked),
                   remaining_anchor_pid=a, lower_neighbor_pid=l, upper_neighbor_pid=u,
                   anchor_timestamp=ta, lower_timestamp=tl, upper_timestamp=tu,
                   temporal_width_seconds=width, temporal_order_valid=int(ordered),
                   deleted_parent_timestamp_evaluation_only=deleted_t,
                   deleted_timestamp_inside_interval=int(inside),
                   scope="primary" if a is not None else "abstention")
        for method in METHODS:
            predicted = int(p in selected[method])
            recovered = sum(cm.refined_label(k, trial, selected[method]) for k in child_keys)
            cm.require(recovered == predicted*len(child_keys), f"Eq. (7) mismatch {p}/{method}")
            row[method] = predicted
            row[f"{method}_positive_child_predictions"] = recovered
        rows.append(row)

    metrics = []
    for scope in ("primary", "abstention", "all"):
        subset = [r for r in rows if scope == "all" or r["scope"] == scope]
        for method in METHODS:
            for unit in ("parent_case", "direct_child_process"):
                counts = dict(tp=0, fp=0, fn=0, tn=0)
                for r in subset:
                    pred, truth = r[method], r["reference_label"]
                    weight = 1 if unit == "parent_case" else r["child_count"]
                    counts[("tp" if truth else "fp") if pred else ("fn" if truth else "tn")] += weight
                tp, fp, fn, tn = (counts[k] for k in ("tp","fp","fn","tn"))
                metrics.append(dict(scope=scope, unit=unit, method=method,
                                    n=tp+fp+fn+tn, **counts,
                                    precision=cm.divide(tp,tp+fp),
                                    coverage=cm.divide(tp,tp+fn),
                                    specificity=cm.divide(tn,tn+fp),
                                    fpr=cm.divide(fp,fp+tn)))

    original, _ = cm.tree_rule(labels)
    base, _ = evaluate_rules(labels, times)
    def promoted(accepted):
        return {k for k,y in labels.items() if y == 0 and cm.refined_label(k,labels,accepted)}
    original_promoted = promoted(original)
    baseline = []
    for method, accepted in [("tree", original)] + list(base.items()):
        recovered = promoted(accepted)
        baseline.append(dict(method=method, accepted_parents=len(accepted),
                             recovered_process_keys=len(recovered),
                             same_parent_set_as_original_tree=int(accepted==original),
                             same_recovered_set_as_original_tree=int(recovered==original_promoted)))
    primary = [r for r in rows if r["scope"] == "primary"]
    meta = {
        "input_sha256": {p.name:cm.sha(p) for p in (args.phase2_csv,args.reference_csv,args.ground_truth_csv)},
        "script_sha256": cm.sha(Path(__file__)),
        "controlled_missing_record_sha256": cm.sha(Path(cm.__file__)),
        "raw_process_records": n_records, "raw_process_keys":len(labels),
        "references":len(rows), "primary":len(primary), "abstentions":len(rows)-len(primary),
        "primary_deleted_timestamps_inside_observed_intervals":sum(r["deleted_timestamp_inside_interval"] for r in primary),
        "threshold_seconds":list(THRESHOLDS), "temporal_only_threshold_seconds":4,
        "timestamp_rule":"minimum per PID of seen time, falling back to start time per record; Decimal seconds",
        "scope":"fixed official-positive / NetworkManager negative-proxy reference cases; exploratory thresholds evaluated on same cases",
        "unit_tests":"PASS"}
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    cm.write_csv(out/"temporal_case_results.csv",rows)
    cm.write_csv(out/"temporal_metrics.csv",metrics)
    cm.write_csv(out/"temporal_baseline.csv",baseline)
    (out/"temporal_run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="utf-8")
    table=["| Method | TP | FP | FN | TN | Precision (%) | Coverage (%) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for r in metrics:
        if r["scope"] == "primary" and r["unit"] == "parent_case":
            method = "Temporal only, 4 s" if r["method"] == METHODS[0] else "Tree + temporal, "+r["method"].split("_")[-1][:-1]+" s"
            table.append(f"| {method} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | {100*r['precision']:.2f} | {100*r['coverage']:.2f} |")
    (out/"table11_temporal_rows.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    print("\n".join(table))
    print(f"Primary intervals containing removed timestamp: {meta['primary_deleted_timestamps_inside_observed_intervals']}/{len(primary)}")
    for r in baseline:
        print(r)
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
