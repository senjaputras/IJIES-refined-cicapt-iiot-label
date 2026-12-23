#!/usr/bin/env python3
"""R2.2: controlled missing-parent experiment on CICAPT-IIoT Phase 2.

Standard library only (Python 3.10+). Reference cases are fixed before inference.
The official positive labels and routine NetworkManager controls are proxy
references for campaign membership, not independent forensic ground truth.
"""
import argparse
import bisect
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

GAPS = (2, 4, 10, 50)
METHODS = ("tree",) + tuple(f"gap{k}" for k in GAPS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pid_int(value):
    n = float(value)
    require(n.is_integer(), f"Non-integer PID: {value}")
    return int(n)


def load_processes(path):
    """Group raw Process rows by (PID, PPID), retaining record IDs."""
    labels, record_ids, executables, commands = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    n_rows = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if (row.get("type") or "").strip() != "Process":
                continue
            key = (pid_int(row["pid"]), pid_int(row["ppid"]))
            label = int(row["label"].strip())
            require(label in (0, 1), f"Invalid binary label: {key}")
            labels[key] = max(labels.get(key, 0), label)
            record_ids[key].add(row["id"])
            executables[key].add(row["exe"] or "")
            if row["command line"]:
                commands[key].add(row["command line"])
            n_rows += 1
    return labels, record_ids, executables, commands, n_rows


def positive_gt_keys(path):
    """Cross-check official positives using the separate provided GT export."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(pid_int(r["pid"]), pid_int(r["ppid"]))
                for r in csv.DictReader(f, delimiter=";")
                if r["type"] == "Process" and r["label"].strip() == "1"}


def graph(labels):
    """Build all relationships from the supplied process table only."""
    parents, children = defaultdict(set), defaultdict(set)
    for pid, ppid in labels:
        parents[pid].add(ppid)
        children[ppid].add(pid)
    return parents, children


def anchors(labels):
    # Eq. (2): official binary positive processes, not subLabel matches.
    return sorted({pid for (pid, _), y in labels.items() if y == 1})


def lower_anchor(a_sorted, p):
    index = bisect.bisect_left(a_sorted, p) - 1
    return a_sorted[index] if index >= 0 else None


def tree_rule(labels):
    """Algorithm 1 (revised manuscript): sequential, depth-one updates.

    The same tree is used for both predicates for one candidate; only after
    acceptance are Q, p and its recorded children inserted. Multiple PPIDs
    are represented by a set P(q). No reference labels enter this function.
    """
    parents, children = graph(labels)
    recorded = set(parents)
    p_sorted = sorted(recorded)
    ghosts = sorted(set(children) - recorded)
    a_sorted = anchors(labels)
    trees = {a: {a} for a in a_sorted}
    accepted, decisions = set(), {}
    for p in ghosts:
        a = lower_anchor(a_sorted, p)
        if a is None:
            decisions[p] = (None, False, "no_lower_anchor", None)
            continue
        ta = trees[a]
        q_set = p_sorted[bisect.bisect_right(p_sorted, a):bisect.bisect_left(p_sorted, p)]
        g_set = ghosts[bisect.bisect_right(ghosts, a):bisect.bisect_left(ghosts, p)]
        bad_q = next((q for q in q_set if q not in ta and not parents[q] & ta), None)
        if bad_q is not None:
            decisions[p] = (a, False, "recorded_pid_outside_tree", bad_q)
            continue
        bad_g = next((x for x in g_set if x not in ta), None)
        if bad_g is not None:
            decisions[p] = (a, False, "ghost_not_in_same_tree", bad_g)
            continue
        ta.update(q_set)  # revised Algorithm 1 line 9
        ta.add(p)
        ta.update(children[p])  # direct recorded children only
        accepted.add(p)
        decisions[p] = (a, True, "interval_clean", None)
    return accepted, decisions


def gap_rule(labels, k):
    """Same recorded table, ghost set and lower-anchor rule; gap only."""
    parents, children = graph(labels)
    a_sorted = anchors(labels)
    accepted = set()
    for p in set(children) - set(parents):
        a = lower_anchor(a_sorted, p)
        if a is not None and p - a <= k:
            accepted.add(p)
    return accepted


def refined_label(key, labels, accepted):
    # Eq. (7), record/process label, not an assertion of the true parent edge.
    return int(labels[key] == 1 or key[1] in accepted)


def descendants(root, children):
    """Used ONLY by the corruption procedure to mask inherited labels.
    Never passed to either reconstruction rule.
    """
    seen, stack = {root}, [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def validate_reference_cases(path, labels, ids, exes, cmds, gt_keys):
    parents, children = graph(labels)
    a_sorted = anchors(labels)
    cases, seen = [], set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pid, ppid = int(r["parent_pid"]), int(r["parent_ppid"])
            key = (pid, ppid)
            require(pid not in seen and parents.get(pid) == {ppid}, f"Ambiguous/duplicate parent: {pid}")
            seen.add(pid)
            child_pids = set(map(int, r["child_pids"].split(",")))
            require(child_pids == children[pid] and len(child_pids) == int(r["child_count"]),
                    f"Child list/count differs from raw: {pid}")
            child_keys = sorted((c, pid) for c in child_pids)
            require(all(parents[c] == {pid} for c in child_pids), f"Ambiguous child identity: {pid}")
            require(ids[key] == set(r["parent_record_ids"].split("|")), f"Parent record IDs differ: {pid}")
            require(set.union(*(ids[k] for k in child_keys)) == set(r["child_record_ids"].split("|")),
                    f"Child record IDs differ: {pid}")
            kind = r["reference_class"]
            require(kind in ("official_positive", "routine_background_candidate"), f"Unknown class: {kind}")
            truth = int(kind == "official_positive")
            require(labels[key] == truth and all(labels[k] == truth for k in child_keys),
                    f"Reference labels differ from raw: {pid}")
            if truth:
                require(key in gt_keys and all(k in gt_keys for k in child_keys),
                        f"Official positive missing in GT export: {pid}")
            else:
                require(ppid == 1 and exes[key] == {"/usr/lib/NetworkManager/nm-dispatcher"},
                        f"Unexpected background parent: {pid}")
                require(all(cmds[k] and all(s.startswith("/bin/sh -e /etc/NetworkManager/dispatcher.d/01-ifupdown")
                                           for s in cmds[k]) for k in child_keys),
                        f"Unexpected background child action: {pid}")
            a = lower_anchor(a_sorted, pid)
            expected = int(r["remaining_lower_anchor_pid"]) if r["remaining_lower_anchor_pid"] else None
            require(a == expected, f"Reference lower anchor differs: {pid}")
            require((a is not None) == (r["has_lower_anchor"] == "yes"), f"Anchor flag differs: {pid}")
            if a is not None:
                require(pid - a == int(r["pid_gap"]), f"Reference gap differs: {pid}")
            cases.append((key, child_keys, truth, kind))
    return cases


def corrupt(labels, target_pid, children):
    """Remove every record-group of target PID; retain all child records.
    Mask positive labels in the recorded subtree to simulate interrupted
    propagation. Labels outside the subtree are untouched.
    """
    subtree = descendants(target_pid, children)
    modified = {key: (0 if key[0] in subtree else y)
                for key, y in labels.items() if key[0] != target_pid}
    masked = [key for key, y in labels.items()
              if key[0] != target_pid and key[0] in subtree and y == 1]
    return modified, masked


def bucket(gap):
    if gap is None:
        return "no_lower_anchor"
    if gap <= 4:
        return "1-4"
    if gap <= 10:
        return "5-10"
    return "over_10"


def run_cases(labels, cases):
    _, original_children = graph(labels)
    output = []
    for key, child_keys, truth, kind in cases:
        p = key[0]
        trial, masked = corrupt(labels, p, original_children)
        require(all(k in trial and trial[k] == 0 for k in child_keys), f"Child masking failed: {p}")
        require(not any(pid == p for pid, _ in trial), f"Parent removal failed: {p}")
        accepted, decision = tree_rule(trial)
        a, result, reason, blocker = decision[p]
        require((p in accepted) == result, f"Inconsistent tree decision: {p}")
        gap = p - a if a is not None else None
        row = dict(parent_pid=p, parent_ppid=key[1], reference_class=kind,
                   reference_label=truth, child_pids="|".join(str(k[0]) for k in child_keys),
                   child_count=len(child_keys), removed_parent_process_keys=1,
                   masked_positive_process_keys=len(masked),
                   masked_positive_keys="|".join(f"{pid}:{ppid}" for pid, ppid in sorted(masked)),
                   remaining_anchor_pid=a, gap=gap, gap_band=bucket(gap),
                   scope="primary" if a is not None else "abstention",
                   tree_reason=reason, tree_blocker_pid=blocker)
        for method in METHODS:
            selected = accepted if method == "tree" else gap_rule(trial, int(method[3:]))
            predicted = int(p in selected)
            recovered = sum(refined_label(k, trial, selected) for k in child_keys)
            require(recovered == predicted * len(child_keys), f"Eq. (7) mismatch: {p}/{method}")
            row[method] = predicted
            row[f"{method}_positive_child_predictions"] = recovered
        output.append(row)
    return output


def divide(a, b):
    # Undefined precision/coverage must stay undefined, not silently zero.
    return a / b if b else ""


def summary(rows):
    groups = {"primary": [r for r in rows if r["scope"] == "primary"],
              "abstention": [r for r in rows if r["scope"] == "abstention"],
              "all": rows}
    for band in ("1-4", "5-10", "over_10"):
        groups[f"primary_gap_{band}"] = [r for r in groups["primary"] if r["gap_band"] == band]
    out = []
    for group, rr in groups.items():
        for method in METHODS:
            for unit in ("parent_case", "direct_child_process"):
                counts = dict(tp=0, fp=0, fn=0, tn=0)
                for r in rr:
                    pred, truth = r[method], r["reference_label"]
                    weight = 1 if unit == "parent_case" else r["child_count"]
                    counts[("tp" if truth else "fp") if pred else ("fn" if truth else "tn")] += weight
                tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
                out.append(dict(scope=group, unit=unit, method=method,
                                n=tp+fp+fn+tn, **counts,
                                precision=divide(tp, tp+fp), coverage=divide(tp, tp+fn),
                                specificity=divide(tn, tn+fp), fpr=divide(fp, fp+tn)))
    return out


def comparisons(rows):
    out = []
    for method in METHODS[1:]:
        for truth in (1, 0):
            rr = [r for r in rows if r["scope"] == "primary" and r["reference_label"] == truth]
            out.append(dict(comparator=method, reference_label=truth, n=len(rr),
                            both_accept=sum(r["tree"]==r[method]==1 for r in rr),
                            both_reject=sum(r["tree"]==r[method]==0 for r in rr),
                            tree_only_accept=sum(r["tree"]==1 and r[method]==0 for r in rr),
                            gap_only_accept=sum(r["tree"]==0 and r[method]==1 for r in rr)))
    return out


def write_csv(path, rows):
    require(bool(rows), f"No rows to write: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    # Accepted Q must enter Ta before the next ghost is tested.
    example = {(10, 1):1, (11,10):0, (13,11):0, (15,12):0, (16,14):0}
    accepted, _ = tree_rule(example)
    require({12,14} <= accepted, "Incremental insertion failed")
    # Intervening unrelated recorded process: tree rejects, proximity accepts.
    example = {(10,1):1, (11,99):0, (13,12):0}
    require(12 not in tree_rule(example)[0] and 12 in gap_rule(example,4), "Continuity test failed")
    # Future anchor is ineligible.
    require(lower_anchor([10,14], 12) == 10, "Lower anchor selection failed")
    require(lower_anchor([14], 12) is None, "Future anchor incorrectly accepted")
    # Parent with two recorded PPIDs: either can support membership.
    example = {(10,1):1, (11,10):0, (11,99):0, (13,12):0}
    require(12 in tree_rule(example)[0], "Multiple-PPID predicate failed")
    # A child's child must not be directly labeled merely by its grandparent ghost.
    example = {(10,1):1, (12,11):0, (13,12):0}
    accepted, _ = tree_rule(example)
    require(refined_label((12,11), example, accepted)==1 and
            refined_label((13,12), example, accepted)==0, "Depth-one Eq. (7) failed")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase2_csv", type=Path)
    ap.add_argument("reference_csv", type=Path)
    ap.add_argument("ground_truth_csv", type=Path)
    ap.add_argument("--output", type=Path, default=Path("r22_results"))
    args = ap.parse_args()
    self_test()
    labels, ids, exes, cmds, n_rows = load_processes(args.phase2_csv)
    gt = positive_gt_keys(args.ground_truth_csv)
    require(gt == {k for k,y in labels.items() if y == 1},
            "GT positive PID/PPID set differs from raw official positives")
    cases = validate_reference_cases(args.reference_csv, labels, ids, exes, cmds, gt)
    require(bool(cases), "Reference inventory empty")
    baseline, _ = tree_rule(labels)
    baseline_promoted = sum(y == 0 and refined_label(k, labels, baseline) == 1 for k,y in labels.items())
    # The source paper's original Phase 2 population is checked, not assumed.
    require((len(baseline), baseline_promoted) == (51,7052),
            f"Original paper baseline differs: {len(baseline)}, {baseline_promoted}")
    baseline_gaps = {}
    for k in GAPS:
        selected = gap_rule(labels, k)
        baseline_gaps[str(k)] = {"accepted_parents": len(selected),
                                 "recovered_process_keys": sum(y == 0 and key[1] in selected for key,y in labels.items())}
    rows = run_cases(labels, cases)
    s = summary(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"case_results.csv", rows)
    write_csv(args.output/"metrics.csv", s)
    write_csv(args.output/"paired_comparison.csv", comparisons(rows))
    meta = dict(source_sha256={p.name:sha(p) for p in (args.phase2_csv,args.reference_csv,args.ground_truth_csv)},
                algorithm_sha256=sha(Path(__file__)), unit="one independent parent deletion per case",
                reference_note="Official positives and routine background candidates; no independent forensic confirmation.",
                masking="Remove target process records; mask all officially positive recorded descendants. No reference labels supplied to either rule.",
                controls="Only NetworkManager routine control family; precision depends on selected controls.",
                evaluated="Only target parent decision and its direct recorded children; collateral promotions outside the target are not counted.",
                primary="Cases with a lower official positive anchor after corruption; no-anchor cases reported separately.",
                precondition_note="Conditional application of the paper's PID-ordered rule; no new namespace/PID reuse validation.",
                raw_process_records=n_rows, raw_process_keys=len(labels), official_positive_keys=len(gt),
                baseline_tree_accepted_parents=len(baseline),baseline_tree_recovered_process_keys=baseline_promoted,
                baseline_gaps=baseline_gaps, references=len(rows),
                unit_tests="PASS")
    (args.output/"run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"Baseline: {len(baseline)} accepted parents, {baseline_promoted} recovered process keys.")
    print(f"Reference cases: {len(rows)}; primary={sum(r['scope']=='primary' for r in rows)}, abstention={sum(r['scope']=='abstention' for r in rows)}")
    for r in s:
        if r["scope"]=="primary" and r["unit"]=="parent_case":
            print(f"{r['method']:>7}  TP={r['tp']:2} FP={r['fp']:3} FN={r['fn']:2} TN={r['tn']:3} "
                  f"precision={r['precision']:.4f} coverage={r['coverage']:.4f}" if r['precision'] != "" and r['coverage'] != "" else str(r))
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
