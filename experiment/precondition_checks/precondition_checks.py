#!/usr/bin/env python3
"""Compute process identity, namespace, ordering and capture-boundary diagnostics."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
from tree_reconstruction import read_export, to_num, process_table
from tree_reconstruction import tree_reconstruction, corrected_labels, corroboration_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    raw = read_export(args.dataset)
    for col in ("seen time", "start time", "time"):
        raw[col] = to_num(raw[col])
    p, processes, total_records = process_table(raw)
    if not p.id.is_unique or p.id.isna().any():
        raise ValueError("Process vertex IDs must be present and unique.")
    if p.empty or raw.time.dropna().empty:
        raise ValueError("Process records and capture timestamps are required.")

    # P1: connect observed process vertices that share a PID.
    edges = raw[raw.type.eq("WasTriggeredBy")].copy()
    pid_by_id = p.set_index("id").pid
    edges["from_pid"] = edges["from"].map(pid_by_id)
    edges["to_pid"] = edges["to"].map(pid_by_id)
    same = edges[edges.from_pid.notna() & edges.from_pid.eq(edges.to_pid)]
    parent = {v: v for v in p.id}

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in same[["from", "to"]].itertuples(index=False, name=None):
        parent[root(a)] = root(b)
    p["component"] = p.id.map(root)
    identity = p.groupby("pid").agg(
        records=("id", "size"), ppids=("ppid", "nunique"),
        executables=("exe", "nunique"), components=("component", "nunique"),
        first_observed=("t", "min"), last_observed=("t", "max"),
        earliest_start_field=("start time", "min"),
        latest_start_field=("start time", "max"),
    )
    review = identity[(identity.ppids > 1) | (identity.executables > 1) |
                      (identity.components > 1)]
    identity.to_csv(out / "recorded_pid_identity_checks.csv")
    p.loc[p.pid.isin(review.index), ["id", "pid", "ppid", "exe", "seen time",
          "start time", "label", "component"]].to_csv(out / "identity_review_records.csv", index=False)
    same.loc[same.from_pid.isin(review.index), ["from", "to", "from_pid",
          "operation", "time", "event id"]].to_csv(out / "identity_review_edges.csv", index=False)

    # Reconstruct from the original labels; no candidate PIDs are specified.
    accepted, decisions, missing, anchors = tree_reconstruction(processes)
    refined = corrected_labels(processes, accepted)
    K, _, _ = corroboration_set(processes)
    promoted = processes.loc[(processes.label_official == 0) & (refined == 1)].copy()
    promoted["corroborated"] = promoted.index.isin(K)

    # P2: report namespace evidence present in the export, not a certification.
    namespace_fields = [c for c in raw.columns if "namespace" in c.lower() or
                        c.lower().replace(" ", "") in ("pidns", "pidnsid", "pidnsinode")]
    namespace = pd.DataFrame([
        {"field": c, "nonempty_process_records": int(p[c].notna().sum()),
         "distinct_values": int(p[c].nunique())}
        for c in namespace_fields
    ], columns=["field", "nonempty_process_records", "distinct_values"])
    namespace.to_csv(out / "namespace_checks.csv", index=False)

    # P3: check global ordering and lower-PID inversions at accepted anchors.
    summary = []
    def add(check, metric, value):
        summary.append({"check": check, "metric": metric, "value": value})

    add("input", "sha256", hashlib.sha256(args.dataset.read_bytes()).hexdigest())
    add("P1", "process_records", total_records)
    add("P1", "records_with_pid_ppid", len(p))
    add("P1", "distinct_pids", len(identity))
    add("P1", "pid_ppid_pairs", len(processes))
    add("P1", "multi_ppid_pids", int((identity.ppids > 1).sum()))
    add("P1", "multi_executable_pids", int((identity.executables > 1).sum()))
    add("P1", "pids_with_multiple_graph_components", int((identity.components > 1).sum()))
    add("P2", "namespace_fields", "; ".join(namespace_fields))
    add("P2", "namespace_mapping", "not_independently_verified")
    for source, count in p.source.value_counts(dropna=False).items():
        add("P2", f"source_{source}", int(count))

    for field in ("first_observed", "earliest_start_field"):
        t = identity[field].dropna().sort_index()
        inversion = t.cummax().shift() - t
        add("P3", field + "_pids_available", len(t))
        add("P3", field + "_spearman", pd.Series(t.index, index=t.index).corr(t, method="spearman") if len(t)>1 else None)
        add("P3", field + "_adjacent_reversals", int((t.diff() < 0).sum()))
        add("P3", field + "_accepted_anchors_with_lower_pid_inversions",
            int((inversion[inversion.index.isin(accepted.values())] > 0).sum()))

    # P4: report boundary distances for every missing parent, without
    # assuming an onset threshold or inferring an unobserved birth time.
    capture_start = raw.time.min()
    families = []
    for decision in decisions:
        m = decision["ghost_pid"]
        child = identity.loc[processes.loc[processes.ppid.eq(m), "pid"].unique()]
        families.append({
            **decision,
            "first_child_observed_since_capture_s": child.first_observed.min() - capture_start,
            "first_child_start_since_capture_s": child.earliest_start_field.min() - capture_start,
            "within_family_pid_start_reversals": int((child.sort_index().earliest_start_field.diff() < 0).sum()),
        })
    columns = ["ghost_pid", "n_children", "anchor", "gap", "accepted", "reason",
               "first_child_observed_since_capture_s", "first_child_start_since_capture_s",
               "within_family_pid_start_reversals"]
    boundary = pd.DataFrame(families, columns=columns)
    boundary.to_csv(out / "missing_parent_checks.csv", index=False)
    selected = boundary[boundary.accepted.eq(True)].set_index("ghost_pid")

    # Individual candidate evidence, joined by process and parent identity.
    ledger = promoted[["pid", "ppid", "corroborated"]].rename(columns={"ppid": "missing_parent"})
    ledger["anchor"] = ledger.missing_parent.map(accepted)
    ledger["anchor_start_field"] = ledger.anchor.map(identity.earliest_start_field)
    ledger["child_start_field"] = ledger.pid.map(identity.earliest_start_field)
    ledger["child_after_anchor_s"] = ledger.child_start_field - ledger.anchor_start_field
    ledger["child_components"] = ledger.pid.map(identity.components)
    ledger["child_ppid_count"] = ledger.pid.map(identity.ppids)
    ledger["child_executable_count"] = ledger.pid.map(identity.executables)
    ledger["anchor_components"] = ledger.anchor.map(identity.components)
    starts = identity.earliest_start_field.dropna().sort_index()
    lower_pid_delay = (starts.cummax().shift() - starts).clip(lower=0)
    ledger["anchor_lower_pid_start_inversion_s"] = ledger.anchor.map(lower_pid_delay)
    ledger["first_family_child_since_capture_s"] = ledger.missing_parent.map(selected.first_child_start_since_capture_s)
    ledger["within_family_pid_start_reversals"] = ledger.missing_parent.map(selected.within_family_pid_start_reversals)
    ledger["official_label"] = 0
    ledger["refined_label"] = 1
    ledger["missing_parent_identity"] = "unobserved"
    ledger["missing_parent_allocation_time"] = "unobserved"
    ledger["namespace_mapping"] = "not_independently_verified"
    ledger["annotation_status"] = "candidate"
    ledger["operational_decision"] = "abstain"
    ledger.to_csv(out / "candidate_assignment_checks.csv", index=False)

    add("P3", "accepted_family_reversals", int(selected.within_family_pid_start_reversals.sum()))
    add("P3", "child_before_anchor", int((ledger.child_after_anchor_s < 0).sum()))
    add("P3", "child_or_anchor_start_missing", int(ledger.child_after_anchor_s.isna().sum()))
    add("P4", "capture_start", capture_start)
    add("P4", "first_accepted_child_observed_since_capture_s", selected.first_child_observed_since_capture_s.min())
    add("P4", "first_accepted_child_start_since_capture_s", selected.first_child_start_since_capture_s.min())
    add("reconstruction", "official_anchors", len(anchors))
    add("reconstruction", "missing_parents", len(missing))
    add("reconstruction", "accepted_parents", len(accepted))
    add("reconstruction", "accepted_unique_anchors", len(set(accepted.values())))
    add("reconstruction", "promoted_processes", len(ledger))
    add("reconstruction", "corroborated_promotions", int(ledger.corroborated.sum()))
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
