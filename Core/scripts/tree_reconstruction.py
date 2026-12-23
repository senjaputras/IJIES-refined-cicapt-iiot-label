#!/usr/bin/env python3
"""
Algorithm 1, Section 4: process-tree label reconstruction.
Usage: python tree_reconstruction.py Phase2_Provenance.csv --out results/reconstruction
       python tree_reconstruction.py --self-test
The rule uses PID, PPID and official labels only. Command lines and timestamps
are retained for descriptive reporting and the separate Section 5.1 assumption check.
No corroboration criterion is evaluated here.
"""
import argparse, bisect, os, sys
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ expected
# Numbers reported in the paper for Phase 2. Printed next to the results so
# you can see immediately whether your run reproduces them.
EXPECTED_P2 = {
    "process records": 24_839,
    "processes (unique pid,ppid)": 12_444,
    "anchors |A|": 110,
    "unrecorded parents |Γ|": 485,
    "processes with unrecorded parent": 8_250,
    "Γ below first anchor": 118,
    "accepted |Γ*|": 51,
    "promoted processes": 7_052,
    "promoted process records": 14_104,
    "max PID": 244_020,
}

# ------------------------------------------------------------------ loading
def read_export(path):
    """Read the SPADE CSV export. Detects ',' or ';' and normalises column names."""
    with open(path, "r", errors="replace") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    P = pd.read_csv(path, sep=sep, low_memory=False, dtype=str)
    P.attrs["orig_columns"] = list(P.columns)
    P.columns = [c.strip().lower().replace("_", " ") for c in P.columns]
    need = {"type", "pid", "ppid", "label"}
    miss = need - set(P.columns)
    if miss:
        sys.exit(f"missing columns {miss}. Found: {list(P.columns)}")
    return P


def to_num(s):
    """Numeric parse. Handles '1.695.600.000,5'-style values from ';' exports."""
    def one(x):
        if pd.isna(x):
            return np.nan
        x = str(x).strip()
        if x.count(".") > 1:
            x = x.replace(".", "").replace(",", ".")
        elif "," in x and "." not in x:
            x = x.replace(",", ".")
        try:
            return float(x)
        except ValueError:
            return np.nan
    return s.map(one)


def process_table(P):
    """One row per process = unique (pid, ppid), as in the paper (Section 5.1)."""
    pr = P[P["type"].str.strip() == "Process"].copy()
    pr["pid"] = to_num(pr["pid"])
    pr["ppid"] = to_num(pr["ppid"])
    pr["label"] = to_num(pr["label"]).fillna(0)
    n_rec_all = len(pr)
    pr = pr.dropna(subset=["pid", "ppid"])
    pr["pid"] = pr["pid"].astype(np.int64)
    pr["ppid"] = pr["ppid"].astype(np.int64)
    pr["label"] = (pr["label"] > 0).astype(int)
    pr["cmd"] = pr["command line"].fillna("") if "command line" in pr else ""
    pr["exe"] = pr["exe"].fillna("") if "exe" in pr else ""
    t = pd.Series(np.nan, index=pr.index)
    for col in ("seen time", "start time"):
        if col in pr:
            t = t.fillna(to_num(pr[col]))
    pr["t"] = t
    g = (pr.groupby(["pid", "ppid"], sort=True)
           .agg(label_official=("label", "max"),
                exe=("exe", "first"),
                cmd=("cmd", lambda s: max(s, key=len)),
                t=("t", "min"),
                n_records=("label", "size"))
           .reset_index())
    return pr, g, n_rec_all


# ------------------------------------------------------------------ the rule
def tree_reconstruction(g):
    """
    Algorithm 1. Input: process table g with pid, ppid, label_official.
    Returns (accepted: dict ghost -> anchor, decisions: list of dicts).
    The predicate reads the pre-candidate tree; all intervening recorded PIDs
    enter that tree only after both conditions pass (Algorithm 1, lines 6-10).
    """
    Pi = set(g.pid)                                   # recorded PIDs        (Eq. 3)
    Gamma = sorted(set(g.ppid) - Pi)                  # unrecorded parents   (Eq. 3)
    A = sorted(set(g.loc[g.label_official == 1, "pid"]))   # anchors          (Eq. 2)
    rec_sorted = sorted(Pi)
    ppids_of = g.groupby("pid").ppid.apply(set).to_dict()  # a PID can have >1 ppid
    children_of = g.groupby("ppid").pid.apply(set).to_dict()
    n_children = g.groupby("ppid").size().to_dict()

    T = {a: {a} for a in A}                           # reconstructed trees
    accepted, decisions = {}, []

    for p in Gamma:                                   # increasing PID order
        i = bisect.bisect_left(A, p) - 1
        row = {"ghost_pid": p, "n_children": n_children.get(p, 0)}
        if i < 0:                                     # Eq. 4: no anchor below p
            decisions.append({**row, "anchor": None, "gap": None,
                              "accepted": False, "reason": "no anchor below"})
            continue
        a = A[i]
        Ta = T[a]
        reason = None
        # condition 1: every recorded q in (a, p) is in T_a or its parent is in T_a
        lo = bisect.bisect_right(rec_sorted, a)
        hi = bisect.bisect_left(rec_sorted, p)
        Q = rec_sorted[lo:hi]                         # Algorithm 1, line 6
        for q in Q:
            if q in Ta or (ppids_of.get(q, set()) & Ta):
                continue
            reason = f"recorded PID {q} (parent {sorted(ppids_of.get(q, set()))}) not in anchor tree"
            break
        # condition 2: every unrecorded parent in (a, p) is already in T_a
        if reason is None:
            j_lo = bisect.bisect_right(Gamma, a)
            j_hi = bisect.bisect_left(Gamma, p)
            for x in Gamma[j_lo:j_hi]:
                if x not in Ta:
                    reason = f"unrecorded parent {x} in interval not attributed to anchor"
                    break
        ok = reason is None
        if ok:                                        # Eq. 6; Algorithm 1, lines 9-10
            # Commit only after BOTH tests pass. The predicate above sees
            # the unchanged pre-candidate tree; Q does not expand it mid-test.
            Ta.update(Q)                             # insert accepted intervening PIDs
            Ta.add(p)
            Ta.update(children_of.get(p, set()))
            accepted[p] = a
            reason = "interval clean"
        decisions.append({**row, "anchor": a, "gap": p - a, "accepted": ok, "reason": reason})

    return accepted, decisions, Gamma, A


def corrected_labels(g, accepted):
    """Eq. 7: y_corr = y_off OR ppid in Γ*."""
    return ((g.label_official == 1) | g.ppid.isin(accepted.keys())).astype(int)


def closure_extra(g, y):
    """Re-apply the official rule (Eq. 1) to corrected labels; count new promotions."""
    mal = set(g.pid[y == 1])
    lab = y.copy()
    changed = True
    while changed:
        changed = False
        hit = (lab == 0) & (g.pid.isin(mal) | g.ppid.isin(mal))
        if hit.any():
            lab[hit] = 1
            mal |= set(g.pid[hit])
            changed = True
    return int((lab != y).sum())


def pid_order_check(pr):
    """Section 5.1: PID reuse and PID vs first-seen time (Spearman via ranks)."""
    multi_ppid = int((pr.groupby("pid").ppid.nunique() > 1).sum())
    f = pr.dropna(subset=["t"]).groupby("pid").t.min().sort_index()
    f = f[f > f.min() + 1]                            # drop processes alive at capture start
    if len(f) < 3:
        return multi_ppid, float("nan")
    r1 = pd.Series(f.index, dtype=float).rank().values
    r2 = pd.Series(f.values).rank().values
    rho = float(np.corrcoef(r1, r2)[0, 1])
    return multi_ppid, rho


# ------------------------------------------------------------------ R1.1 semantic checks
def self_test():
    """Discriminating synthetic cases; independent of the CICAPT-IIoT data."""
    def frame(rows):
        return pd.DataFrame(rows, columns=["pid", "ppid", "label_official"])

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    # A=10. Accept ghost 11 -> child 12; q=13 is admitted via parent 12.
    # Accept ghost 14 -> child 15, committing q=13 to Ta.
    # Ghost 17 can then pass because q=16 has parent 13 in Ta.
    g = frame([(10, 1, 1), (12, 11, 0), (13, 12, 0),
               (15, 14, 0), (16, 13, 0), (18, 17, 0)])
    accepted, _, _, _ = tree_reconstruction(g)
    require(accepted == {11: 10, 14: 10, 17: 10},
            "R1.1: intervening recorded PID 13 was not inserted")
    y = corrected_labels(g, accepted)
    require(set(g.loc[y.eq(1), "pid"]) == {10, 12, 15, 18},
            "Eq. 7: tree membership alone must not relabel recorded descendants")
    print("PASS: intervening PID insertion and depth-one label propagation")

    # A two-hop chain within ONE candidate must not expand Ta during testing.
    h = frame([(10, 1, 1), (12, 11, 0), (13, 12, 0),
               (14, 13, 0), (16, 15, 0)])
    accepted, decisions, _, _ = tree_reconstruction(h)
    require(accepted == {11: 10},
            "Eq. 5: predicate must use the fixed pre-candidate tree")
    failure = next(row for row in decisions if row["ghost_pid"] == 15)
    require(not failure["accepted"] and "PID 14" in failure["reason"],
            "Eq. 5: expected rejection via PID 14")
    print("PASS: fixed state within each predicate; no recursive insertion")

    # Multiple observed PPIDs: at least one parent in Ta is sufficient.
    h = frame([(10, 1, 1), (12, 11, 0), (13, 12, 0),
               (13, 100, 0), (15, 14, 0), (100, 1, 0)])
    accepted, _, _, _ = tree_reconstruction(h)
    require(accepted == {11: 10, 14: 10},
            "Eq. 5: P(q) must retain all observed PPIDs")
    print("PASS: multiple recorded PPIDs use existential parent membership")


# ------------------------------------------------------------------ main
def line(name, got, exp=None):
    e = "" if exp is None else f"   (paper: {exp:,})" + ("  OK" if got == exp else "  <-- differs")
    print(f"  {name:38s} {got:>10,}{e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--self-test", action="store_true", help="run synthetic R1.1 semantics checks")
    ap.add_argument("--out", default="tree_out")
    ap.add_argument("--no-full", action="store_true", help="do not write the full corrected export")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        if a.csv is None:
            return
    if a.csv is None:
        ap.error("csv is required unless --self-test is used")
    os.makedirs(a.out, exist_ok=True)
    E = EXPECTED_P2

    P = read_export(a.csv)
    pr, g, n_rec = process_table(P)

    print("\n== 1. Process table ==")
    line("process records", n_rec, E["process records"])
    line("processes (unique pid,ppid)", len(g), E["processes (unique pid,ppid)"])
    line("max PID", int(g.pid.max()), E["max PID"])

    multi, rho = pid_order_check(pr)
    print("\n== 2. Assumption check (Section 5.1) ==")
    print(f"  PIDs with more than one parent          {multi:>10,}   (paper: 1 desktop process)")
    print(f"  Spearman(PID, first-seen time)          {rho:>10.4f}   (paper: 0.9996)")
    if not (rho > 0.99):
        print("  WARNING: PID order does not follow time. The rule's assumption fails on this file.")

    accepted, decisions, Gamma, A = tree_reconstruction(g)
    D = pd.DataFrame(decisions)
    g["label_corrected"] = corrected_labels(g, accepted)
    promoted = g[(g.label_official == 0) & (g.label_corrected == 1)].copy()
    promoted["ghost_parent"] = promoted.ppid
    promoted["anchor"] = promoted.ppid.map(accepted)
    promoted["gap"] = promoted.ghost_parent - promoted.anchor

    print("\n== 3. Tree reconstruction rule (Algorithm 1) ==")
    line("anchors |A|", len(A), E["anchors |A|"])
    line("unrecorded parents |Γ|", len(Gamma), E["unrecorded parents |Γ|"])
    line("processes with unrecorded parent", int(g.ppid.isin(Gamma).sum()), E["processes with unrecorded parent"])
    line("Γ below first anchor", int((D.reason == "no anchor below").sum()), E["Γ below first anchor"])
    line("accepted |Γ*|", len(accepted), E["accepted |Γ*|"])
    line("promoted processes", len(promoted), E["promoted processes"])
    line("promoted process records", int(promoted.n_records.sum()), E["promoted process records"])
    acc = D[D.accepted]
    print(f"  gaps of accepted parents: {acc.gap.astype(int).value_counts().sort_index().to_dict()}"
          "   (paper: {1: 49, 2: 1, 4: 1})")
    rej = D[(~D.accepted) & D.gap.notna()]
    if len(rej):
        print(f"  smallest gap among rejected parents: {int(rej.gap.min())}   (paper: 317)")
    print(f"  extra promotions if official rule re-applied: {closure_extra(g, g.label_corrected.copy())}   (paper: 0)")
    print("\n  promoted processes by executable:")
    for exe, n in promoted.exe.str.split("/").str[-1].value_counts().head(10).items():
        print(f"    {exe:20s} {n:,}")

    # -------------------------------------------------------------- write
    D.to_csv(os.path.join(a.out, "ghost_decisions.csv"), index=False)
    promoted[["pid", "ppid", "ghost_parent", "anchor", "gap", "exe", "cmd", "t", "n_records"]] \
        .to_csv(os.path.join(a.out, "promoted_processes.csv"), index=False)
    g[["pid", "ppid", "exe", "cmd", "t", "n_records", "label_official", "label_corrected"]] \
        .to_csv(os.path.join(a.out, "process_labels.csv"), index=False)
    if not a.no_full:
        positives = g[g.label_corrected.eq(1)]
        key = set(zip(positives.pid, positives.ppid))
        is_proc = P["type"].str.strip() == "Process"
        pid = to_num(P["pid"]); ppid = to_num(P["ppid"])
        hit = is_proc & pd.Series([(int(x), int(y)) in key if pd.notna(x) and pd.notna(y) else False
                                   for x, y in zip(pid, ppid)], index=P.index)
        lab_corr = to_num(P["label"]).fillna(0).astype(int)
        n_changed = int((hit & lab_corr.eq(0)).sum())
        lab_corr[hit] = 1
        P.columns = P.attrs.get("orig_columns", list(P.columns))
        P["label_corrected"] = lab_corr
        base = os.path.splitext(os.path.basename(a.csv))[0]
        P.to_csv(os.path.join(a.out, f"{base}_corrected.csv"), index=False)
        print(f"\n  full export: {n_changed:,} process records changed 0 -> 1")
    print(f"\nwritten to {a.out}/")


if __name__ == "__main__":
    main()
