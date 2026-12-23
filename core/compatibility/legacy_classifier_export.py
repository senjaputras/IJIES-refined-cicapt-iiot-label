#!/usr/bin/env python3
"""
Tree reconstruction rule for CICAPT-IIoT (paper Section 4, Eqs. 3-7, Algorithm 1).

Finds attack processes that the official CICAPT-IIoT labels mark as benign
because their parent process was never recorded ("unrecorded parent" / ghost).

The rule reads ONLY pid, ppid and the official label. It does not read
detector output, command lines or timestamps. Command lines and timestamps are
used afterwards, separately, for the corroboration check (set K, Eq. 8) and the
PID-order check (Section 5.1).

Usage:
    python tree_reconstruction.py Phase2_Provenance.csv [--out OUTDIR] [--no-full]

Outputs (in OUTDIR, default ./tree_out):
    ghost_decisions.csv     one row per unrecorded parent: anchor, gap, accepted?, reason
    promoted_processes.csv  one row per process that changed benign -> attack
    process_labels.csv      one row per process (pid, ppid): label_official, label_corrected
    <input>_corrected.csv   every row of the input (snake_case headers) +
                            label_corrected, anchor_pid, sublabel_corrected, _t
                            -> use this for DualSTGNN inference (skip with --no-full)
    ground_truth_phase2_corrected.csv
                            only the rows with label_corrected == 1, same columns

Sub-label of a promoted process (paper Eq. 7, extended):
    sublabel_corrected = official sub-label of the anchor a(p) the unrecorded
    parent p was attributed to. Official rows keep their official sub-label.
    The rule itself still never reads the sub-label; it is copied afterwards.
"""
import argparse, base64, bisect, os, re, sys
from collections import defaultdict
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
    "|K|": 7_051,
    "max PID": 244_020,
}

# Staging directories D (paper Section 5.2, criterion C1)
STAGE_RE = re.compile(r"(?:/home/erfan/staged|(?<![\w/])staged(?:/|\s|$)|/tmp/\.s(?:/|\s|$))")
# base64 payload in Caldera's wrapper: eval "$(echo <payload> | base64 --decode)"
B64_RE = re.compile(r"""echo\s+["']?([A-Za-z0-9+/=]{8,})["']?\s*\|\s*base64""")
C2_WINDOW_S = 2.0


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
        for q in rec_sorted[lo:hi]:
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
        if ok:                                        # Eq. 6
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


# ------------------------------------------------------------------ validation
def norm(s):
    return " ".join(str(s).replace('"', "").replace("'", "").split())


def dec(cmd):
    """Command line with its base64 payload decoded in place, quotes removed."""
    def sub(m):
        payload = m.group(1)
        try:
            txt = base64.b64decode(payload + "=" * (-len(payload) % 4)).decode("utf-8", "replace")
        except Exception:
            txt = payload
        return m.group(0).replace(payload, txt)
    return norm(B64_RE.sub(sub, cmd))


def corroboration_set(g):
    """Eq. 8. K over candidates (officially benign processes). Uses cmd and t only."""
    cand = g[g.label_official == 0]
    c1 = cand.cmd.str.contains(STAGE_RE, regex=True)
    labeled = g[(g.label_official == 1) & g.cmd.str.contains("base64", regex=False)]
    c2 = pd.Series(False, index=cand.index)
    has_t = cand.t.notna()
    cn = cand.cmd.map(norm)
    for _, u in labeled.iterrows():
        if pd.isna(u.t):
            continue
        d = dec(u.cmd)
        w = has_t & (cand.t - u.t >= 0) & (cand.t - u.t <= C2_WINDOW_S) & (cn != "")
        idx = cand.index[w]
        if len(idx):
            c2.loc[idx] |= cn.loc[idx].map(lambda c: c in d)
    K = set(cand.index[c1 | c2])
    return K, int(c1.sum()), int(c2.sum())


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


# ------------------------------------------------------------------ main
def line(name, got, exp=None):
    e = "" if exp is None else f"   (paper: {exp:,})" + ("  OK" if got == exp else "  <-- differs")
    print(f"  {name:38s} {got:>10,}{e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="tree_out")
    ap.add_argument("--no-full", action="store_true", help="do not write the full corrected export")
    a = ap.parse_args()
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

    print("\n== 4. Independent corroboration (Eq. 8-9; NOT used by the rule) ==")
    K, n1, n2 = corroboration_set(g)
    S = set(promoted.index)
    line("|K|", len(K), E["|K|"])
    print(f"  C1 (staging dir) {n1:,}   C2 (decoded wrapper, <=2 s) {n2:,}")
    if len(S):
        print(f"  CS = |S∩K|/|S| = {len(S & K):,}/{len(S):,} = {len(S & K)/len(S):.2%}   (paper: 7,051/7,052)")
    if len(K):
        print(f"  CR = |S∩K|/|K| = {len(S & K):,}/{len(K):,} = {len(S & K)/len(K):.2%}   (paper: 100%)")
    outside = promoted.loc[sorted(S - K), ["pid", "ppid", "exe", "cmd"]]
    if len(outside):
        print("  promoted but outside K (paper: only uname -p, PID 138112):")
        print("    " + outside.to_string(index=False).replace("\n", "\n    "))
    missed = g.loc[sorted(K - S), ["pid", "ppid", "exe", "cmd"]]
    if len(missed):
        print(f"  in K but NOT promoted: {len(missed)}")
        print("    " + missed.head(10).to_string(index=False).replace("\n", "\n    "))
    g["in_K"] = g.index.isin(K)
    promoted["in_K"] = promoted.index.isin(K)

    # -------------------------------------------------------------- write
    D.to_csv(os.path.join(a.out, "ghost_decisions.csv"), index=False)
    promoted[["pid", "ppid", "ghost_parent", "anchor", "gap", "exe", "cmd", "t", "n_records", "in_K"]] \
        .to_csv(os.path.join(a.out, "promoted_processes.csv"), index=False)
    g[["pid", "ppid", "exe", "cmd", "t", "n_records", "label_official", "label_corrected", "in_K"]] \
        .to_csv(os.path.join(a.out, "process_labels.csv"), index=False)
    # ---------------------------------------------- row-level ground truth
    # Sub-label of each anchor = its official sub-label. Must be unique per PID,
    # otherwise inheritance is ambiguous and we stop rather than guess.
    if "sublabel" not in P.columns:
        sys.exit("no sub-label column (subLabel / sublabel) in input: cannot build sublabel_corrected")
    is_proc = P["type"].str.strip() == "Process"
    pid = to_num(P["pid"]); ppid = to_num(P["ppid"])
    lab_off = (to_num(P["label"]).fillna(0) > 0).astype(int)
    sub_off = P["sublabel"].fillna("0").astype(str).str.strip()
    anc_rows = is_proc & (lab_off == 1) & pid.notna()
    anc_sub = sub_off[anc_rows].groupby(pid[anc_rows].astype(np.int64)).agg(lambda s: sorted(set(s)))
    ambiguous = anc_sub[anc_sub.map(len) > 1]
    if len(ambiguous):
        sys.exit(f"anchor PIDs with more than one official sub-label: {ambiguous.to_dict()}")
    anc_sub = anc_sub.map(lambda s: s[0]).to_dict()
    missing = sorted(set(accepted.values()) - set(anc_sub))
    if missing:
        sys.exit(f"accepted anchors without an official sub-label: {missing}")

    key = dict(zip(zip(promoted.pid, promoted.ppid), promoted.anchor))   # (pid,ppid) -> anchor
    row_anchor = pd.Series([key.get((int(x), int(y))) if s and pd.notna(x) and pd.notna(y) else None
                            for s, x, y in zip(is_proc, pid, ppid)], index=P.index, dtype="float")
    hit = row_anchor.notna()                                  # promoted process records

    lab_corr = lab_off.copy()
    lab_corr[hit] = 1
    anchor_pid = pd.Series(np.nan, index=P.index)
    anchor_pid[anc_rows] = pid[anc_rows]                      # official process: its own PID
    anchor_pid[hit] = row_anchor[hit]                         # promoted: attributed anchor a(p)
    sub_corr = sub_off.copy()
    sub_corr[hit] = row_anchor[hit].astype(np.int64).map(anc_sub)
    t_row = pd.Series(np.nan, index=P.index)
    for col in ("seen time", "start time", "time"):
        if col in P.columns:
            t_row = t_row.fillna(to_num(P[col]))

    # consistency checks (stop on failure, never write a silently wrong file)
    assert int(hit.sum()) == int(promoted.n_records.sum()), "promoted record count mismatch"
    assert (lab_off[hit] == 0).all(), "a promoted record was already officially labeled"
    assert sub_corr[hit].notna().all(), "promoted record without inherited sub-label"
    assert (sub_corr[~hit] == sub_off[~hit]).all(), "official sub-label changed on a non-promoted row"

    out = P.copy()
    out.columns = [c.replace(" ", "_") for c in P.columns]   # snake_case, as in the GT file
    out["label"] = lab_off
    out["sublabel"] = sub_off
    out["label_corrected"] = lab_corr
    out["anchor_pid"] = anchor_pid
    out["sublabel_corrected"] = sub_corr
    out["_t"] = t_row
    num = [c for c in ("uid", "egid", "gid", "euid", "pid", "ppid", "seen_time", "start_time",
                       "event_id", "time") if c in out.columns]
    for c in num:
        out[c] = to_num(out[c])

    print("\n== 5. Row-level ground truth ==")
    print(f"  process records changed 0 -> 1           {int(hit.sum()):>10,}   (paper: 14,104)")
    print(f"  rows with label_corrected == 1           {int((lab_corr == 1).sum()):>10,}")
    print("  promoted records by inherited sub-label:")
    for s, n in sub_corr[hit].value_counts().items():
        print(f"    {s:20s} {n:,}")

    gt = out[out.label_corrected == 1]
    gt.to_csv(os.path.join(a.out, "ground_truth_phase2_corrected.csv"), index=False)
    if not a.no_full:
        base = os.path.splitext(os.path.basename(a.csv))[0]
        out.to_csv(os.path.join(a.out, f"{base}_corrected.csv"), index=False)
        print(f"  full export written: {len(out):,} rows")
    print(f"\nwritten to {a.out}/")


if __name__ == "__main__":
    main()
