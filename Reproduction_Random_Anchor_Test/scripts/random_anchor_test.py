#!/usr/bin/env python3
"""Section 5.4.1, Table 7: paired random-anchor and PID-proximity tests.

A draw uses 110 distinct random seeds; the same seeds are passed to all rules.
Phase 2 excludes all official and recovered PIDs; Phase 1 is attack-free.
Random promotions are not confirmed false positives. K is corroboration only.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tree_reconstruction import (read_export, process_table, tree_reconstruction,
                                 corrected_labels)
from corroboration_analysis import corroboration_set

def gap_above_nearest_anchor(values, A_sorted):
    A = np.asarray(A_sorted, dtype=float)
    v = np.asarray(values, dtype=float)
    i = np.searchsorted(A, v, side="left") - 1
    out = np.full(len(v), np.inf)
    ok = i >= 0
    out[ok] = v[ok] - A[i[ok]]
    return out

N_ANCHORS = 110
UNREC_GAPS = [2, 4, 10, 50]          # existing Table 7 rows

def dist_to_anchor_set(values, A_sorted):
    """|v - a| to the nearest anchor, and the same distance ignoring exact matches (d=0)."""
    A = np.asarray(A_sorted, dtype=np.int64)
    v = np.asarray(values, dtype=np.int64)
    i = np.searchsorted(A, v)
    lo = A[np.clip(i - 1, 0, len(A) - 1)]
    hi = A[np.clip(i, 0, len(A) - 1)]
    d = np.minimum(np.abs(v - lo), np.abs(hi - v))
    # nearest anchor strictly different from v (for the d >= 1 version)
    hi2 = A[np.clip(np.searchsorted(A, v, side="right"), 0, len(A) - 1)]
    lo2 = A[np.clip(np.searchsorted(A, v, side="left") - 1, 0, len(A) - 1)]
    d_lo = np.where(lo2 < v, v - lo2, np.iinfo(np.int64).max)
    d_hi = np.where(hi2 > v, hi2 - v, np.iinfo(np.int64).max)
    d_pos = np.minimum(d_lo, d_hi)
    return d, d_pos


def rule_counts(g, A, Gamma, pid_gaps, K=None, official=None):
    """Run every rule with anchor set A on process table g. Returns dict of counts."""
    h = g.copy()
    h["label_official"] = h.pid.isin(A).astype(int)
    cand = h[h.label_official == 0]
    A = np.sort(np.asarray(list(A)))
    out = {}

    acc, _, _, _ = tree_reconstruction(h)
    y = corrected_labels(h, acc)
    S_tree = set(cand.index[y[cand.index] == 1])
    out["tree"] = len(S_tree)
    sets = {"tree": S_tree}

    gap = gap_above_nearest_anchor(cand.ppid.values, A)
    unrec = cand.ppid.isin(Gamma).values
    for N in UNREC_GAPS:
        m = unrec & (gap >= 1) & (gap <= N)
        sets[f"unrec_le{N}"] = set(cand.index[m])
        out[f"unrec_le{N}"] = int(m.sum())

    d0, dpos = dist_to_anchor_set(cand.ppid.values, A)
    for N in pid_gaps:
        m = (d0 > 0) & (d0 <= N)
        sets[f"pid_le{N}"] = set(cand.index[m])
        out[f"pid_le{N}"] = int(m.sum())
        out[f"pid_le{N}_d0"] = int((d0 <= N).sum())

    if official is not None:
        out["tree_official_anchor_overlap"] = len(set(g.loc[list(S_tree), "pid"]) & official)
    if K is not None:
        for k, S in sets.items():
            out[f"{k}_inK"] = len(S & K)
    return out


def run_phase(name, g, pool, Gamma, draws, seed, pid_gaps, K=None, official=None):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for d in range(draws):
        A = rng.choice(pool, N_ANCHORS, replace=False)
        rows.append({"draw": d, **rule_counts(g, A, Gamma, pid_gaps, K, official)})
        if (d + 1) % 100 == 0:
            print(f"  {name}: {d + 1}/{draws} draws  ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def summarize(df, phase, real):
    rules = [c for c in df.columns if c != "draw" and not c.endswith("_inK") and not c.endswith("_overlap")]
    out = []
    for r in rules:
        v = df[r].values.astype(float)
        se = v.std(ddof=1) / np.sqrt(len(v))
        row = {"phase": phase, "rule": r, "draws": len(v),
               "mean": round(v.mean(), 1), "sd": round(v.std(ddof=1), 1),
               "ci95_low": round(v.mean() - 1.96 * se, 1),
               "ci95_high": round(v.mean() + 1.96 * se, 1),
               "p95": int(np.percentile(v, 95)), "max": int(v.max()),
               "real": real.get(r, np.nan) if real else np.nan}
        if f"{r}_inK" in df:
            k = df[f"{r}_inK"].values
            row["K_overlap_mean"] = round(k.mean(), 2)
            row["draws_with_K_overlap"] = int((k > 0).sum())
        out.append(row)
    return pd.DataFrame(out)


def real_counts(g, Gamma, pid_gaps):
    """Counts with the 110 real anchors (the 'Real' column of Table 7)."""
    A = sorted(set(g.loc[g.label_official == 1, "pid"]))
    return rule_counts(g, A, Gamma, pid_gaps)


def load(path):
    try:
        P = read_export(path)
    except SystemExit:
        # Phase 1 exports may have no label column: every process is benign.
        with open(path, "r", errors="replace") as f:
            head = f.readline()
        sep = ";" if head.count(";") > head.count(",") else ","
        P = pd.read_csv(path, sep=sep, low_memory=False, dtype=str)
        P.columns = [c.strip().lower().replace("_", " ") for c in P.columns]
        if not {"type", "pid", "ppid"} <= set(P.columns):
            sys.exit(f"{path}: needs columns type, pid, ppid. Found: {list(P.columns)}")
        P["label"] = "0"
        print(f"  {os.path.basename(path)}: no label column, all processes treated as benign")
    _, g, _ = process_table(P)
    Gamma = set(g.ppid) - set(g.pid)
    return g, Gamma


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase2", required=True)
    ap.add_argument("--phase1")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pid-gaps", type=int, nargs="+", default=[2],
                    help="plain PID-gap bounds N (default: 2, i.e. gap < 3)")
    ap.add_argument("--out", default="placebo_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summaries = []

    # ---------------- Phase 2
    g2, G2 = load(a.phase2)
    acc, _, _, _ = tree_reconstruction(g2)
    y = corrected_labels(g2, acc)
    official = set(g2.pid[g2.label_official == 1])
    recovered = set(g2.pid[(g2.label_official == 0) & (y == 1)])
    pool2 = np.array(sorted(set(g2.pid) - official - recovered))
    if len(official) != N_ANCHORS:
        raise ValueError("Expected 110 official anchors")
    K, _, _ = corroboration_set(g2)
    real2 = real_counts(g2, G2, a.pid_gaps)
    print(f"Phase 2: {len(g2):,} processes, pool {len(pool2):,} PIDs (paper 5,281), |K| {len(K):,}")
    print(f"  real-anchor counts: {real2}")
    d2 = run_phase("Phase 2", g2, pool2, G2, a.draws, a.seed, a.pid_gaps, K, official)
    print(f"Draws promoting official anchor PID(s): {(d2.tree_official_anchor_overlap > 0).sum()}")
    d2.to_csv(os.path.join(a.out, "placebo_draws_phase2.csv"), index=False)
    summaries.append(summarize(d2, 2, real2))

    # ---------------- Phase 1
    if a.phase1:
        g1, G1 = load(a.phase1)
        if g1.label_official.sum():
            raise ValueError("Phase 1 must be attack-free")
        pool1 = np.array(sorted(set(g1.pid)))
        print(f"Phase 1: {len(g1):,} processes (paper 4,942), pool {len(pool1):,} PIDs")
        d1 = run_phase("Phase 1", g1, pool1, G1, a.draws, a.seed + 1, a.pid_gaps)
        d1.to_csv(os.path.join(a.out, "placebo_draws_phase1.csv"), index=False)
        summaries.append(summarize(d1, 1, None))

    S = pd.concat(summaries, ignore_index=True)
    S.to_csv(os.path.join(a.out, "placebo_summary.csv"), index=False)
    print("\n== summary ==")
    print(S.to_string(index=False))

    # ---------------- paste-ready Table 7 rows
    names = {"tree": "Tree reconstruction"}
    names.update({f"unrec_le{N}": f"Unrec. parent, gap ≤ {N}" for N in UNREC_GAPS})
    names.update({f"pid_le{N}": f"PID gap ≤ {N} (either direction)" for N in a.pid_gaps})
    lines = ["| Rule | P1 mean | P1 95th | P2 mean | P2 95th | Real |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r, lab in names.items():
        p1 = S[(S.phase == 1) & (S.rule == r)]
        p2 = S[(S.phase == 2) & (S.rule == r)].iloc[0]
        c1 = (f"{p1.iloc[0]['mean']:.1f} | {p1.iloc[0].p95}" if len(p1) else "run Phase 1 | –")
        lines.append(f"| {lab} | {c1} | {p2['mean']:.1f} | {p2.p95} | {int(p2.real):,} |")
    lines.append(f"\nDraws per phase: {a.draws}, seed {a.seed} (Phase 1 seed {a.seed + 1}), "
                 f"{N_ANCHORS} anchors per draw, same draws for every rule.")
    with open(os.path.join(a.out, "table7_rows.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwritten to {a.out}/")


if __name__ == "__main__":
    main()
