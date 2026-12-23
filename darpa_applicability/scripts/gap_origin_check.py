#!/usr/bin/env python3
"""gap_origin_check.py - usage: python3 gap_origin_check.py trace-full.csv [outdir]   (also works for theia-full.csv)
Answers: (1) are 'unrecorded parents' just processes that pre-date the capture? (2) is 'PID reuse' real reuse or re-exec? (3) true capture span."""
import sys, os, pandas as pd, numpy as np
path = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "origin_diag"; os.makedirs(out, exist_ok=True)
df = pd.read_csv(path, low_memory=False)
d = df[df.type.eq("SUBJECT_PROCESS")].copy()
d["cid"] = pd.to_numeric(d.cid, errors="coerce"); d["ppid"] = pd.to_numeric(d.ppid, errors="coerce")
d["t_raw"] = pd.to_numeric(d.startTimestampNanos, errors="coerce"); d = d.drop_duplicates("uuid")
pos = d[d.t_raw > 0]; t0 = pos.t_raw.min(); t1 = pos.t_raw.max()
print(f"processes {len(d):,} | t_raw==0: {(d.t_raw==0).sum():,} | true span (h): {(t1-t0)/3.6e12:.1f}")
print("first/last timestamp (UTC):", pd.to_datetime(t0, unit="ns"), pd.to_datetime(t1, unit="ns"))
d["t"] = np.where(d.t_raw > 0, (d.t_raw - t0) / 1e9, np.nan)

cids = set(d.cid.dropna().astype(int)); nul = d[d.parentSubject.isna()].copy()
nul["ppid_recorded_as_cid"] = nul.ppid.isin(cids); nul["start_zero"] = nul.t_raw.eq(0)
print("\n1. NULL parentSubject:", len(nul))
print(pd.crosstab(nul.start_zero, nul.ppid_recorded_as_cid, rownames=["start t=0"], colnames=["PPID is a recorded cid"]))
gh = d[d.ppid.notna() & ~d.ppid.isin(cids)]
print("children of unrecorded PPIDs:", len(gh), "| of which start t=0:", int(gh.t_raw.eq(0).sum()), "| distinct PPIDs:", gh.ppid.nunique())
gh[["uuid", "cid", "ppid", "t_raw", "cmdLine", "path"]].to_csv(f"{out}/unrecorded_parent_children.csv", index=False)
nul[["uuid", "cid", "ppid", "t_raw", "cmdLine", "path", "ppid_recorded_as_cid"]].to_csv(f"{out}/null_parent_processes.csv", index=False)

m = d[d.t_raw > 0].sort_values(["cid", "t_raw"]); g = m.groupby("cid")
m["prev_t"] = g.t_raw.shift(); m["prev_ppid"] = g.ppid.shift(); m["prev_cmd"] = g.cmdLine.shift()
r = m[m.prev_t.notna()].copy(); r["gap_s"] = (r.t_raw - r.prev_t) / 1e9
r["same_ppid"] = r.ppid.eq(r.prev_ppid)
r["kind"] = np.select([(r.gap_s < 1) & r.same_ppid, (r.gap_s < 60) & r.same_ppid], ["re-exec (same pid, ppid, <1 s)", "re-exec? (same pid, ppid, <60 s)"], "true reuse (different ppid or >60 s)")
print("\n2. consecutive subjects sharing a PID:", len(r)); print(r.kind.value_counts().to_string())
r[["cid", "gap_s", "same_ppid", "kind", "prev_cmd", "cmdLine"]].head(500).to_csv(f"{out}/pid_reuse_sample.csv", index=False)
print("true-reuse events by hour (first 12):"); print(r[r.kind.str.startswith("true")].assign(h=lambda x: (x.t_raw - t0) // 3.6e12).h.value_counts().sort_index().head(12).to_string())
