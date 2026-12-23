#!/usr/bin/env python3
"""theia_gap_diagnose.py - usage: python3 theia_gap_diagnose.py subjects.csv [outdir]
Input: CSV from theia_extract_full.py."""
import sys, os, pandas as pd, numpy as np
from scipy.stats import spearmanr
path = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "theia_diag"; os.makedirs(out, exist_ok=True)
df = pd.read_csv(path, low_memory=False)
d = pd.DataFrame({"uuid": df.uuid, "puuid": df.parentSubject, "cid": pd.to_numeric(df.cid, errors="coerce"),
    "ppid": pd.to_numeric(df.ppid, errors="coerce"), "t": pd.to_numeric(df.startTimestampNanos, errors="coerce"),
    "cmd": df.cmdLine.fillna(df.name).astype(str)})
d = d[df.type.eq("SUBJECT_PROCESS").values].dropna(subset=["cid", "t"]).drop_duplicates("uuid").copy()
d["t"] = (d.t - d.t.min()) / 1e9
print("processes:", len(d), "| span (h):", round(d.t.max()/3600, 1))
print("NULL parentSubject:", int(d.puuid.isna().sum()), "| PPID missing:", int(d.ppid.isna().sum()))

tg = set(d.cid.astype(int))
gh = d[d.ppid.notna() & ~d.ppid.isin(tg)]
G = gh.groupby("ppid").agg(children=("uuid", "size"), first_s=("t", "min"), last_s=("t", "max"), example_cmd=("cmd", lambda s: s.iloc[0][:80])).reset_index()
G = G.sort_values("children", ascending=False); G.to_csv(f"{out}/A_ghost_ppids.csv", index=False)
print("\nA. PPIDs never seen as a process cid:\n", G.head(25).to_string(index=False))

pm = d.set_index("uuid").cid.rename("par_cid")
j = d.dropna(subset=["puuid"]).join(pm, on="puuid"); ok = j.par_cid.notna()
print("\nB. parent UUID recorded:", int(ok.sum()), "of", len(j), "| PPID == parent's cid:", round((j.loc[ok, "par_cid"] == j.loc[ok, "ppid"]).mean()*100, 2), "%")
bad = j[ok & (j.par_cid != j.ppid)]; bad.head(200).to_csv(f"{out}/B_parent_mismatch.csv", index=False); print("   mismatches:", len(bad))

d = d.sort_values("t"); d["hour"] = (d.t // 3600).astype(int); R = []
for h, g in d.groupby("hour"):
    if len(g) > 50: R.append(dict(hour=h, n=len(g), pid_min=g.cid.min(), pid_max=g.cid.max(), spearman=spearmanr(g.cid, g.t)[0]))
R = pd.DataFrame(R); R.to_csv(f"{out}/C_hourly_spearman.csv", index=False)
print("\nC. hourly Spearman: median", round(R.spearman.median(), 3), "| hours >0.9:", int((R.spearman > .9).sum()), "of", len(R))
m = (d.t // 60).astype(int); b = d.groupby(m).cid.median(); drops = b.diff().lt(-10000)
print("   wrap-arounds (1-min median PID drops >10,000):", int(drops.sum()))
d["segment"] = drops.cumsum().reindex(m.values).values
S = pd.DataFrame([dict(segment=int(s), n=len(g), start_h=round(g.t.min()/3600, 2), end_h=round(g.t.max()/3600, 2),
    spearman=spearmanr(g.cid, g.t)[0], reused_pids=int(g.groupby("cid").uuid.nunique().gt(1).sum())) for s, g in d.groupby("segment") if len(g) > 50])
S.to_csv(f"{out}/C_segments.csv", index=False); print(S.to_string(index=False))
