#!/usr/bin/env python3
"""Compare classifiers using official and refined labels, including action/family-level evaluation.

Usage:
  python3 comparative_classifier_experiment.py inputs/Phase2_Provenance_corrected.csv inputs/campaign_action_mapping.csv inputs/attack_info.csv --out results

Dependencies: numpy pandas scipy scikit-learn gensim xgboost.
No fallback classifiers or embeddings. Use a new output directory per run.
Full-capture features reproduce the manuscript's transductive experiment.
Action associations use the campaign action mapping produced by anchor_contamination.py; they are not independent labels.
"""
import argparse, bisect, hashlib, inspect, json, os, sys, time
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline

DIM, WALK_LEN, N_WALKS, EMBED_WINDOW = 64, 30, 10, 5
WINDOW, STRIDE, RADIUS = 120, 60, 2
FEAT = ["type_enc", "subtype_enc", "protocol_enc", "operation_enc", "uid", "gid", "egid", "euid", "pid", "ppid", "remote_port", "permissions", "epoch", "version", "hour_of_day", "day_of_week", "degree"]
DROP = {"pid", "ppid", "epoch", "hour_of_day", "day_of_week"}
MODEL_NAMES = ["XGBoost", "Extra Trees", "k-NN", "Random Forest", "AdaBoost", "Decision Tree", "SVM", "Naive Bayes"]
REP_NAMES = ["node2vec", "attributes_full_window", "attributes_full_node", "attributes_drop_window", "attributes_drop_node"]
BLOCKS = [[3,18,31,66,72],[2,4,5,6,17,25,26,27,43,45,50,57,63],[0,7,10,11,14,16,20,29,32,44,49,52,55,58,64,67,71],[8,9,12,15,23,24,28,30,35,37,39,42,51,53,59,61,62,65,70],[1,13,19,21,22,33,34,36,38,40,41,46,47,48,54,56,60,68,69]]

def load(path):
    P = pd.read_csv(path, low_memory=False)
    P.columns = P.columns.str.strip().str.lower().str.replace(" ", "_")
    if "label_corrected" not in P:
        sys.exit("file has no label_corrected column: run tree_reconstruction.py first")
    N = P[P["id"].notna()].drop_duplicates("id").reset_index(drop=True)
    E = P[P["id"].isna()][["from", "to", "type", "time"]].dropna(subset=["from", "to"])
    idx = {k: i for i, k in enumerate(N["id"])}
    E = E[E["from"].isin(idx) & E["to"].isin(idx)].copy()
    E["u"] = E["from"].map(idx); E["v"] = E["to"].map(idx)
    return N, E, idx

def labels(N, E):
    """Official and corrected node labels, artifacts labeled by the official rule:
    an artifact is attack iff it WasGeneratedBy an attack process."""
    is_proc = (N["type"] == "Process").values
    y_off = N["label"].fillna(0).astype(int).values.copy()
    y_proc_corr = np.where(is_proc, N["label_corrected"].fillna(0).astype(int).values, 0)
    wgb = E[E["type"] == "WasGeneratedBy"]           # from = artifact, to = process

    def propagate(y_proc):
        y = y_proc.copy()
        art = wgb["u"].values[y_proc[wgb["v"].values] == 1]
        y[art] = 1
        return y

    # sanity check: the rule must reproduce the official artifact labels exactly
    y_off_rebuilt = propagate(np.where(is_proc, y_off, 0))
    nonedge = ~N["type"].isin(["Process", "Artifact"]).values
    ok = (y_off_rebuilt[~nonedge] == y_off[~nonedge]).all()
    print(f"  official artifact labels reproduced by WasGeneratedBy rule: {ok}")
    if not ok:
        print("  WARNING: mismatch nodes:", int((y_off_rebuilt != y_off).sum()))
    y_corr = propagate(y_proc_corr)
    y_corr = np.maximum(y_corr, y_off)               # never drop an official label
    return y_off, y_corr

def node_time(N, E):
    t = pd.to_numeric(N["seen_time"], errors="coerce").fillna(pd.to_numeric(N["start_time"], errors="coerce"))
    et = pd.to_numeric(E["time"], errors="coerce")
    first = pd.concat([pd.Series(et.values, index=E["u"].values),
                       pd.Series(et.values, index=E["v"].values)]).groupby(level=0).min()
    t = t.values.copy()
    m = np.isnan(t)
    t[m] = first.reindex(np.where(m)[0]).values
    return t

def adjacency(E, n):
    uv = E[["u", "v"]].drop_duplicates().values
    A = sp.coo_matrix((np.ones(len(uv)), (uv[:, 0], uv[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32).tocsr()    # undirected, as NetworkX node2vec default
    return A, len(uv)

class _Walks:
    """Streams walks to gensim as lists of string tokens (restartable, low memory)."""
    def __init__(self, W): self.W = W
    def __iter__(self):
        for row in self.W:
            yield [str(x) for x in row]

def random_walks(A, seed):
    """Uniform random walks = Node2Vec walks with p = q = 1 (computed without the
    per-edge probability tables that make the `node2vec` package run out of memory)."""
    rng = np.random.default_rng(seed)
    n = A.shape[0]; indptr, ind = A.indptr, A.indices
    deg = np.diff(indptr)
    start = np.repeat(np.arange(n), N_WALKS)
    start = start[deg[start] > 0]
    W = np.empty((len(start), WALK_LEN), dtype=np.int32); W[:, 0] = start
    for s in range(1, WALK_LEN):
        cur = W[:, s - 1]
        W[:, s] = ind[indptr[cur] + (rng.random(len(cur)) * deg[cur]).astype(np.int64)]
    return W

def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1], 0.5
    return clf.decision_function(X), 0.0

def best_threshold(s, y, default):
    """Threshold that maximizes F1 on the validation set (the only tuned quantity)."""
    if y.sum() == 0 or y.sum() == len(y):
        return default
    cand = np.unique(np.concatenate([np.quantile(s, np.linspace(0, 1, 201)), [default]]))
    f = [f1_score(y, (s >= c).astype(int), zero_division=0) for c in cand]
    return float(cand[int(np.argmax(f))])

def hour_blocks(N, E, t):
    """Group = 1-hour block of the node's time; both records of a process share one time."""
    proc = (N["type"] == "Process").values
    df = pd.DataFrame({"t": t, "pid": pd.to_numeric(N["pid"], errors="coerce"),
                       "ppid": pd.to_numeric(N["ppid"], errors="coerce")})
    df.loc[proc, "t"] = df[proc].groupby(["pid", "ppid"]).t.transform("min")
    t0 = np.nanmin(df.t.values)
    return np.floor((df.t.values - t0) / 3600).astype(int), df

def leakage_check(df, sets, y_off, y_corr):
    rec = (y_corr == 1) & (y_off == 0)
    where = np.full(len(df), -1)
    for i, s in enumerate(sets):
        where[s] = i
    proc_pairs = df.assign(w=where).dropna(subset=["pid"]).groupby(["pid", "ppid"]).w.nunique()
    burst = pd.DataFrame({"g": df.ppid.values[rec], "w": where[rec]}).groupby("g").w.nunique()
    return int((proc_pairs > 1).sum()), int((burst > 1).sum())

def _get_sublabels(N):
    """Normalised subLabel series: strips trailing semicolons, fills NaN with '0'."""
    return N["sublabel"].fillna("0").astype(str).str.rstrip(";")

def tactic_folds(N, h, y_off, y_corr, val_frac=0.15, seed=0):
    """Leave-one-tactic-out CV over the ATT&CK tactics in subLabel.

    For each of the 9 tactics in the official attack labels:
      test  = ALL nodes whose hour block contains any original attack process of that tactic.
              (Keeps the entire burst context together; prevents time-axis leakage.)
      val   = random hour blocks from the remaining pool, excluding burst hours.
      train = everything else.

    Recovered nodes are assigned by hour, not by their official subLabel.

    Yields: (fold_index, train_idx, val_idx, test_idx, tactic_name)
    """
    rec = (y_corr == 1) & (y_off == 0)
    burst_hours = set(pd.Series(h[rec]).value_counts().nlargest(2).index)
    rng = np.random.default_rng(seed)

    sub = _get_sublabels(N)
    is_proc = (N["type"] == "Process").values
    tactics = sorted(set(sub.values[is_proc & (y_off == 1)]) - {"0", "nan"})

    idx = np.arange(len(N))
    for k, tactic in enumerate(tactics):
        tac_mask = is_proc & (y_off == 1) & (sub.values == tactic)
        tac_hours = set(h[tac_mask])

        te = idx[np.isin(h, list(tac_hours))]
        rest = idx[~np.isin(idx, te)]

        pool = sorted(set(h[rest]) - burst_hours - tac_hours)
        n_val = max(1, int(round(val_frac * len(set(h)))))
        val_h = set(rng.choice(pool, size=min(n_val, len(pool)), replace=False))
        va = rest[np.isin(h[rest], list(val_h))]
        tr = rest[~np.isin(h[rest], list(val_h))]
        yield k, tr, va, te, tactic

def canon_perm(v):
    try:
        f = float(v)
        if not np.isfinite(f) or f <= 0:
            return 0
        return int(str(int(f)), 8) & 0o7777
    except (ValueError, TypeError):
        return 0

def node_features(N, E):
    """The 17 notebook features for every node (Phase 2 graph), standardised."""
    C = {c: str(c).strip().lower().replace(" ", "_") for c in N.columns}
    n = N.rename(columns=C)
    F = pd.DataFrame(index=n.index)
    for col, key in (("type", "type_enc"), ("subtype", "subtype_enc"), ("protocol", "protocol_enc")):
        v = n[col].fillna("unknown").astype(str) if col in n else pd.Series("unknown", index=n.index)
        F[key] = LabelEncoder().fit_transform(v).astype(np.float32)
    F["operation_enc"] = 0.0                       # constant in the notebook ('unknown' only)
    for c in ("uid", "gid", "egid", "euid", "pid", "ppid", "remote_port", "epoch", "version"):
        F[c] = pd.to_numeric(n[c], errors="coerce").fillna(0.0) if c in n else 0.0
    F["permissions"] = n["permissions"].map(canon_perm) if "permissions" in n else 0
    tcol = "seen_time" if "seen_time" in n else "start_time"
    ts = pd.to_numeric(n[tcol], errors="coerce").fillna(0.0)
    ok = ts > 1e8
    dt = pd.to_datetime(ts.where(ok), unit="s", errors="coerce")
    F["hour_of_day"] = dt.dt.hour.fillna(0).astype(np.float32)
    F["day_of_week"] = dt.dt.dayofweek.fillna(0).astype(np.float32)
    deg = np.zeros(len(n), np.float32)
    np.add.at(deg, E["u"].values, 1.0); np.add.at(deg, E["v"].values, 1.0)
    F["degree"] = deg
    return StandardScaler().fit_transform(F[FEAT].to_numpy(np.float32)).astype(np.float32), ts.values

def build_snapshots(N, E, X, ts, y_off, y_corr):
    """One row per (window, process centre active in that window)."""
    E = E.drop_duplicates(["u", "v"]).reset_index(drop=True)          # as in the notebook
    et = pd.to_numeric(E["time"], errors="coerce").fillna(0).values.astype(np.int64)
    order = np.argsort(et, kind="stable")
    su, sv, st = E["u"].values[order], E["v"].values[order], et[order]
    is_proc = (N["type"] == "Process").values
    valid = ts > 1e8
    t0, t1 = int(ts[valid].min()), int(ts[valid].max())
    starts = range(t0, t1 - WINDOW + 1, STRIDE)
    rows_c, rows_w, rows_f, wat_off, wat_cor = [], [], [], [], []
    d = X.shape[1]
    for wi, ws in enumerate(starts):
        lo = bisect.bisect_left(st, ws); hi = bisect.bisect_left(st, ws + WINDOW)
        if hi <= lo:
            continue
        a, b = su[lo:hi], sv[lo:hi]
        nodes = np.unique(np.concatenate([a, b]))
        loc = {g: i for i, g in enumerate(nodes)}
        ia = np.fromiter((loc[g] for g in a), np.int64, len(a)); ib = np.fromiter((loc[g] for g in b), np.int64, len(b))
        m = len(nodes)
        A = sp.coo_matrix((np.ones(len(ia), np.float32), (ia, ib)), shape=(m, m)).tocsr()
        R = sp.identity(m, format="csr", dtype=np.float32)
        frontier = R
        for _ in range(RADIUS):
            frontier = (frontier @ A); frontier.data[:] = 1.0
            R = R + frontier; R.data[:] = 1.0
        procs = np.nonzero(is_proc[nodes])[0]
        if len(procs) == 0:
            continue
        Rp = R[procs]; size = np.asarray(Rp.sum(1)).ravel()
        F = (Rp @ X[nodes]) / size[:, None]
        F = np.hstack([F, size[:, None]]).astype(np.float32)
        rows_c.append(nodes[procs]); rows_w.append(np.full(len(procs), wi)); rows_f.append(F)
        wat_off.append(np.full(len(procs), bool(y_off[nodes].any())))
        wat_cor.append(np.full(len(procs), bool(y_corr[nodes].any())))
    return (np.concatenate(rows_c), np.concatenate(rows_w), np.vstack(rows_f),
            np.concatenate(wat_off), np.concatenate(wat_cor), len(list(starts)))

def embed(A):
    from gensim.models import Word2Vec
    m = Word2Vec(_Walks(random_walks(A, 0)), vector_size=DIM,
                 window=EMBED_WINDOW, min_count=0, sg=1, workers=1, seed=0)
    return np.array([m.wv[str(i)] if str(i) in m.wv.key_to_index else np.zeros(DIM)
                     for i in range(A.shape[0])], dtype=np.float32)


def classifier(name, seed, jobs):
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=.3,
                             subsample=1., eval_metric="logloss", random_state=seed, n_jobs=jobs)
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=200, n_jobs=jobs, random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=jobs, random_state=seed)
    if name == "k-NN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf", random_state=seed))
    if name == "AdaBoost":
        kw = {"algorithm": "SAMME"} if "algorithm" in inspect.signature(AdaBoostClassifier).parameters else {}
        return AdaBoostClassifier(n_estimators=50, learning_rate=1., random_state=seed, **kw)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "Naive Bayes":
        return GaussianNB()
    raise ValueError(name)


def fixed_folds(h, yo, yc):
    rng = np.random.default_rng(0)
    rec = (yc==1)&(yo==0)
    bursts = set(pd.Series(h[rec]).value_counts().nlargest(2).index)
    assert sorted(sum(BLOCKS, [])) == sorted(set(h))
    for k, blocks in enumerate(BLOCKS):
        te = np.flatnonzero(np.isin(h, blocks))
        rest = np.flatnonzero(~np.isin(h, blocks))
        pool = sorted(set(h[rest])-bursts)
        vh = rng.choice(pool, size=11, replace=False)
        va = rest[np.isin(h[rest], vh)]
        tr = rest[~np.isin(h[rest], vh)]
        yield k,tr,va,te,"grouped"


def action_metadata(N, E, yo, yc, mapping_path, attack_path):
    M = pd.read_csv(mapping_path, low_memory=False)
    keys = ["pid","missing_parent_pid"]
    if M.duplicated(keys).any():
        raise ValueError("Campaign action mapping has duplicate process keys")
    doc = pd.read_csv(attack_path)
    doc["PID"] = pd.to_numeric(doc["PID"], errors="raise").astype(int)
    doc["tactic"] = doc["Tactic Name"].str.strip().str.lower().str.replace("_"," ").str.replace("-"," ")
    doc["technique"] = doc["Technique Name"].fillna("").astype(str)
    if doc.PID.duplicated().any():
        raise ValueError("Documented action roots must be unique")
    doc = doc.set_index("PID")
    M["action_root_pid"] = M.action_root_pid.astype(int)
    if not M.action_root_pid.isin(doc.index).all():
        raise ValueError("Mapped action root missing from attack_info.csv")
    root_to_id = M[["action_root_pid","action_id"]].drop_duplicates().set_index("action_root_pid").action_id
    if root_to_id.index.has_duplicates or root_to_id.duplicated().any():
        raise ValueError("Expected one-to-one campaign action/root mapping")
    root_to_id = root_to_id.to_dict()
    for pid in doc.index:
        root_to_id.setdefault(pid, f"DOC_{pid}")
    if len(set(root_to_id.values())) != len(root_to_id):
        raise ValueError("Duplicate action ID")
    p = pd.to_numeric(N.pid,errors="coerce"); pp = pd.to_numeric(N.ppid,errors="coerce")
    proc = N.type.eq("Process").to_numpy()
    rec = (yc==1)&(yo==0)
    pairs = {(int(p[i]),int(pp[i])) for i in np.flatnonzero(proc&rec)}
    mkeys = set(map(tuple,M[keys].astype(int).to_numpy()))
    if pairs != mkeys:
        raise ValueError(f"Recovered process mapping differs: missing {len(pairs-mkeys)}, extra {len(mkeys-pairs)}")
    by_pair = M.set_index(keys)
    root = np.full(len(N),-1,dtype=int)
    family = np.full(len(N),"",dtype=object)
    corroborated = np.full(len(N),-1,dtype=int)
    basis = np.full(len(N),"unmapped",dtype=object)
    official_parents = {}
    for i in np.flatnonzero(proc&(yo==1)):
        if pd.notna(p[i]) and pd.notna(pp[i]):
            official_parents.setdefault(int(p[i]),set()).add(int(pp[i]))
    sub = _get_sublabels(N).replace({"CandC":"command and control","credentialAccess":"credential access","defenceEvasion":"defense evasion","initialAccess":"initial access","lateralMovement":"lateral movement"}).str.lower().str.replace("_"," ").str.replace("-"," ").to_numpy()
    for i in np.flatnonzero(proc&rec):
        pid,par = int(p[i]),int(pp[i])
        r = by_pair.loc[(pid,par)]
        root[i] = int(r.action_root_pid); family[i] = f"{root[i]}:{par}"
        corroborated[i] = int(r.in_K)
        basis[i] = "recovered_action_mapping"
    for i in np.flatnonzero(proc&(yo==1)):
        if pd.isna(p[i]): continue
        q = int(p[i]); visited = set()
        while q not in visited:
            visited.add(q)
            if q in doc.index:
                # Only accept a documented root with the same official tactic.
                if sub[i] == doc.loc[q,"tactic"]:
                    root[i]=q; basis[i]="official_root_or_ancestry"
                break
            parents = official_parents.get(q,set())
            if len(parents)!=1: break
            q = next(iter(parents))
    # Artifact action attribution: unique mapped generating process only, never guess.
    generated = E[E.type.eq("WasGeneratedBy")]
    for u, g in generated.groupby("u"):
        if proc[u] or yc[u]!=1: continue
        candidates = g.v.to_numpy()
        candidates = candidates[(yc[candidates]==1)&(yo[candidates]==yo[u])]
        roots = set(root[candidates])
        if len(roots)==1 and -1 not in roots:
            root[u]=next(iter(roots)); basis[u]="unique_WasGeneratedBy"
            fam=set(family[candidates]); ks=set(corroborated[candidates])
            if len(fam)==1: family[u]=next(iter(fam))
            if len(ks)==1: corroborated[u]=next(iter(ks))
    return pd.DataFrame({"node_idx":np.arange(len(N)), "node_id":N.id, "node_type":N.type,
                         "pid":p,"ppid":pp,"official":yo,"refined":yc,
                         "action_id":[root_to_id.get(x,"") for x in root],
                         "action_root_pid":root,"action_tactic":[doc.loc[x,"tactic"] if x in doc.index else "" for x in root],
                         "action_technique":[doc.loc[x,"technique"] if x in doc.index else "" for x in root],
                         "process_family":family,"in_K":corroborated,"action_basis":basis,
                         "official_tactic":np.where(proc&(yo==1),sub,"")})


def div(x,y):
    return x/y if y else np.nan


def metrics(d):
    p=d.pred.to_numpy()==1
    o=d.official.to_numpy()==1
    c=d.refined.to_numpy()==1
    r=c&~o; b=~c
    out={"n_test":len(d),"n_official_attack":int(o.sum()),"n_recovered":int(r.sum()),
         "n_benign_both":int(b.sum()),"official_detected":int((p&o).sum()),
         "recovered_detected":int((p&r).sum()),"benign_alerts":int((p&b).sum())}
    for n,y,mask in [("official",o,np.ones(len(o),bool)),("refined",c,np.ones(len(o),bool)),("agreed",o,~r)]:
        out.update({f"{n}_tp":int((p&y&mask).sum()),f"{n}_fp":int((p&~y&mask).sum()),
                    f"{n}_fn":int((~p&y&mask).sum()),f"{n}_tn":int((~p&~y&mask).sum())})
    return out


def rates(row):
    row["original_attack_recall"]=div(row["official_detected"],row["n_official_attack"])
    row["recovered_node_recall"]=div(row["recovered_detected"],row["n_recovered"])
    for n in ["official","refined","agreed"]:
        tp,fp,fn,tn=(row[f"{n}_{k}"] for k in ("tp","fp","fn","tn"))
        row[f"{n}_precision"]=div(tp,tp+fp); row[f"{n}_recall"]=div(tp,tp+fn)
        row[f"{n}_f1"]=div(2*tp,2*tp+fp+fn); row[f"{n}_accuracy"]=div(tp+tn,tp+fp+fn+tn)
    return row


def append_csv(d, path):
    d.to_csv(path,mode="a",header=not path.exists(),index=False,compression="infer")


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corrected_csv"); ap.add_argument("action_mapping"); ap.add_argument("attack_info")
    ap.add_argument("--out",default="results")
    ap.add_argument("--models",nargs="+",choices=MODEL_NAMES,default=MODEL_NAMES)
    ap.add_argument("--representations",nargs="+",choices=REP_NAMES,default=REP_NAMES)
    ap.add_argument("--protocols",nargs="+",choices=["grouped","tactic"],default=["grouped","tactic"])
    ap.add_argument("--jobs",type=int,default=-1)
    ap.add_argument("--prepare-only",action="store_true")
    a=ap.parse_args()
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): ap.error("Output directory must be empty (avoid mixing runs)")
    out.mkdir(parents=True,exist_ok=True)
    N,E,_=load(a.corrected_csv); yo,yc=labels(N,E)
    meta=action_metadata(N,E,yo,yc,a.action_mapping,a.attack_info)
    meta.to_csv(out/"node_action_mapping.csv.gz",index=False)
    # Include non-recovered documented roots and unmapped official nodes explicitly.
    doc=pd.read_csv(a.attack_info)
    coverage=[]
    for _,r in doc.iterrows():
        pid=int(r["PID"]); z=meta[meta.action_root_pid.eq(pid)&meta.node_type.eq("Process")]
        o=z[z.official.eq(1)]; c=z[z.refined.gt(z.official)]
        coverage.append(dict(action_root_pid=pid,documented_tactic=r["Tactic Name"],documented_technique=r["Technique Name"],
                             action_id=z.action_id.iloc[0] if len(z) else "",
                             official_nodes=len(o),official_processes=o[["pid","ppid"]].drop_duplicates().shape[0],
                             recovered_nodes=len(c),recovered_processes=c[["pid","ppid"]].drop_duplicates().shape[0]))
    pd.DataFrame(coverage).to_csv(out/"action_coverage.csv",index=False)
    meta.groupby(["node_type","official","refined","action_basis"],dropna=False).size().rename("nodes").reset_index().to_csv(out/"action_mapping_summary.csv",index=False)
    h,pairs=hour_blocks(N,E,node_time(N,E)); meta["hour_block"]=h
    grouped=list(fixed_folds(h,yo,yc))
    tactic=[(k,tr,va,te,"tactic:"+name) for k,tr,va,te,name in tactic_folds(N,h,yo,yc)]
    folds=grouped+tactic
    rec=(yc>yo)
    bursts=set(pd.Series(h[rec]).value_counts().nlargest(2).index)
    collection=next(f for f in tactic if f[-1].lower()=="tactic:collection")
    if not bursts.issubset(set(h[collection[3]])):
        raise ValueError("Collection holdout does not include both major bursts")
    # Fixed reference population from the revised manuscript.
    expected=[(10575,26,8906),(10555,52,5128),(10719,73,20),(10719,72,28),(10718,109,22)]
    actual=[(len(te),int(yo[te].sum()),int(rec[te].sum())) for _,_,_,te,_ in grouped]
    if actual!=expected:
        raise ValueError(f"Dataset or labels differ from Table 12: {actual}")
    split_rows=[]
    comp=[]
    for k,tr,va,te,protocol in folds:
        pp,b=leakage_check(pairs,(tr,va,te),yo,yc)
        if pp or b: raise ValueError(f"Split process pair/family: {protocol} {k}: {pp}/{b}")
        if not (len(tr)+len(va)+len(te)==len(N) and len(np.unique(np.concatenate([tr,va,te])))==len(N)): raise ValueError("Invalid partition")
        for role,ids in [("train",tr),("validation",va),("test",te)]:
            d=meta.iloc[ids]
            comp.append(dict(protocol=protocol,fold=k,role=role,blocks="|".join(map(str,sorted(set(h[ids])))),
                             nodes=len(ids),official=int(yo[ids].sum()),recovered=int((yc[ids]-yo[ids]).sum()),
                             recovered_processes=d.loc[(d.refined>d.official)&d.node_type.eq("Process"),["pid","ppid"]].drop_duplicates().shape[0]))
            append_csv(pd.DataFrame({"protocol":protocol,"fold":k,"set":role,"node_idx":ids,"node_id":N.id.iloc[ids].to_numpy()}),out/"splits.csv.gz")
        # Recovered action/family overlap is diagnostic, not assumed absent.
        for unit in ["action_id","process_family"]:
            groups=[set(meta.iloc[z].loc[lambda d:(d.refined>d.official)&d[unit].ne(""),unit]) for z in (tr,va,te)]
            if protocol in ("grouped","tactic:collection") and (groups[0]&groups[2] or groups[1]&groups[2]):
                raise ValueError(f"Recovered {unit} crosses test boundary: {protocol} fold {k}")
            split_rows.append(dict(protocol=protocol,fold=k,unit=unit,train_units=len(groups[0]),validation_units=len(groups[1]),test_units=len(groups[2]),train_test_overlap=len(groups[0]&groups[2]),validation_test_overlap=len(groups[1]&groups[2])))
    pd.DataFrame(comp).to_csv(out/"fold_composition.csv",index=False)
    pd.DataFrame(split_rows).to_csv(out/"action_family_overlap.csv",index=False)
    pkgs={}
    for pkg in ["numpy","pandas","scipy","scikit-learn","gensim","xgboost"]:
        try: pkgs[pkg]=version(pkg)
        except PackageNotFoundError: pkgs[pkg]="not installed"
    manifest=dict(input_sha256={str(f):sha(f) for f in [a.corrected_csv,a.action_mapping,a.attack_info]},script_sha256=sha(__file__),
                  python=sys.version,python_hash_seed=os.getenv("PYTHONHASHSEED"),packages=pkgs,arguments=vars(a),
                  node2vec=dict(p=1,q=1,walks=10,length=30,dimension=64,window=5,workers=1,seed=0),
                  attributes=dict(features=FEAT,drop=sorted(DROP),window=120,stride=60,radius=2,max_negative=20000),
                  threshold="max validation F1 over 201 score quantiles + default; smallest tied threshold; default if validation single class",
                  fitting="full-capture transductive representations; classifier fit on training only; window eligibility reads full-window labels",
                  scope="Phase 2 only; action associations from campaign action mapping; no independent campaigns",status="prepared")
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Prepared",len(N),"nodes;",int((yc-yo).sum()),"recovered nodes",flush=True)
    if a.prepare_only: return
    hyper=[]
    for name in a.models:
        clf=classifier(name,0,a.jobs)
        hyper.append(dict(model=name,parameters=json.dumps(clf.get_params(deep=True),default=str),search_space="none (fixed)",class_weighting="none",seed="fold index",threshold_selection=manifest["threshold"],validation_metric="F1"))
    pd.DataFrame(hyper).to_csv(out/"hyperparameters.csv",index=False)
    A=None; X=None; snaps={}
    if "node2vec" in a.representations:
        A,_=adjacency(E,len(N)); X=embed(A)
    if any(r.startswith("attributes") for r in a.representations):
        F,ts=node_features(N,E)
        for variant in ["full","drop"]:
            if not any(r.startswith("attributes_"+variant) for r in a.representations): continue
            keep=[i for i,f in enumerate(FEAT) if variant=="full" or f not in DROP]
            snaps[variant]=build_snapshots(N,E,F[:,keep],ts,yo,yc)
            cen,win,S,wo,wc,nwin=snaps[variant]
            print(variant,nwin,"windows",len(cen),"snapshots",len(np.unique(cen)),"process nodes",flush=True)
    rows=[]; execution=[]; unit_rows=[]
    for rep in a.representations:
        is_attr=rep.startswith("attributes")
        if is_attr:
            _,variant,mode=rep.split("_"); cen,win,S,wo,wc,nwin=snaps[variant]
        for proto in a.protocols:
            selected=grouped if proto=="grouped" else [f for f in tactic if not is_attr or f[-1].lower()=="tactic:collection"]
            rng=np.random.default_rng(0)
            # Preserve the legacy RNG sequence across window/node runs by consuming sampling
            # for earlier window mode when both modes are not evaluated in the same loop.
            if is_attr and mode=="node":
                for ver0,y0,w0 in [("official",yo,wo),("refined",yc,wc)]:
                    lab0=(w0&(y0[cen]==1)).astype(int); elig0=lab0.astype(bool)|~w0
                    for name0 in a.models:
                        for _,tr0,va0,_,_ in selected:
                            for z in (tr0,va0):
                                neg=np.flatnonzero(np.isin(cen,z)&elig0&(lab0==0))
                                if len(neg)>20000: rng.choice(neg,20000,replace=False)
            for train,y in [("official",yo),("refined",yc)]:
                if is_attr:
                    w=wo if train=="official" else wc
                    lab=(w&(y[cen]==1)).astype(int) if mode=="window" else y[cen]
                    elig=lab.astype(bool)|~w if mode=="window" else np.ones(len(cen),bool)
                    def sample(z):
                        ids=np.flatnonzero(np.isin(cen,z)&elig); neg=ids[lab[ids]==0]
                        if len(neg)>20000: neg=rng.choice(neg,20000,replace=False)
                        return np.concatenate([ids[lab[ids]==1],neg])
                for name in a.models:
                    for k,tr,va,te,protocol in selected:
                        key=dict(representation=rep,protocol=protocol,fold=k,model=name,train_labels=train)
                        clf=classifier(name,k,a.jobs)
                        if is_attr:
                            itr,iva=sample(tr),sample(va); ite=np.flatnonzero(np.isin(cen,te))
                            xtr,xva,xte=S[itr],S[iva],S[ite]; ytr,yva=lab[itr],lab[iva]
                        else:
                            itr,iva,ite=tr,va,te; xtr,xva,xte=X[tr],X[va],X[te]; ytr,yva=y[tr],y[va]
                        if len(np.unique(ytr))<2 or len(yva)==0 or len(xte)==0:
                            execution.append(dict(**key,status="not_evaluable",train_examples=len(ytr),validation_examples=len(yva)))
                            continue
                        clf.fit(xtr,ytr)
                        sv,default=scores_of(clf,xva); threshold=best_threshold(sv,yva,default)
                        st,_=scores_of(clf,xte)
                        if is_attr:
                            node_scores=np.full(len(N),-np.inf); np.maximum.at(node_scores,cen[ite],st)
                            ids=te[np.isfinite(node_scores[te])]; scores=node_scores[ids]
                        else:
                            ids=te; scores=st
                        d=meta.iloc[ids].copy(); d["score"]=scores; d["pred"]=(scores>=threshold).astype(int)
                        for col,val in key.items(): d[col]=val
                        d["threshold"]=threshold
                        append_csv(d,out/"node_predictions.csv.gz")
                        r=metrics(d); rows.append(rates(dict(**key,threshold=threshold,eligible_test_nodes=len(te) if not is_attr else int(N.type.iloc[te].eq("Process").sum()),**r)))
                        execution.append(dict(**key,status="ok",train_examples=len(ytr),train_positive=int(ytr.sum()),validation_examples=len(yva),validation_positive=int(yva.sum()),test_examples=len(ite),threshold=threshold,validation_f1=f1_score(yva,sv>=threshold,zero_division=0)))
                        # Unit results: original and recovered recorded process pairs, and recovered families.
                        z=d[d.node_type.eq("Process")&d.refined.eq(1)].copy()
                        z["reference"]=np.where(z.official.eq(1),"official","recovered")
                        z["pair"]=z.pid.astype(int).astype(str)+":"+z.ppid.astype(int).astype(str)
                        # Collapse records to process instances; OR detection across records.
                        for unit in ["action_id","process_family","official_tactic","action_tactic"]:
                            valid=z[z[unit].ne("")]
                            for (ref,u),g in valid.groupby(["reference",unit]):
                                if unit=="process_family" and ref!="recovered": continue
                                detected=g.groupby("pair").pred.max()
                                unit_rows.append(dict(**key,unit_type=unit,unit_id=u,reference=ref,n_processes=len(detected),detected_processes=int(detected.sum()),n_nodes=len(g),detected_nodes=int(g.pred.sum())))
                        print(rep,protocol,k,train,name,"done",flush=True)
    pd.DataFrame(execution).to_csv(out/"execution_log.csv",index=False)
    R=pd.DataFrame(rows)
    if R.empty: raise RuntimeError("No evaluable run; see execution log")
    R.to_csv(out/"per_fold_results.csv",index=False)
    countcols=list(metrics(pd.DataFrame({"pred":[],"official":[],"refined":[]})))
    gr=["representation","protocol","model","train_labels"]
    pooled=R.groupby(gr)[countcols].sum().reset_index()
    P=pd.DataFrame([rates(x) for x in pooled.to_dict("records")])
    P.to_csv(out/"pooled_results.csv",index=False)
    effects=P.pivot(index=["representation","protocol","model"],columns="train_labels",values=["original_attack_recall","recovered_node_recall","agreed_f1","benign_alerts","n_test"])
    effects.columns=["_".join(c) for c in effects.columns]
    for metric in ["original_attack_recall","recovered_node_recall","agreed_f1","benign_alerts"]:
        if metric+"_official" in effects and metric+"_refined" in effects:
            effects[metric+"_delta"]=effects[metric+"_refined"]-effects[metric+"_official"]
    effects.reset_index().to_csv(out/"paired_label_effect.csv",index=False)
    # Descriptive dispersion across folds, not an independence-based confidence interval.
    cols=["original_attack_recall","recovered_node_recall","agreed_f1","benign_alerts"]
    R.groupby(gr)[cols].agg(["count","mean","std","min","max"]).to_csv(out/"fold_dispersion.csv")
    U=pd.DataFrame(unit_rows)
    if not U.empty:
        U["process_recall"]=U.detected_processes/U.n_processes
        U["node_recall"]=U.detected_nodes/U.n_nodes
        U.to_csv(out/"per_fold_unit_results.csv",index=False)
        uk=gr+["unit_type","unit_id","reference"]
        units=U.groupby(uk)[["n_processes","detected_processes","n_nodes","detected_nodes"]].sum().reset_index()
        units["process_recall"]=units.detected_processes/units.n_processes
        units["node_recall"]=units.detected_nodes/units.n_nodes
        units["any_detected"]=(units.detected_processes>0).astype(int)
        for unit,file in [("action_id","per_action_results.csv"),("process_family","per_family_results.csv")]:
            units[units.unit_type.eq(unit)].to_csv(out/file,index=False)
        units[units.unit_type.isin(["official_tactic","action_tactic"])].to_csv(out/"per_tactic_results.csv",index=False)
        # Unweighted action/family macro recall; spread is descriptive (not CI).
        u=units[units.unit_type.isin(["action_id","process_family"])]
        u.groupby(gr+["unit_type","reference"]).agg(n_units=("unit_id","size"),n_detected_units=("any_detected","sum"),macro_process_recall=("process_recall","mean"),sd_process_recall=("process_recall","std"),min_process_recall=("process_recall","min"),median_process_recall=("process_recall","median"),max_process_recall=("process_recall","max"),p05=("process_recall",lambda x:x.quantile(.05)),p95=("process_recall",lambda x:x.quantile(.95))).reset_index().to_csv(out/"unit_dispersion.csv",index=False)
        # Paired change in recall for the same evaluated action/family.
        q=u.pivot(index=["representation","protocol","model","unit_type","unit_id","reference"],columns="train_labels",values="process_recall").reset_index()
        if {"official","refined"}.issubset(q.columns):
            q["delta_refined_minus_official"]=q.refined-q.official
            q.to_csv(out/"paired_unit_effect.csv",index=False)
    # Across-model descriptive ranges used in manuscript tables.
    P.groupby(["representation","protocol","train_labels"])[cols].agg(["count","mean","min","max"]).to_csv(out/"across_model_ranges.csv")
    manifest["status"]="complete"; manifest["successful_runs"]=len(R); manifest["skipped_runs"]=sum(x["status"]!="ok" for x in execution)
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Finished:",out,flush=True)


if __name__=="__main__":
    main()
