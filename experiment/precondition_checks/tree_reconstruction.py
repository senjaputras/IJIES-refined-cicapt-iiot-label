"""Tree reconstruction and corroboration functions from the project.
No precomputed results are used.
"""
import base64, bisect, re, sys
import numpy as np
import pandas as pd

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


