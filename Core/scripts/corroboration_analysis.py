#!/usr/bin/env python3
"""Section 5.2 (R1.2/R2.6): command-line corroboration of recovered labels.
Consumes Algorithm 1 output without changing labels or reconstruction decisions.
"""
import argparse, base64, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
from tree_reconstruction import read_export, process_table

# Staging directories D (paper Section 5.2, criterion C1)
STAGE_RE = re.compile(r"(?:/home/erfan/staged|(?<![\w/])staged(?:/|\s|$)|/tmp/\.s(?:/|\s|$))")
# base64 payload in Caldera's wrapper: eval "$(echo <payload> | base64 --decode)"
B64_RE = re.compile(r"""echo\s+["']?([A-Za-z0-9+/=]{8,})["']?\s*\|\s*base64""")
C2_WINDOW_S = 2.0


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


def corroboration_details(g, window_s=C2_WINDOW_S, collect_matches=False):
    """Eq. 8: same matching as original; also expose C1/C2 flags and evidence."""
    cand = g[g.label_official == 0]
    c1 = cand.cmd.str.contains(STAGE_RE, regex=True)
    labeled = g[(g.label_official == 1) & g.cmd.str.contains("base64", regex=False)]
    c2 = pd.Series(False, index=cand.index)
    has_t = cand.t.notna()
    cn = cand.cmd.map(norm)
    matches = []
    for _, u in labeled.iterrows():
        if pd.isna(u.t):
            continue
        d = dec(u.cmd)
        w = has_t & (cand.t - u.t >= 0) & (cand.t - u.t <= window_s) & (cn != "")
        idx = cand.index[w]
        if len(idx):
            hit = cn.loc[idx].map(lambda c: c in d)
            c2.loc[idx] |= hit
            if collect_matches:
                for i in hit.index[hit]:
                    v = cand.loc[i]
                    matches.append({
                        "candidate_pid": int(v.pid), "candidate_ppid": int(v.ppid),
                        "anchor_pid": int(u.pid), "anchor_ppid": int(u.ppid),
                        "candidate_t": v.t, "anchor_t": u.t,
                        "delta_s": v.t - u.t,
                        "candidate_cmd_normalized": cn.loc[i],
                        "anchor_cmd": u.cmd, "anchor_cmd_decoded_normalized": d,
                    })
    return c1, c2, matches


def corroboration_set(g):
    """Original return signature retained for other scripts."""
    c1, c2, _ = corroboration_details(g)
    return set(c1.index[c1 | c2]), int(c1.sum()), int(c2.sum())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_corroboration_report(g, pr, accepted, Gamma, input_path, out):
    """R1.2 reporting only. Never changes labels or reconstruction decisions."""
    c1, c2, matches = corroboration_details(g, collect_matches=True)
    eligible = g.label_official.eq(0)
    r = g[["pid", "ppid", "exe", "cmd", "t", "n_records",
           "label_official", "label_corrected", "in_K"]].copy()
    r["eligible_for_K"] = eligible
    r["parent_status"] = np.select(
        [g.ppid.isin(accepted), g.ppid.isin(Gamma)],
        ["accepted_unrecorded", "rejected_unrecorded"], default="recorded")
    r["C1"] = c1.reindex(g.index, fill_value=False)
    r["C2"] = c2.reindex(g.index, fill_value=False)
    r["C1_matched_text"] = [
        (m.group(0) if (m := STAGE_RE.search(cmd)) else "")
        if flag else "" for cmd, flag in zip(r.cmd, r.C1)
    ]
    r["recovered"] = eligible & g.label_corrected.eq(1)
    if "id" in pr.columns:
        ids = pr.groupby(["pid", "ppid"]).id.agg(
            lambda s: json.dumps([str(x) for x in s.dropna()]))
        r["record_ids"] = [ids.loc[(pid, ppid)] for pid, ppid in zip(r.pid, r.ppid)]
    assert r.in_K.equals(r.C1 | r.C2), "Mismatch with original K"

    sensitivity = []
    base = set(r.index[r.in_K])
    for w in (1.0, 2.0, 5.0):
        x, y, _ = corroboration_details(g, w)
        k = set(x.index[x | y])
        r[f"C2_{int(w)}s"] = y.reindex(g.index, fill_value=False)
        r[f"K_{int(w)}s"] = (x | y).reindex(g.index, fill_value=False)
        sensitivity.append({
            "window_s": w, "C1": int(x.sum()), "C2": int(y.sum()),
            "C1_and_C2": int((x & y).sum()), "K": len(k),
            "same_membership_as_2s": k == base, "added_vs_2s": len(k - base),
            "removed_vs_2s": len(base - k)
        })
    r.to_csv(os.path.join(out, "corroboration_results.csv"), index=False)
    match_columns = ["candidate_pid", "candidate_ppid", "anchor_pid", "anchor_ppid",
                     "candidate_t", "anchor_t", "delta_s", "candidate_cmd_normalized",
                     "anchor_cmd", "anchor_cmd_decoded_normalized"]
    pd.DataFrame(matches, columns=match_columns).to_csv(
        os.path.join(out, "corroboration_c2_matches.csv"), index=False)
    pd.DataFrame(sensitivity).to_csv(
        os.path.join(out, "corroboration_sensitivity.csv"), index=False)

    grouped = []
    for name, mask in [
        ("accepted_unrecorded", eligible & r.parent_status.eq("accepted_unrecorded")),
        ("rejected_unrecorded", eligible & r.parent_status.eq("rejected_unrecorded")),
        ("other_officially_benign", eligible & r.parent_status.eq("recorded")),
        ("all_officially_benign", eligible),
    ]:
        z = r.loc[mask]
        grouped.append({"group": name, "processes": len(z), "C1": int(z.C1.sum()),
                        "C2": int(z.C2.sum()), "in_K": int(z.in_K.sum()),
                        "outside_K": int((~z.in_K).sum())})
    pd.DataFrame(grouped).to_csv(os.path.join(out, "corroboration_groups.csv"), index=False)

    units = r.exe.str.rsplit("/", n=1).str[-1]
    kept = eligible & ~r.recovered
    utilities = []
    for exe in sorted(set(units[r.recovered])):
        z = r.loc[kept & units.eq(exe)]
        utilities.append({"executable": exe, "non_recovered_officially_benign": len(z),
                          "C1": int(z.C1.sum()), "C2": int(z.C2.sum()),
                          "in_K": int(z.in_K.sum()), "outside_K": int((~z.in_K).sum())})
    pd.DataFrame(utilities, columns=["executable", "non_recovered_officially_benign",
                                     "C1", "C2", "in_K", "outside_K"]).to_csv(
        os.path.join(out, "corroboration_utility_counts.csv"), index=False)

    anchors = g[g.label_official == 1]
    recovered = int(r.recovered.sum())
    k_count = int(r.in_K.sum())
    overlap = int((r.recovered & r.in_K).sum())
    summary = {
        "process_records": int(len(pr)), "unique_pid_ppid": len(g),
        "official_anchor_pids": int(anchors.pid.nunique()),
        "official_anchor_process_pairs": len(anchors),
        "anchor_pairs_empty_command": int(anchors.cmd.eq("").sum()),
        "anchor_pairs_containing_base64": int(anchors.cmd.str.contains("base64", regex=False).sum()),
        "officially_benign_pairs": int(eligible.sum()),
        "recovered_processes": recovered,
        "recovered_process_records": int(r.loc[r.recovered, "n_records"].sum()),
        "C1": int(r.C1.sum()), "C2": int(r.C2.sum()),
        "C1_and_C2": int((r.C1 & r.C2).sum()),
        "K": k_count, "recovered_in_K": overlap,
        "recovered_outside_K": recovered - overlap, "K_outside_recovered": k_count - overlap,
        "CS_percent": 100 * overlap / recovered if recovered else None,
        "CR_percent": 100 * overlap / k_count if k_count else None,
        "non_recovered_officially_benign": int(kept.sum()),
        "same_utility_non_recovered": sum(u["non_recovered_officially_benign"] for u in utilities),
        "same_utility_non_recovered_in_K": sum(u["in_K"] for u in utilities),
    }
    pd.DataFrame(summary.items(), columns=["metric", "value"]).to_csv(
        os.path.join(out, "corroboration_summary.csv"), index=False)
    manifest = {
        "input_filename": os.path.basename(input_path), "input_sha256": sha256_file(input_path),
        "script_sha256": sha256_file(__file__), "python": sys.version.split()[0],
        "pandas": pd.__version__, "numpy": np.__version__, "unit": "unique (PID, PPID)",
        "stage_regex": STAGE_RE.pattern, "base64_regex": B64_RE.pattern,
        "c2_default_window_seconds": C2_WINDOW_S, "sensitivity_windows_seconds": [1, 2, 5],
        "command_selection": "longest command line; first in input order on ties",
        "timestamp_selection": "minimum per pair after seen time with start time fallback per record",
        "official_label_selection": "maximum binary label per pair",
        "reconstruction_rule": "Eq. 5 tests fixed pre-candidate tree; Eq. 6 inserts Q, p and direct children only after acceptance; Eq. 7 preserves official labels and promotes children of accepted missing parents.",
        "c2_anchor_filter": "official label 1 and literal case-sensitive base64 substring",
        "record_id_field_available": "id" in pr.columns,
        "note": "K is campaign corroboration, not independent ground truth; never used by Algorithm 1."
    }
    with open(os.path.join(out, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("\n== R1.2 reproducibility report ==")
    for metric, value in summary.items():
        print(f"  {metric}: {value}")
    print(pd.DataFrame(sensitivity).to_string(index=False))




def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="original provenance export")
    ap.add_argument("--reconstruction-dir", required=True)
    ap.add_argument("--out", default="results/corroboration")
    args = ap.parse_args()
    pr, g, _ = process_table(read_export(args.csv))
    labels = pd.read_csv(os.path.join(args.reconstruction_dir, "process_labels.csv"))
    keys = ["pid", "ppid"]
    cols = keys + ["label_official", "label_corrected"]
    g = g.merge(labels[cols], on=keys, how="outer", validate="one_to_one",
                suffixes=("", "_saved"), indicator=True)
    if not g["_merge"].eq("both").all() or not g.label_official.eq(g.label_official_saved).all():
        raise ValueError("Reconstruction labels do not match original dataset")
    g = g.drop(columns=["_merge", "label_official_saved"]).sort_values(keys).reset_index(drop=True)
    D = pd.read_csv(os.path.join(args.reconstruction_dir, "ghost_decisions.csv"))
    Gamma = sorted(set(g.ppid) - set(g.pid))
    if D.ghost_pid.duplicated().any() or set(D.ghost_pid) != set(Gamma):
        raise ValueError("Missing-parent ledger does not match dataset")
    if not D.accepted.isin([True, False]).all():
        raise ValueError("Invalid accepted flag")
    acc = D[D.accepted]
    accepted = dict(zip(acc.ghost_pid.astype(int), acc.anchor.astype(int)))
    expected = (g.label_official.eq(1) | g.ppid.isin(accepted)).astype(int)
    if not g.label_corrected.eq(expected).all():
        raise ValueError("Saved labels do not match accepted-parent ledger")
    K, _, _ = corroboration_set(g)
    g["in_K"] = g.index.isin(K)
    os.makedirs(args.out, exist_ok=True)
    write_corroboration_report(g, pr, accepted, Gamma, args.csv, args.out)


if __name__ == "__main__":
    main()
