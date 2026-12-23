#!/usr/bin/env python3
"""Reproduce Section 5.4.1 Tables 8–10 from the original Phase 2 capture.

Anchor robustness and campaign-action recovery using the separated core. 
Only tree-rule conditions are evaluated: restricted random anchors, three partial anchor
contamination fractions, and unrestricted random anchors. Action identity is
matched to attack_info.csv by PID and tactic. Recovered membership is inferred.
"""
import argparse, bisect, hashlib, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from tree_reconstruction import read_export, to_num, process_table, tree_reconstruction
from corroboration_analysis import STAGE_RE, dec, corroboration_details

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def require(ok, message):
    if not ok:
        raise ValueError(message)


class Rules:
    def __init__(self, g):
        self.recorded = set(map(int, g.pid))
        self.parents = g.groupby("pid").ppid.apply(set).to_dict()
        self.children = g.groupby("ppid").pid.apply(set).to_dict()
        self.ghosts = sorted(set(g.ppid) - self.recorded)
        self.rec = sorted(self.recorded)

    def tree(self, seeds):
        a = sorted(seeds)
        trees = {x: {x} for x in a}
        accepted = {}
        for p in self.ghosts:
            j = bisect.bisect_left(a, p) - 1
            if j < 0:
                continue
            root = a[j]
            t = trees[root]
            q = self.rec[bisect.bisect_right(self.rec, root):bisect.bisect_left(self.rec, p)]
            if not all(x in t or self.parents[x] & t for x in q):
                continue
            if not all(x in t for x in self.ghosts[bisect.bisect_right(self.ghosts, root):bisect.bisect_left(self.ghosts, p)]):
                continue
            # R1.1: commit Q only after BOTH predicates pass.
            t.update(q)
            t.add(p)
            t.update(self.children[p])
            accepted[p] = root
        return set().union(*(self.children[p] for p in accepted)) - set(seeds), accepted


def action_mapping(g, raw, gt, accepted, S, K, c2_matches):
    official = g[g.label_official.eq(1)].copy()
    roots = official[official.cmd.str.contains("base64",regex=False)].sort_values("t").copy()
    require(len(roots) == 45 and roots.pid.nunique() == 45, "Expected 45 unique official wrapper executions")
    require(roots.ppid.nunique() == 1, "Wrapper roots do not share one recorded parent identifier")
    require(roots.t.notna().all(), "Missing wrapper timestamp")
    gaps = roots.t.diff().dropna()/60
    require(gaps.between(45,75).all(), "Wrapper spacing outside documented 45–75 minute interval")
    root_pids = set(roots.pid)
    og = official.set_index("pid")
    require(og.index.is_unique, "Ambiguous official parent identity")
    gt_p = gt[gt.type.str.strip().eq("Process")].copy()
    gt_p["pid"] = to_num(gt_p.pid)
    gt_p["ppid"] = to_num(gt_p.ppid)
    gt_p["label"] = to_num(gt_p.label)
    gt_p = gt_p[gt_p.label.eq(1)].dropna(subset=["pid","ppid"])
    gt_labels = gt_p.groupby(["pid","ppid"]).sublabel.apply(lambda s: set(s.dropna())).to_dict()
    raw_labels = raw[raw.label.eq(1)].groupby(["pid","ppid"]).sublabel.apply(lambda s: set(s.dropna())).to_dict()
    byroot = {}
    for seq, row in enumerate(roots.itertuples(),1):
        pid=int(row.pid)
        labels=gt_labels.get((pid,int(row.ppid)),set())
        require(len(labels)==1 and labels==raw_labels.get((pid,int(row.ppid))), f"Root tactic mismatch {pid}")
        decoded=dec(row.cmd)
        kind=("file_search" if "file_search.sh" in decoded else
              "persistence_account" if "useradd" in decoded else
              "lazagne_related" if "LaZagne" in decoded else "wrapper_execution")
        byroot[pid]={"action_id":f"A{seq:02d}", "action_root_pid":pid, "official_tactic":next(iter(labels)),
                     "execution_kind":kind, "root_timestamp":float(row.t),
                     "wrapper_command_sha256":hashlib.sha256(row.cmd.encode()).hexdigest()}
    starts=roots.t.to_numpy()
    root_order=list(map(int,roots.pid))
    # Eq. 8 C2 evidence links candidates directly to matching labeled command.
    matches=defaultdict(set)
    for r in c2_matches:
        matches[int(r["candidate_pid"])].add(int(r["anchor_pid"]))
    rec=g[g.ppid.isin(accepted)&g.label_official.eq(0)].copy()
    require(rec.pid.is_unique and set(rec.pid)==S, "Recovered PID mapping is not one-to-one")
    rows=[]
    for r in rec.itertuples():
        pid,parent=int(r.pid),int(r.ppid)
        anchor=int(accepted[parent])
        path=[anchor]
        while path[-1] not in root_pids:
            current=path[-1]
            require(current in og.index, f"No official ancestry for {pid}")
            nxt=int(og.loc[current,"ppid"])
            require(nxt not in path and nxt in og.index, f"Cannot resolve root for {pid}")
            path.append(nxt)
        root=path[-1]
        idx=int(np.searchsorted(starts,r.t,side="right")-1)
        require(idx>=0 and root_order[idx]==root, f"Timestamp disagrees with attributed action for PID {pid}")
        info=byroot[root]
        a=og.loc[anchor]
        require(gt_labels.get((anchor,int(a.ppid)))=={info["official_tactic"]}, f"Anchor tactic mismatch {anchor}")
        exe=str(r.exe).rsplit("/",1)[-1]
        if exe=="base64":
            require(root in matches[pid], f"No command/time corroboration with wrapper root {root}")
            construct="base64_wrapper"; evidence="C2 command and time match to action root"
        elif exe=="cp":
            require(info["execution_kind"]=="file_search" and STAGE_RE.search(r.cmd),f"Unmatched file-search process {pid}")
            construct="copy_burst" if parent in (59438,64561) else "find_exec_cp"
            evidence="file_search root; staging command match (C1); attributed anchor ancestry and time"
        elif exe=="grep":
            require(info["execution_kind"]=="persistence_account" and root in matches[pid],f"Unmatched persistence process {pid}")
            construct="persistence_grep";evidence="C2 command and time match to action root"
        elif exe=="uname":
            require(info["execution_kind"]=="lazagne_related" and pid not in K,f"Unexpected uname process {pid}")
            construct="uname";evidence="attributed anchor and time only; lacks Eq. (8) corroboration"
        else:
            raise ValueError(f"Unhandled recovered executable {exe}")
        rows.append({**info,"pid":pid,"missing_parent_pid":parent,"attributed_anchor_pid":anchor,
                     "official_anchor_path":"->".join(map(str,path)), "process_timestamp":float(r.t),
                     "construct":construct,"in_K":int(pid in K),"evidence":evidence})
    mapping=pd.DataFrame(rows).sort_values(["action_id","pid"])
    require(mapping.action_id.nunique()==45 and len(mapping)==len(S),"Mapping incomplete")
    actions=(mapping.groupby(["action_id","action_root_pid","official_tactic","execution_kind","root_timestamp"],sort=True)
             .agg(reference_count=("pid","size"),corroborated_count=("in_K","sum"),
                  missing_parent_pids=("missing_parent_pid",lambda v:"|".join(map(str,sorted(set(v))))))
             .reset_index())
    return mapping,actions,gaps


def verify_attack_info(actions, mapping, g, path):
    """Match recovered-action root identity exactly by PID, not by metadata time."""
    meta = pd.read_csv(path, dtype=str)
    needed = {"PID", "Tactic Name", "Technique Name", "Time of Attack"}
    require(needed <= set(meta), "Attack Information columns missing")
    meta["PID"] = pd.to_numeric(meta["PID"], errors="raise")
    require(meta.PID.notna().all() and (meta.PID % 1 == 0).all(), "Invalid action PID")
    meta["PID"] = meta.PID.astype(int)
    require(meta.PID.is_unique, "Duplicate PID in Attack Information")
    require(meta[["Tactic Name","Technique Name"]].notna().all().all(), "Missing action description")
    meta["attack_info_timestamp"] = pd.to_numeric(meta["Time of Attack"], errors="raise")
    meta = meta.rename(columns={"PID":"action_root_pid","Tactic Name":"documented_tactic",
                                "Technique Name":"documented_technique"})
    def norm_tactic(v):
        n = re.sub(r"[^a-z]", "", str(v).lower())
        return {"candc":"commandandcontrol"}.get(n,n)
    fields = ["action_root_pid","documented_tactic","documented_technique","attack_info_timestamp"]
    matched = actions.merge(meta[fields], on="action_root_pid", how="left", validate="one_to_one", indicator=True)
    require(matched._merge.eq("both").all(), "At least one inferred root not present in Attack Information")
    require(matched.official_tactic.map(norm_tactic).eq(matched.documented_tactic.map(norm_tactic)).all(),
            "Documented and original tactic disagree")
    matched = matched.drop(columns="_merge")
    matched["root_minus_attack_info_seconds"] = matched.root_timestamp - matched.attack_info_timestamp
    matched["identity_evidence"] = "exact PID and normalized tactic match"
    mapping = mapping.merge(matched[fields+["root_minus_attack_info_seconds","identity_evidence"]],
                            on="action_root_pid", validate="many_to_one")
    coverage = meta[fields].merge(matched[["action_root_pid","action_id","reference_count","corroborated_count",
                                         "root_timestamp","root_minus_attack_info_seconds"]],
                                  on="action_root_pid", how="left",validate="one_to_one")
    coverage["has_recovered_reference_group"] = coverage.action_id.notna()
    coverage["recorded_pid"] = coverage.action_root_pid.isin(set(g.pid))
    coverage["official_anchor"] = coverage.action_root_pid.isin(set(g.loc[g.label_official.eq(1),"pid"]))
    coverage[["reference_count","corroborated_count"]] = coverage[["reference_count","corroborated_count"]].fillna(0).astype(int)
    coverage["evaluation_status"] = np.where(coverage.has_recovered_reference_group,
                          "evaluated","no recovered reference group; recovery rate undefined")
    require(len(meta)==58 and len(matched)==45 and
            coverage.loc[~coverage.has_recovered_reference_group,"documented_tactic"].str.lower().eq("cleanup").all(),
            "Unexpected attack-info coverage; review mapping")
    # Metadata time is retained for audit ONLY. Never alter PID joins or
    # provenance-based execution intervals to force timestamp alignment.
    return mapping,matched,coverage


def verify_core(g, seeds, promoted, accepted):
    """Check optimized tree against canonical Algorithm 1 (exact sets, not counts)."""
    h = g.copy()
    h["label_official"] = h.pid.isin(seeds).astype(int)
    ref, _, _, _ = tree_reconstruction(h)
    ref_promoted = set(h.loc[h.ppid.isin(ref) & h.label_official.eq(0), "pid"])
    require(ref == accepted and ref_promoted == promoted, "Optimized implementation differs from Algorithm 1")


def run(args):
    raw,g,_=process_table(read_export(args.provenance_csv))
    gt=read_export(args.ground_truth_csv)
    rules=Rules(g)
    A=set(g.loc[g.label_official.eq(1),"pid"])
    official_promoted, accepted=rules.tree(A)
    verify_core(g, A, official_promoted, accepted)
    S=set(g.loc[g.ppid.isin(accepted)&g.label_official.eq(0),"pid"])
    c1,c2,matches=corroboration_details(g,collect_matches=True)
    K=set(g.loc[c1.index[c1|c2],"pid"])
    require(official_promoted==S and K<=S,"Baseline mismatch: K must be inside S")
    require((len(g),len(rules.recorded),len(A),len(S),len(K),len(accepted))==(12444,12443,110,7052,7051,51),
            "Dataset does not match validated Phase 2 reference population")
    restricted=np.array(sorted(rules.recorded-A-S))
    unrestricted=np.array(sorted(rules.recorded-A))
    official=np.array(sorted(A))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    mapping,actions,gaps=action_mapping(g,raw,gt,accepted,S,K,matches)
    mapping,actions,coverage=verify_attack_info(actions,mapping,g,args.attack_info_csv)
    coverage.to_csv(out/"attack_info_coverage.csv",index=False)
    mapping.to_csv(out/"campaign_action_mapping.csv",index=False)
    actions.to_csv(out/"campaign_action_reference.csv",index=False)
    groups={i:set(v.pid) for i,v in mapping.groupby("action_id")}
    k_groups={i:pids&K for i,pids in groups.items()}
    draws=[];adraws=[]
    def log(exp,i,p,n_replaced=None,seed_set=None):
        draws.append(dict(experiment=exp,draw=i,total_promotions=len(p),K_overlap=len(p&K),
                          official_anchor_overlap=len(p&A),recovered_overlap=len(p&S),
                          outside_K_and_A=len(p-(K|A)),outside_S_and_A=len(p-(S|A))))
        # All 45 groups are fixed; include zero outcomes, do not drop failed actions.
        for aid,pids in groups.items():
            n=len(pids); nr=len(p&pids); nk=len(k_groups[aid]); kr=len(p&k_groups[aid])
            adraws.append(dict(experiment=exp,draw=i,action_id=aid,reference_count=n,
                               recovered_count=nr,recovery_pct=nr/n*100,
                               corroborated_count=nk,corroborated_recovered=kr,
                               corroborated_recovery_pct=kr/nk*100 if nk else float("nan"),
                               reference_members_selected_as_seeds=len(pids&seed_set) if seed_set is not None else 0))
        assert sum(len(p&x) for x in groups.values())==len(p&S)
    rng=np.random.default_rng(args.seed)
    for i in range(1,args.draws+1):
        seeds=set(rng.choice(restricted,size=len(A),replace=False))
        p, accepted_draw = rules.tree(seeds)
        if i in (1, args.draws): verify_core(g, seeds, p, accepted_draw)
        log("tree",i,p,seed_set=seeds)
    print("Restricted random anchors complete", flush=True)
    for f in (.05,.10,.20):
        rng=np.random.default_rng(args.seed)
        n=round(len(A)*f)
        print(f"Running {f:.0%} replacement ({n} anchors)", flush=True)
        for i in range(1,args.draws+1):
            kept=set(rng.choice(official,size=len(A)-n,replace=False))
            fake=set(rng.choice(restricted,size=n,replace=False))
            seeds = kept | fake
            p, accepted_draw = rules.tree(seeds)
            if i in (1, args.draws): verify_core(g, seeds, p, accepted_draw)
            log(f"{f:.2f}",i,p,n,seeds)
    rng=np.random.default_rng(args.seed)
    for i in range(1,args.draws+1):
        seeds=set(rng.choice(unrestricted,size=len(A),replace=False))
        p, accepted_draw = rules.tree(seeds)
        if i in (1, args.draws): verify_core(g, seeds, p, accepted_draw)
        log("unrestricted",i,p,seed_set=seeds)
    print("Completed all tree-rule draws", flush=True)
    d=pd.DataFrame(draws);ad=pd.DataFrame(adraws)
    d.to_csv(out/"anchor_draws.csv",index=False)
    ad.to_csv(out/"action_draws.csv",index=False)
    def p5(v):return v.quantile(.05)
    def p95(v):return v.quantile(.95)
    totals=d.groupby("experiment",sort=False).agg(draws=("draw","size"),draws_with_K=("K_overlap",lambda v:(v>0).sum()),
                draws_with_A=("official_anchor_overlap",lambda v:(v>0).sum()),
                mean_promotions=("total_promotions","mean"),p95_promotions=("total_promotions",p95),
                mean_K=("K_overlap","mean"),p5_K=("K_overlap",p5),p95_K=("K_overlap",p95),
                mean_additional=("outside_S_and_A","mean"),p5_additional=("outside_S_and_A",p5),p95_additional=("outside_S_and_A",p95)).reset_index()
    totals.to_csv(out/"anchor_summary.csv",index=False)
    summ=ad.groupby(["experiment","action_id"],sort=False).agg(draws=("draw","size"),
                mean_recovered=("recovered_count","mean"),mean_recovery_pct=("recovery_pct","mean"),
                p5_recovery_pct=("recovery_pct",p5),p95_recovery_pct=("recovery_pct",p95),
                min_recovery_pct=("recovery_pct","min"),max_recovery_pct=("recovery_pct","max"),
                full_recovery_draws=("recovery_pct",lambda v:(v==100).sum()),
                zero_recovery_draws=("recovery_pct",lambda v:(v==0).sum()),
                mean_corroborated_recovery_pct=("corroborated_recovery_pct","mean"),
                p5_corroborated_recovery_pct=("corroborated_recovery_pct",p5),
                p95_corroborated_recovery_pct=("corroborated_recovery_pct",p95)).reset_index()
    summ=summ.merge(actions,on="action_id",validate="many_to_one")
    summ.to_csv(out/"action_summary.csv",index=False)
    mixed=summ[summ.experiment.isin(["0.05","0.10","0.20"])]
    mixed.to_csv(out/"contamination_action_summary.csv",index=False)
    perdraw=ad.groupby(["experiment","draw"],sort=False).agg(macro_action_recovery_pct=("recovery_pct","mean"),
                  fully_recovered_actions=("recovery_pct",lambda v:(v==100).sum()),
                  zero_recovered_actions=("recovery_pct",lambda v:(v==0).sum())).reset_index()
    perdraw.to_csv(out/"macro_action_draws.csv",index=False)
    macro=perdraw.groupby("experiment",sort=False).agg(mean_macro_action_recovery_pct=("macro_action_recovery_pct","mean"),
         p5_macro_action_recovery_pct=("macro_action_recovery_pct",p5),p95_macro_action_recovery_pct=("macro_action_recovery_pct",p95),
         mean_fully_recovered_actions=("fully_recovered_actions","mean"),mean_zero_recovered_actions=("zero_recovered_actions","mean")).reset_index()
    macro.to_csv(out/"macro_action_summary.csv",index=False)
    manifest={"attack_info_sha256":sha256_file(args.attack_info_csv),"attack_info_entries":len(coverage),
              "documented_action_matches":int(coverage.has_recovered_reference_group.sum()),
              "documented_techniques":int(actions.documented_technique.nunique()),
              "unmatched_cleanup_entries":int((~coverage.has_recovered_reference_group).sum()),
              "provenance_sha256":sha256_file(args.provenance_csv),"ground_truth_sha256":sha256_file(args.ground_truth_csv),
              "script_sha256":sha256_file(__file__),"seed":args.seed,"draws":args.draws,"recorded_pids":len(rules.recorded),"A":len(A),"S":len(S),"K":len(K),"restricted":len(restricted),"unrestricted":len(unrestricted),"actions":len(groups),
              "root_spacing_minutes":{"min":float(gaps.min()),"max":float(gaps.max())},
              "mapping":"45 roots matched to documented action by exact PID and normalized tactic; recovered membership inferred; metadata timestamp not used for matching; fixed before draws",
              "versions":{"python":sys.version,"pandas":pd.__version__,"numpy":np.__version__}}
    manifest["core_tree_sha256"] = sha256_file(Path(sys.modules["tree_reconstruction"].__file__).resolve())
    manifest["core_corroboration_sha256"] = sha256_file(Path(sys.modules["corroboration_analysis"].__file__).resolve())
    manifest["core_checks"] = "official anchors and first/last draw per condition; exact accepted-parent map and promoted PID set"
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    write_paper_tables(out, totals, mixed, macro, len(K), len(restricted), len(unrestricted))
    print(json.dumps(manifest,indent=2))
    print(totals.to_string(index=False))
    print(macro.to_string(index=False))
    print(mixed[mixed.reference_count.gt(1)][["experiment","action_id","action_root_pid","reference_count","mean_recovered","mean_recovery_pct","p5_recovery_pct","p95_recovery_pct"]].to_string(index=False))



def write_paper_tables(out, totals, mixed, macro, nk, nr, nu):
    fractions = ["0.05", "0.10", "0.20"]
    t = totals.set_index("experiment").loc[fractions]
    m = macro.set_index("experiment").loc[fractions]
    def fmt(v): return f"{v:.2f}"
    def row(label, values): return "| " + " | ".join([label, *map(str, values)]) + " |"
    lines = ["## Table 8", "| Metric | 5% | 10% | 20% |", "|---|---:|---:|---:|"]
    lines += [row("Replaced anchors", [6,11,22]), row("Mean recovered members of K (%)", [fmt(100*v/nk) for v in t.mean_K]),
              row("Recovered members of K (5th–95th percentile)", [f"{r.p5_K:,.0f}–{r.p95_K:,.0f}" for r in t.itertuples()]),
              row("Mean additional promotions", [fmt(v) for v in t.mean_additional]),
              row("Additional promotions (5th–95th percentile)", [f"{r.p5_additional:.0f}–{r.p95_additional:.0f}" for r in t.itertuples()])]
    lines += ["", "## Table 9", "| Campaign action | 5% | 10% | 20% |", "|---|---:|---:|---:|"]
    roots = {59405:"Advanced file search and stager (PID 59405)",64528:"Advanced file search and stager (PID 64528)",123479:"Create a new user in Linux (PID 123479)",138106:"Dump credentials from Firefox browser (PID 138106)"}
    for pid, title in roots.items():
        ss = mixed[mixed.action_root_pid.eq(pid)].set_index("experiment").loc[fractions]
        lines.append(row(title,[fmt(v)+"%" for v in ss.mean_recovery_pct]))
    other = mixed[~mixed.action_root_pid.isin(roots)].groupby("experiment").mean_recovery_pct.mean().loc[fractions]
    lines += [row("Other 41 action instances (mean)",[fmt(v)+"%" for v in other]),row("Macro action recovery (45 actions)",[fmt(v)+"%" for v in m.mean_macro_action_recovery_pct]),row("5th–95th percentile of macro recovery",[f"{r.p5_macro_action_recovery_pct:.2f}–{r.p95_macro_action_recovery_pct:.2f}%" for r in m.itertuples()])]
    tt = totals.set_index("experiment").loc[["tree","unrestricted"]]
    lines += ["", "## Table 10", "| Metric | Restricted | Unrestricted |", "|---|---:|---:|", row("Candidate PIDs",[f"{nr:,}",f"{nu:,}"]),row("Mean promotions",[fmt(v) for v in tt.mean_promotions]),row("95th percentile of promotions",[fmt(v) for v in tt.p95_promotions]),row("Draws with K overlap",[int(v) for v in tt.draws_with_K]),row("Draws with official-anchor overlap",[int(v) for v in tt.draws_with_A])]
    (out/"tables_8_10.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provenance_csv")
    parser.add_argument("ground_truth_csv")
    parser.add_argument("attack_info_csv")
    parser.add_argument("--output","--out",default="results/anchor_contamination")
    parser.add_argument("--draws",type=int,default=1000)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    require(args.draws>0,"draws must be positive")
    run(args)
