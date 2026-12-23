#!/usr/bin/env python3
"""Evaluate archived predictions against a reference label set.

Record-level confusion matrices and metrics, PID/tactic-group recall,
and residual false-positive counts. No training or inference is performed.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd


def load_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def print_confusion_and_metrics(tp: int, fp: int, tn: int, fn: int, label: str) -> None:
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision == precision and recall == recall and (precision + recall) > 0) else float("nan"))
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) else float("nan")

    def pct(value: float) -> str:
        return "N/A" if value != value else f"{value:.4%}"

    print(f"\n{label}")
    print(f"  Records: {total}")
    print(f"  TP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}")
    print(f"  Accuracy: {pct(accuracy)} | Precision: {pct(precision)} | Recall (TPR): {pct(recall)}")
    print(f"  F1: {pct(f1)} | Specificity (TNR): {pct(specificity)}")
    print(f"  FPR: {pct(fpr)} | FNR: {pct(fnr)}")


def main():
    p = argparse.ArgumentParser(description="Evaluate archived detector predictions.")
    p.add_argument("--ground-truth", default="ground_truth_phase2.csv",
                   help="Reference attack-label CSV.")
    p.add_argument("--phase2-alerts", required=True, help="Phase 2 prediction JSONL.")
    p.add_argument("--phase1-alerts", default=None, help="Optional Phase 1 negative-control JSONL.")
    p.add_argument("--source", default="Phase2_Provenance.csv",
                   help="Legacy option; retained for command compatibility.")
    a = p.parse_args()

    gt = pd.read_csv(a.ground_truth, low_memory=False)
    gt["id"] = gt["id"].astype(str)
    gt_ids = set(gt.loc[gt["id"].notna(), "id"].astype(str))

    p2 = load_jsonl(a.phase2_alerts)
    p2["node_id"] = p2["node_id"].astype(str)

    print("RECORD-LEVEL EVALUATION")
    print(f"Reference: {a.ground_truth}")

    p2["is_attack_gt"] = p2["node_id"].isin(gt_ids)
    tp2 = int((p2["alert"] & p2["is_attack_gt"]).sum())
    fp2 = int((p2["alert"] & ~p2["is_attack_gt"]).sum())
    fn2 = int((~p2["alert"] & p2["is_attack_gt"]).sum())
    tn2 = int((~p2["alert"] & ~p2["is_attack_gt"]).sum())
    print_confusion_and_metrics(tp2, fp2, tn2, fn2, "Phase 2")

    if a.phase1_alerts:
        p1 = load_jsonl(a.phase1_alerts)
        # Phase 1 is the negative control.
        tp1 = 0
        fp1 = int(p1["alert"].sum())
        fn1 = 0
        tn1 = int((~p1["alert"]).sum())
        print_confusion_and_metrics(tp1, fp1, tn1, fn1, "Phase 1 (negative control)")

        tp_c, fp_c, tn_c, fn_c = tp2 + tp1, fp2 + fp1, tn2 + tn1, fn2 + fn1
        print_confusion_and_metrics(tp_c, fp_c, tn_c, fn_c,
                                    "Combined Phase 1 + Phase 2")
    else:
        print("\nPhase 1 negative control not supplied.")

    print("\nPID/TACTIC-GROUP EVALUATION")

    gt["pid"] = pd.to_numeric(gt["pid"], errors="coerce")
    alerted_ids = set(p2[p2["alert"]]["node_id"])
    scored_ids = set(p2["node_id"])

    # After — use sublabel_corrected when available
    sublabel_col = "sublabel_corrected" if "sublabel_corrected" in gt.columns else "sublabel"
    events = gt.groupby(["pid", sublabel_col]).agg(ids=("id", lambda s: set(s))).reset_index()
    events["any_scored"] = events["ids"].apply(lambda ids: len(ids & scored_ids) > 0)
    events["any_alert"] = events["ids"].apply(lambda ids: len(ids & alerted_ids) > 0)

    n_total = len(events)
    n_alert = int(events["any_alert"].sum())
    print(f"Reference groups: {n_total}")
    print(f"Groups scored: {int(events['any_scored'].sum())} "
          f"({100*events['any_scored'].sum()/n_total:.1f}%)")
    print(f"Groups alerted: {n_alert} | Recall: {100*n_alert/n_total:.1f}%")

    print("\nRecall by tactic:")
    for tactic, grp in events.groupby(sublabel_col):
        n, n_a = len(grp), int(grp["any_alert"].sum())
        print(f"  {tactic:<18} {n_a:>4} / {n:<4}  recall={100*n_a/n:.1f}%")

    # Unique alerted node IDs absent from the reference labels.
    fp_ids_unique = alerted_ids - gt_ids
    fp_records_total = int((p2["alert"] & ~p2["is_attack_gt"]).sum())
    print("\nRESIDUAL FALSE POSITIVES (Phase 2)")
    print(f"Unique node IDs: {len(fp_ids_unique)}")
    print(f"Inference records: {fp_records_total}")
    if fp_ids_unique:
        print(f"Records per unique node: {fp_records_total/len(fp_ids_unique):.2f}")


if __name__ == "__main__":
    main()
