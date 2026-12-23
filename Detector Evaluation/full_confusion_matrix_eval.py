#!/usr/bin/env python3
"""
full_confusion_matrix_eval.py — evaluasi lengkap DUA granularitas:

  BAGIAN 1: RECORD-LEVEL (setiap window x kandidat yang diskor = 1 baris)
      -> confusion matrix penuh: TP, FP, TN, FN
      -> accuracy, precision, recall, F1, specificity (TNR), FPR, FNR
      Ini mengukur performa KLASIFIKASI MENTAH model, per keputusan.
      RAWAN duplikasi: satu proses attacker yang sama bisa discoring
      berkali-kali lintas window yang tumpang tindih (stride 60s < window
      120s), begitu juga false alarm pada proses benign yang sama.

  BAGIAN 2: EVENT-LEVEL (dikelompokkan per pid+taktik dari ground truth)
      -> recall per taktik + recall keseluruhan
      -> jumlah ENTITAS UNIK (bukan record) yang alarm palsu, untuk
         menunjukkan seberapa besar duplikasi record-level "melebih-lebihkan"
         jumlah false alarm operasional.
      Ini mengukur KEMAMPUAN DETEKSI per tindakan attacker nyata --
      granularitas yang relevan untuk klaim "berapa banyak serangan yang
      berhasil ditangkap", bukan "berapa akurat setiap keputusan".

  BAGIAN 3: ANCESTRY (opsional, sampel proses tak berlabel yang alert)

KAPAN PAKAI YANG MANA (jawaban langsung untuk laporan/tesis):
  - Klaim "model mendeteksi X% serangan yang ada" -> pakai EVENT-LEVEL.
  - Klaim "seberapa reliable/presisi setiap keputusan model, berapa beban
    false-alarm operasional ke SOAR" -> pakai RECORD-LEVEL.
  - JANGAN pernah melaporkan HANYA salah satu. Model dengan alert-rate
    ekstrem (lihat kasus v1: 49% alert rate) bisa punya event-level recall
    tinggi PADAHAL record-level precision/FPR sangat buruk -- record-level
    yang mengungkap ini, event-level akan menyembunyikannya.

Jalankan:
    python3 full_confusion_matrix_eval.py \
        --ground-truth ground_truth_phase2.csv \
        --phase2-alerts inference_alerts_v1_full.jsonl \
        --phase1-alerts inference_alerts_v1_phase1.jsonl \
        --source Phase2_Provenance.csv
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

    print(f"\n--- {label} ---")
    print(f"  Confusion Matrix:")
    print(f"                  Predicted Alert   Predicted Tidak-Alert")
    print(f"  Actual Attack        TP={tp:<10}      FN={fn:<10}")
    print(f"  Actual Benign        FP={fp:<10}      TN={tn:<10}")
    print(f"\n  Total record  : {total}")
    print(f"  Accuracy      : {accuracy:.4%}")
    print(f"  Precision     : {precision:.4%}")
    print(f"  Recall (TPR)  : {recall:.4%}")
    print(f"  F1-score      : {f1:.4%}")
    print(f"  Specificity   : {specificity:.4%}  (TNR -- proporsi benign yang benar tidak dialert)")
    print(f"  FPR           : {fpr:.4%}  (proporsi benign yang SALAH dialert)")
    print(f"  FNR           : {fnr:.4%}  (proporsi attacker yang TERLEWAT)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ground-truth", default="ground_truth_phase2.csv")
    p.add_argument("--phase2-alerts", required=True, help="alerts.jsonl dari scan Phase2 (mengandung serangan)")
    p.add_argument("--phase1-alerts", default=None,
                   help="opsional: alerts.jsonl dari scan Phase1 (kontrol negatif murni). "
                        "SANGAT disarankan -- tanpa ini, FPR/specificity hanya dihitung dari "
                        "populasi Phase2 saja (kurang representatif untuk klaim FPR umum).")
    p.add_argument("--source", default="Phase2_Provenance.csv",
                   help="untuk Bagian 3 (ancestry), boleh dikosongkan jika tidak perlu")
    a = p.parse_args()

    gt = pd.read_csv(a.ground_truth, low_memory=False)
    gt["id"] = gt["id"].astype(str)
    gt_ids = set(gt.loc[gt["id"].notna(), "id"].astype(str))

    p2 = load_jsonl(a.phase2_alerts)
    p2["node_id"] = p2["node_id"].astype(str)

    print("=" * 95)
    print("BAGIAN 1: RECORD-LEVEL (setiap window x kandidat = 1 keputusan)")
    print("=" * 95)

    p2["is_attack_gt"] = p2["node_id"].isin(gt_ids)
    tp2 = int((p2["alert"] & p2["is_attack_gt"]).sum())
    fp2 = int((p2["alert"] & ~p2["is_attack_gt"]).sum())
    fn2 = int((~p2["alert"] & p2["is_attack_gt"]).sum())
    tn2 = int((~p2["alert"] & ~p2["is_attack_gt"]).sum())
    print_confusion_and_metrics(tp2, fp2, tn2, fn2, "Hanya populasi Phase2 (mixed pos+neg)")

    if a.phase1_alerts:
        p1 = load_jsonl(a.phase1_alerts)
        # Phase1 murni negatif -- semua node_id di sini BUKAN attacker.
        tp1 = 0
        fp1 = int(p1["alert"].sum())
        fn1 = 0
        tn1 = int((~p1["alert"]).sum())
        print_confusion_and_metrics(tp1, fp1, tn1, fn1, "Hanya populasi Phase1 (kontrol negatif murni)")

        tp_c, fp_c, tn_c, fn_c = tp2 + tp1, fp2 + fp1, tn2 + tn1, fn2 + fn1
        print_confusion_and_metrics(tp_c, fp_c, tn_c, fn_c,
                                    "GABUNGAN Phase1+Phase2 (RIWAYAT UTAMA untuk tesis)")
    else:
        print("\n[PERINGATAN] --phase1-alerts tidak diberikan. FPR/specificity di atas HANYA dari "
              "populasi Phase2 (bercampur attack window), bukan kontrol negatif murni. "
              "Jalankan scan Phase1 dan berikan --phase1-alerts untuk angka FPR yang representatif.")

    print("\n" + "=" * 95)
    print("BAGIAN 2: EVENT-LEVEL (dikelompokkan per pid+taktik ground truth)")
    print("=" * 95)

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
    print(f"Total EVENT unik (serangan nyata, per pid+taktik): {n_total}")
    print(f"Event yang minimal 1 id-nya diskor : {int(events['any_scored'].sum())} "
          f"({100*events['any_scored'].sum()/n_total:.1f}%)")
    print(f"Event yang minimal 1 id-nya alert  : {n_alert} "
          f"({100*n_alert/n_total:.1f}%)  <- RECALL LEVEL-EVENT")

    print("\nRecall level-event per taktik:")
    for tactic, grp in events.groupby(sublabel_col):
        n, n_a = len(grp), int(grp["any_alert"].sum())
        print(f"  {tactic:<18} {n_a:>4} / {n:<4}  recall={100*n_a/n:.1f}%")

    # Diagnostik duplikasi: entitas unik yang alert tapi TIDAK ada di ground truth
    fp_ids_unique = alerted_ids - gt_ids
    fp_records_total = int((p2["alert"] & ~p2["is_attack_gt"]).sum())
    print(f"\nEntitas UNIK yang alert tapi tidak ada di ground truth: {len(fp_ids_unique)}")
    print(f"Total RECORD false-positive (menghitung duplikasi lintas window): {fp_records_total}")
    if fp_ids_unique:
        print(f"Rasio duplikasi record-per-entitas FP: {fp_records_total/len(fp_ids_unique):.2f}x")
        print("  -> Semakin tinggi rasio ini, semakin besar record-level FP MELEBIH-LEBIHKAN "
              "beban false-alarm dibanding jumlah entitas yang benar-benar perlu ditinjau analis.")

    if a.source:
        print("\n" + "=" * 95)
        print("BAGIAN 3: Ancestry (opsional) -- lihat trace_filesearch_burst_ancestry.py "
              "atau trace_process_lineage.py untuk analisis mendalam sampel FP")
        print("=" * 95)
        print("(Bagian ini sengaja tidak diulang di sini -- gunakan skrip ancestry terpisah "
              "bila ingin menyelidiki entitas FP tertentu secara manual.)")


if __name__ == "__main__":
    main()
