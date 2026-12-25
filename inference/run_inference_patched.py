#!/usr/bin/env python3
"""
run_inference.py -- versi patch (Tahap 1 + 2 + 3: PENGIRIMAN SATU-SATU
TERVERIFIKASI)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import uuid
import warnings

import torch

import urllib.error
import urllib.request

from model_def import DualSTGNNHFAMultiClass
from pipeline_config import (
    CLASS_NAMES,
    EGO_FLOW,
    EGO_RADIUS,
    SEQ_LEN,
    SOAR_PLAYBOOK_MAP,
    STAGE_NAMES,
    STRIDE_SEC,
    SYMMETRIC_EDGES,
    T2V_DENOM,
    TACTIC_NAMES,
    TACTIC_TO_STAGE,
    WINDOW_SEC,
)
from snapshot_builder import (
    build_snapshot,
    iter_windows,
    load_graph,
    select_candidates,
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ══════════════════════════════════════════════════════════════════════════════

def load_checkpoint(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    if not (isinstance(ckpt, dict) and 'model_state' in ckpt):
        raise SystemExit(
            'Checkpoint harus dict berisi kunci "model_state". Simpan ulang '
            'dari notebook dengan:\n'
            "  torch.save({'model_state': model.state_dict(),\n"
            "              'in_channels': IN_CHANNELS,\n"
            "              'n_classes': NUM_CLASSES,\n"
            "              'class_names': CLASS_NAMES,\n"
            "              'config': asdict_of_pipeline_config()}, path)\n'"
            'Auto-deteksi dimensi dari state_dict dihapus: ia menebak diam-diam '
            'dan menyembunyikan ketidakcocokan skema.')

    classes = ckpt.get('class_names', CLASS_NAMES)
    if list(classes) != list(CLASS_NAMES):
        warnings.warn(
            f'class_names checkpoint != pipeline_config.CLASS_NAMES\n'
            f'  ckpt  : {list(classes)}\n'
            f'  config: {list(CLASS_NAMES)}', RuntimeWarning)

    has_bin = any(k.startswith('cls_bin.') for k in ckpt['model_state'])
    model = DualSTGNNHFAMultiClass(
        inch=ckpt['in_channels'], nclasses=ckpt['n_classes'],
        with_binary_head=has_bin).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    if not has_bin:
        warnings.warn(
            'Checkpoint tidak memiliki head biner (cls_bin) -- ini checkpoint '
            'format lama. Keputusan alert jatuh balik ke 1-P(Benign) dari head '
            'multi-kelas. Latih ulang dengan notebook v3 (macro-stage + dual '
            'head) untuk keputusan yang terkalibrasi.', RuntimeWarning)

    saved_cfg = ckpt.get('config')
    if saved_cfg is None:
        warnings.warn(
            'Checkpoint tidak menyimpan konfigurasi pipeline. Checkpoint yang '
            f'Anda miliki dilatih dengan ego_flow="source_to_target", '
            f'ego_radius=3, t2v_denom=600, symmetric_edges=False, sedangkan '
            f'runtime ini memakai ego_flow="{EGO_FLOW}", '
            f'ego_radius={EGO_RADIUS}, t2v_denom={T2V_DENOM:.0f}, '
            f'symmetric_edges={SYMMETRIC_EDGES}. Hasil TIDAK valid sebelum '
            'latih ulang.', RuntimeWarning)
    else:
        drift = {k: (v, globals().get(k.upper()))
                 for k, v in saved_cfg.items()
                 if k.upper() in globals() and globals()[k.upper()] != v}
        if drift:
            warnings.warn(f'Konfigurasi runtime != training: {drift}', RuntimeWarning)

    return model, list(classes)


# ══════════════════════════════════════════════════════════════════════════════

def resolve_playbook(name: str) -> tuple[str, dict]:
    """Nama kelas -> (stage, playbook). Checkpoint lama memakai nama taktik
    10-kelas; petakan dulu ke macro-stage via TACTIC_TO_STAGE."""
    if name in SOAR_PLAYBOOK_MAP:
        return name, SOAR_PLAYBOOK_MAP[name]
    if name in TACTIC_NAMES:
        stage = STAGE_NAMES[TACTIC_TO_STAGE.get(TACTIC_NAMES.index(name), 0)]
        return stage, SOAR_PLAYBOOK_MAP[stage]
    return 'Benign', SOAR_PLAYBOOK_MAP['Benign']


def post_soar(url: str, payload: dict, timeout: float = 5.0) -> tuple[bool, dict | None, float]:
    """[R12] Kirim SATU alert ke endpoint REST SOAR4BC dan KEMBALIKAN body
    respons + latensi. Gagal -> log, jangan crash, kembalikan (False, None, 0)."""
    t0 = time.time()
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            latency_ms = (time.time() - t0) * 1000.0
            ok = 200 <= resp.status < 300
            body = None
            try:
                body = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                body = {'raw': raw.decode('utf-8', 'replace')}
            if not ok:
                print(f'[soar] HTTP {resp.status} dari {url}', flush=True)
            return ok, body, latency_ms
    except (urllib.error.URLError, OSError) as e:
        latency_ms = (time.time() - t0) * 1000.0
        print(f'[soar] GAGAL kirim ke {url}: {e}', flush=True)
        return False, None, latency_ms


def send_alert_and_verify(url: str, record: dict, alert_log_fh, delay_sec: float,
                            step: bool) -> None:
    """[R11]-[R15] Kirim SATU alert, cetak respons SOAR, catat pasangan
    alert<->respons, lalu beri jeda/observasi sebelum kembali ke caller
    (yang akan lanjut ke kandidat berikutnya)."""
    alert_id = record['alert_id']
    t_sent = time.time()
    print(f'\n{"="*90}\n[KIRIM] alert_id={alert_id}  node={record["centre_label"]}  '
          f'stage={record["stage"]}  playbook={record["playbook"]}\n{"="*90}', flush=True)

    ok, body, latency_ms = post_soar(url, record)
    t_response = time.time()

    if body is not None:
        status = body.get('status', '?')
        executed = body.get('executed', [])
        print(f'[RESPONS SOAR] alert_id={alert_id}  status={status}  '
              f'aksi_dieksekusi={executed}  latensi={latency_ms:.1f} ms', flush=True)
    else:
        status, executed = ('gagal_kirim' if not ok else 'tidak_ada_body'), []
        print(f'[RESPONS SOAR] alert_id={alert_id}  {status} (tidak ada body respons)',
              flush=True)

    if alert_log_fh is not None:
        alert_log_fh.write(json.dumps({
            'alert_id': alert_id,
            'node_id': record['node_id'],
            'centre_label': record['centre_label'],
            'stage': record['stage'],
            'ts_alert_window': record['ts'],
            'ts_sent': round(t_sent, 3),
            'ts_response_received': round(t_response, 3),
            'latency_ms': round(latency_ms, 1),
            'soar_http_ok': ok,
            'soar_status': status,
            'soar_executed': executed,
        }) + '\n')
        alert_log_fh.flush()

    if step:
        input(f'  >> Tekan ENTER untuk lanjut ke alert berikutnya '
              f'(amati Mininet CLI sekarang, alert_id={alert_id}) ... ')
    elif delay_sec > 0:
        print(f'  >> Menunggu {delay_sec:.1f}s untuk observasi sebelum alert '
              f'berikutnya ...', flush=True)
        time.sleep(delay_sec)


def score_cycle(model, classes, ctx, a, sink=None, alert_log_fh=None):
    n_alert = n_scored = n_skip = 0
    labels = ctx['label']

    for t_start in iter_windows(ctx, lookback=a.lookback,
                                window=a.window, stride=a.stride):
        cand, wdeg = select_candidates(
            ctx, t_start, window=a.window, mode=a.centres, top_n=a.top_n)
        if a.debug:
            print(f'[window] t_start={int(t_start)} kandidat={len(cand)} '
                  f'mode={a.centres}', flush=True)

        for centre in cand:
            ego, seq = build_snapshot(ctx, centre, t_start,
                                      ego_radius=a.ego_radius, seq_len=a.seq_len,
                                      window=a.window, stride=a.stride)
            name = labels[centre] or f'idx{centre}'

            if ego.num_nodes < a.min_ego_nodes:
                n_skip += 1
                if a.debug:
                    print(f'[SKIP] {name[:44]:<46} ego_nodes={ego.num_nodes} '
                          f'(< {a.min_ego_nodes}) -- tidak ada konteks, '
                          f'TIDAK diklaim Benign', flush=True)
                continue

            with torch.no_grad():
                logits, logits_bin, _, _, alpha_g = model(ego, seq, return_parts=True)
            prob = torch.softmax(logits, dim=1)[0]

            p_benign = float(prob[0])
            if logits_bin is not None:
                p_apt = float(torch.softmax(logits_bin, dim=1)[0][1])
                anomaly = p_apt
            else:
                p_apt = None
                anomaly = 1.0 - p_benign
            top_atk = int(torch.argmax(prob[1:]).item()) + 1
            n_scored += 1

            is_alert = anomaly >= a.threshold
            n_alert += int(is_alert)
            raw_cls = classes[top_atk] if is_alert else classes[int(torch.argmax(prob).item())]
            stage_conf = float(prob[top_atk]) if is_alert else float(prob.max())
            stage, pb = resolve_playbook(raw_cls)

            tag = 'ALERT' if is_alert else 'ok'
            extra_bin = f'p_apt={p_apt:.4f} ' if p_apt is not None else ''
            print(f'[{tag}] {name[:44]:<46} anomaly={anomaly:.4f} {extra_bin}'
                  f'stage={stage}({stage_conf:.3f}) '
                  f'nodes={ego.num_nodes} edges={ego.num_edges} '
                  f'wdeg={wdeg[centre]:.0f} alpha_g={float(alpha_g):.3f}',
                  flush=True)


            node_row = ctx['nodes'].iloc[centre]

            record = {
                 'ts': int(t_start),
                 'node_id': str(node_row['id']),
                 'pid': int(node_row['pid']) if 'pid' in node_row.index else None,
                 'ppid': int(node_row['ppid']) if 'ppid' in node_row.index else None,
                 'centre_label': name,
                 'anomaly': round(anomaly, 6),
                 'p_benign': round(p_benign, 6),
                 'p_apt': round(p_apt, 6) if p_apt is not None else None,
                 'stage': stage,
                 'raw_class': raw_cls,
                 'stage_confidence': round(stage_conf, 6),
                 'playbook': pb['playbook'],
                 'actions': pb['actions'],
                 'probs': {c: round(float(p), 6) for c, p in zip(classes, prob)},
                 'ego_nodes': int(ego.num_nodes),
                 'ego_edges': int(ego.num_edges),
                 'window_degree': float(wdeg[centre]),
                 'alpha_g': round(float(alpha_g), 6),
                 'alert': bool(is_alert),
            }

#            record = {
#                # [R11] ID unik -- kunci pencocokan lintas 3 log (model, SOAR, Mininet)
#                'alert_id': str(uuid.uuid4()),
#                'ts': int(t_start), 'node_id': str(ctx['nodes'].iloc[centre]['id']),
#                'centre_label': name, 'anomaly': round(anomaly, 6),
#                'p_benign': round(p_benign, 6),
#                'p_apt': round(p_apt, 6) if p_apt is not None else None,
#                'stage': stage, 'raw_class': raw_cls,
#                'stage_confidence': round(stage_conf, 6),
#                'playbook': pb['playbook'], 'actions': pb['actions'],
#                'probs': {c: round(float(p), 6) for c, p in zip(classes, prob)},
#                'ego_nodes': int(ego.num_nodes), 'ego_edges': int(ego.num_edges),
#                'window_degree': float(wdeg[centre]),
#                'alpha_g': round(float(alpha_g), 6), 'alert': bool(is_alert),
#            }
            if sink is not None:
                sink.write(json.dumps(record) + '\n')
                sink.flush()

            # [R13][R14][R15] hanya alert yang dikirim, SATU PER SATU, terverifikasi
            if is_alert and a.soar_url:
                send_alert_and_verify(a.soar_url, record, alert_log_fh,
                                       delay_sec=a.alert_delay, step=a.step)

    return n_alert, n_scored, n_skip


# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description='DualSTGNN-HFA live inference atas CSV provenance dari VM1 '
                     '-- versi pengiriman SOAR satu-satu terverifikasi.')
    p.add_argument('--model', default='dualstgnn_model.pt')
    p.add_argument('--encoders', default='feature_encoders.pkl')
    p.add_argument('--nodes', default='live_nodes.csv')
    p.add_argument('--edges', default='live_edges.csv')
    p.add_argument('--once', action='store_true')
    p.add_argument('--interval', type=int, default=60)

    p.add_argument('--centres', choices=['all', 'top', 'stratified'],
                   default='stratified')
    p.add_argument('--top-n', dest='top_n', type=int, default=25)
    p.add_argument('--lookback', type=int, default=3)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--min-ego-nodes', dest='min_ego_nodes', type=int, default=2)

    p.add_argument('--window', type=int, default=WINDOW_SEC)
    p.add_argument('--stride', type=int, default=STRIDE_SEC)
    p.add_argument('--seq-len', dest='seq_len', type=int, default=SEQ_LEN)
    p.add_argument('--ego-radius', dest='ego_radius', type=int, default=EGO_RADIUS)
    p.add_argument('--out', default=None, help='tulis hasil sebagai JSONL')
    p.add_argument('--soar-url', dest='soar_url', default=None,
                   help='endpoint REST SOAR4BC, mis. http://10.0.0.5:8484/alert. '
                        'Hanya record ber-alert=true yang dikirim, SATU PER SATU.')

    # --- opsi verifikasi satu-satu, baru ---
    p.add_argument('--alert-delay', dest='alert_delay', type=float, default=0.0,
                   help='[R13] jeda (detik) setelah tiap alert & respons SOAR '
                        'diterima, sebelum lanjut ke kandidat berikutnya. '
                        'Gunakan mis. 5-10s untuk demo manual di Mininet CLI.')
    p.add_argument('--step', action='store_true',
                   help='[R14] mode interaktif: tunggu ENTER setelah tiap alert '
                        'sebelum lanjut. Mengabaikan --alert-delay bila aktif.')
    p.add_argument('--alert-log', dest='alert_log', default='alert_response_pairs.jsonl',
                   help='[R15] file JSONL pasangan alert<->respons SOAR, '
                        'siap dipakai untuk tabel time-to-response tesis.')

    p.add_argument('--debug', action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    missing = [x for x in (a.model, a.encoders, a.nodes, a.edges)
               if not os.path.isfile(x)]
    if missing:
        raise SystemExit('File tidak ditemukan: ' + ', '.join(missing))

    model, classes = load_checkpoint(a.model)
    print(f'Model dimuat di {DEVICE}. Kelas: {classes}')
    print(f'Konfigurasi: window={a.window}s stride={a.stride}s '
          f'seq_len={a.seq_len} ego_radius={a.ego_radius} flow={EGO_FLOW} '
          f'symmetric={SYMMETRIC_EDGES} t2v_denom={T2V_DENOM:.0f}')
    dec = 'P(APT) head biner' if getattr(model, 'cls_bin', None) is not None \
          else '1-P(Benign) head stage'
    print(f'Keputusan  : alert bila {dec} >= {a.threshold} '
          f'| center={a.centres} top_n={a.top_n} lookback={a.lookback}')
    if a.soar_url:
        mode_desc = 'STEP (tunggu ENTER)' if a.step else f'delay={a.alert_delay}s'
        print(f'SOAR       : alert dikirim SATU-SATU ke {a.soar_url} '
              f'(mode: {mode_desc}), log pasangan -> {a.alert_log}')

    sink = open(a.out, 'a') if a.out else None
    alert_log_fh = open(a.alert_log, 'a') if a.soar_url else None
    rc = 0
    try:
        while True:
            try:
                ctx = load_graph(a.nodes, a.edges, a.encoders, debug=a.debug)
                n_alert, n_scored, n_skip = score_cycle(model, classes, ctx, a,
                                                          sink, alert_log_fh)
                print(f'--- siklus selesai: {n_alert} alert / {n_scored} discoring '
                      f'/ {n_skip} di-skip ---', flush=True)
            except Exception:
                traceback.print_exc()
                rc = 1
            if a.once:
                break
            time.sleep(a.interval)
    finally:
        if sink:
            sink.close()
        if alert_log_fh:
            alert_log_fh.close()
    sys.exit(rc)


if __name__ == '__main__':
    main()
