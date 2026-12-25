from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph

from pipeline_config import (
    EGO_FLOW,
    EGO_RADIUS,
    FEAT_COLS,
    SEQ_LEN,
    STRIDE_SEC,
    SYMMETRIC_EDGES,
    USE_EDGE_PROTOCOL,
    USE_EDGE_REMOTE_PORT,
    WINDOW_SEC,
)

ENCODER_KEYS = {
    'type_enc':      ('type',      'unknown'),
    'subtype_enc':   ('subtype',   'unknown'),
    'protocol_enc':  ('protocol',  'unknown'),
    'operation_enc': ('operation', 'unknown'),
}

NUM_COLS = ['uid', 'gid', 'egid', 'euid', 'pid', 'ppid',
            'remote_port', 'permissions', 'epoch', 'version']

_SKLEARN_TRAINED_ON = '1.6.1'


# ══════════════════════════════════════════════════════════════════════════════
# Utilitas
# ══════════════════════════════════════════════════════════════════════════════

def _check_sklearn():
    try:
        import sklearn
    except ImportError:
        return
    if sklearn.__version__ != _SKLEARN_TRAINED_ON:
        warnings.warn(
            f'scikit-learn {sklearn.__version__} != {_SKLEARN_TRAINED_ON} '
            f'(versi saat encoder di-pickle). Jalankan: '
            f'pip install "scikit-learn=={_SKLEARN_TRAINED_ON}"',
            RuntimeWarning, stacklevel=2,
        )


def _get_encoder(bundle: dict, key: str):
    if not isinstance(bundle, dict):
        raise TypeError(f'feature_encoders harus dict, bukan {type(bundle)}')
    if key not in bundle:
        raise KeyError(
            f'Kunci "{key}" tidak ada di feature_encoders.pkl. '
            f'Kunci tersedia: {sorted(bundle)}. '
            f'Jangan biarkan encoder yang hilang jatuh ke 0 secara senyap'
        )
    return bundle[key]


def _encode_column(values: pd.Series, le, unknown_label: str,
                   col_name: str = '') -> pd.Series:
    """[F2] Nilai tak dikenal -> indeks kelas 'unknown', bukan indeks 0."""
    classes = list(le.classes_)
    lookup = {c: i for i, c in enumerate(classes)}
    has_unknown = unknown_label in lookup
    fallback = lookup[unknown_label] if has_unknown else -1

    oov = values[~values.isin(lookup)]
    if not oov.empty:
        top = oov.value_counts().head(5).to_dict()
        warnings.warn(
            f'{len(oov)} nilai di luar kosakata untuk "{col_name}" '
            f'(kelas encoder: {classes}); contoh terbanyak: {top}. '
            + (f'Dipetakan ke "{unknown_label}".' if has_unknown else
               'Encoder tidak punya kelas "unknown", jadi nilai OOV '
               'dikodekan -1 agar tidak menyamar sebagai kelas nyata.'),
            RuntimeWarning, stacklevel=2,
        )
    return values.map(lambda v: lookup.get(v, fallback)).astype(np.float32)


def _octal_mode_to_perm_bits(series: pd.Series) -> pd.Series:
    """[F3] '100755' (string oktal auditd, terbaca desimal) -> 0o755 = 493.

    Training memakai bit izin murni (mean 256 = 0o400, sd 322). Nilai mentah
    auditd berisi bit tipe file (0o100000 reguler, 0o040000 direktori,
    0o120000 symlink) sehingga membengkak menjadi 100755/40755/140777.
    """
    def conv(v):
        if not np.isfinite(v) or v <= 0:
            return 0.0
        s = str(int(v))
        if any(ch in '89' for ch in s):
            # Bukan representasi oktal -> sudah berupa nilai desimal biasa.
            return float(int(v) & 0o7777)
        try:
            return float(int(s, 8) & 0o7777)
        except ValueError:
            return 0.0
    return series.map(conv).astype(np.float32)


def _protocol_family_to_training_vocab(fam: object) -> str:
    """[F4] Kosakata encoder training hanya {'tcp', 'unknown'}.
    auditd melaporkan family soket (inet/inet6/unix), bukan protokol L4.
    inet/inet6 dipetakan ke 'tcp'; unix dan sisanya ke 'unknown'.
    """
    if not isinstance(fam, str):
        return 'unknown'
    f = fam.strip().lower()
    if f in ('inet', 'inet6', 'tcp'):
        return 'tcp'
    return 'unknown'


# ══════════════════════════════════════════════════════════════════════════════
# Pemuatan & rekayasa fitur
# ══════════════════════════════════════════════════════════════════════════════

def load_graph(nodes_csv, edges_csv, encoders_path, debug=True):
    """Muat CSV live, bangun matriks fitur ter-skala, dan indeks edge temporal."""
    _check_sklearn()

    n = pd.read_csv(nodes_csv, low_memory=False)
    e = pd.read_csv(edges_csv, low_memory=False)
    n.columns = n.columns.str.strip().str.lower().str.replace(' ', '_')
    e.columns = e.columns.str.strip().str.lower().str.replace(' ', '_')

    n['id'] = n['id'].astype(str)
    e['from'] = e['from'].astype(str)
    e['to'] = e['to'].astype(str)

    # [F6] Dedup node: parser memancarkan ulang node tiap flush window dengan
    # version yang di-bump. Ambil observasi terakhir per id.
    n_raw = len(n)
    n = n.drop_duplicates(subset='id', keep='last').reset_index(drop=True)

    # [F6] Dedup edge eksak. CATATAN: notebook memakai
    # drop_duplicates(subset=['from','to']) secara global, yang menghapus
    # pengulangan temporal dari pasangan yang sama. Di sini kolom 'time'
    # dipertahankan karena jendela temporal membutuhkannya; hanya duplikat
    # yang benar-benar identik yang dibuang.
    e_raw = len(e)
    dup_keys = [c for c in ('from', 'to', 'operation', 'time', 'eventid') if c in e.columns]
    e = e.drop_duplicates(subset=dup_keys).reset_index(drop=True)

    with open(encoders_path, 'rb') as f:
        bundle = pickle.load(f)

    # ── Kategorikal ───────────────────────────────────────────────────────────
    feats = pd.DataFrame(index=n.index)

    for key, (src_col, unknown_label) in ENCODER_KEYS.items():
        le = _get_encoder(bundle, key)
        if src_col in ('protocol', 'operation'):
            continue  # ditangani setelah agregasi dari edge
        vals = n.get(src_col, pd.Series('unknown', index=n.index))
        vals = vals.fillna('unknown').astype(str)
        feats[key] = _encode_column(vals, le, unknown_label, col_name=src_col)

    # ── Numerik dari node ─────────────────────────────────────────────────────
    for c in NUM_COLS:
        if c in ('remote_port', 'permissions'):
            continue
        feats[c] = (pd.to_numeric(n[c], errors='coerce').fillna(0.0)
                    if c in n.columns else np.float32(0.0))

    feats['permissions'] = _octal_mode_to_perm_bits(
        pd.to_numeric(n.get('permissions', 0), errors='coerce').fillna(0.0))

    # ── Peta id -> indeks baris, lalu filter edge yang valid ──────────────────
    ids = {v: i for i, v in enumerate(n['id'])}
    e = e[e['from'].isin(ids) & e['to'].isin(ids)].reset_index(drop=True)
    if e.empty:
        raise ValueError('Tidak ada edge yang kedua ujungnya ada di nodes CSV.')

    src = e['from'].map(ids).to_numpy(dtype=np.int64)
    dst = e['to'].map(ids).to_numpy(dtype=np.int64)
    t = pd.to_numeric(e.get('time', 0), errors='coerce').fillna(0).to_numpy(dtype=np.float64)

    # ── [F4] protocol / operation / remote_port: agregasi edge -> node ────────
    proto_per_node = pd.Series('unknown', index=n.index, dtype=object)
    if USE_EDGE_PROTOCOL and 'protocol' in e.columns:
        mapped = e['protocol'].map(_protocol_family_to_training_vocab)
        # 'tcp' menang atas 'unknown' bila node punya keduanya
        is_tcp = mapped.eq('tcp').to_numpy()
        for arr in (dst, src):
            hit = np.unique(arr[is_tcp])
            proto_per_node.iloc[hit] = 'tcp'
    feats['protocol_enc'] = _encode_column(
        proto_per_node, _get_encoder(bundle, 'protocol_enc'), 'unknown',
        col_name='protocol')

    op_per_node = pd.Series('unknown', index=n.index, dtype=object)
    if 'operation' in e.columns:
        # Encoder operation_enc hasil training hanya punya satu kelas
        # ('unknown'), jadi kolom ini memang konstan. Dipertahankan eksplisit
        # agar terlihat bahwa 5778 execve / 4047 connect TIDAK masuk fitur
        # node — ini keterbatasan skema training, bukan bug inferensi.
        pass
    feats['operation_enc'] = _encode_column(
        op_per_node, _get_encoder(bundle, 'operation_enc'), 'unknown',
        col_name='operation')

    # [F4b] remote_port: default 0. Lihat catatan USE_EDGE_REMOTE_PORT di
    # pipeline_config.py — mengagregasi port asli dari edge mendorong fitur ini
    # ke +79 sigma terhadap distribusi training dan mengulang bug permissions.
    rport = np.zeros(len(n), dtype=np.float32)
    if USE_EDGE_REMOTE_PORT and 'remote_port' in e.columns:
        rp = pd.to_numeric(e['remote_port'], errors='coerce').fillna(0)
        rp = rp.to_numpy(dtype=np.float32)
        np.maximum.at(rport, dst, rp)
        np.maximum.at(rport, src, rp)
    feats['remote_port'] = rport

    # ── [F5] Fitur waktu hanya bila timestamp valid ───────────────────────────
    time_col = 'seen_time' if 'seen_time' in n.columns else 'start_time'
    ts = pd.to_numeric(n.get(time_col, 0), errors='coerce').fillna(0.0)
    valid = ts > 1e8
    dtc = pd.to_datetime(ts.where(valid), unit='s', errors='coerce')
    feats['hour_of_day'] = dtc.dt.hour.fillna(0).astype(np.float32)
    feats['day_of_week'] = dtc.dt.dayofweek.fillna(0).astype(np.float32)

    # ── Degree global (fitur; cocok dengan training) ──────────────────────────
    deg_global = np.zeros(len(n), dtype=np.float32)
    np.add.at(deg_global, src, 1.0)
    np.add.at(deg_global, dst, 1.0)
    feats['degree'] = deg_global

    # ── [F11] Validasi skema lalu skalakan ───────────────────────────────────
    scaler = _get_encoder(bundle, 'scaler')
    if getattr(scaler, 'n_features_in_', len(FEAT_COLS)) != len(FEAT_COLS):
        raise ValueError(
            f'Scaler mengharapkan {scaler.n_features_in_} fitur, '
            f'FEAT_COLS berisi {len(FEAT_COLS)}.')
    names = getattr(scaler, 'feature_names_in_', None)
    if names is not None and list(names) != FEAT_COLS:
        raise ValueError(
            f'Urutan kolom tidak cocok dengan scaler.\n'
            f'  scaler   : {list(names)}\n'
            f'  FEAT_COLS: {FEAT_COLS}')

    X_np = feats[FEAT_COLS].to_numpy(dtype=np.float32)
    X = torch.tensor(scaler.transform(X_np), dtype=torch.float32)

    # Sanity check drift: fitur pada >10 sigma berarti skema tidak selaras.
    z_mean = np.abs(scaler.transform(X_np)).mean(axis=0)
    drift = [(FEAT_COLS[i], float(z_mean[i])) for i in np.argsort(-z_mean)[:3]
             if z_mean[i] > 10.0]
    if drift:
        warnings.warn(
            'Fitur berada jauh di luar distribusi training (|z| rata-rata): '
            + ', '.join(f'{k}={v:.1f}' for k, v in drift)
            + '. Prediksi tidak dapat dipercaya sampai ini diselaraskan.',
            RuntimeWarning, stacklevel=2,
        )

    is_process = (n.get('type', pd.Series('', index=n.index))
                  .astype(str).str.lower().str.contains('process', na=False)
                  .to_numpy())

    # Urutkan edge menurut waktu -> pemotongan window O(log n)
    order = np.argsort(t, kind='stable')
    ctx = {
        'nodes': n,
        'X': X,
        'num_nodes': len(n),
        'src': src[order],
        'dst': dst[order],
        't': t[order],
        'deg_global': deg_global,
        'is_process': is_process,
        'label': n.get('exe', pd.Series('', index=n.index)).fillna('').astype(str)
                 .where(lambda s: s.ne(''),
                        n.get('name', pd.Series('', index=n.index)).fillna('').astype(str))
                 .to_numpy(),
    }

    if debug:
        print(f'[load] node {n_raw}->{len(n)} (dedup id) | '
              f'edge {e_raw}->{len(e)} (dedup eksak) | '
              f'proses {int(is_process.sum())} | '
              f'rentang waktu {(ctx["t"].max() - ctx["t"].min()) / 60:.1f} menit',
              flush=True)
    return ctx


# ══════════════════════════════════════════════════════════════════════════════
# Pembangunan snapshot
# ══════════════════════════════════════════════════════════════════════════════

def _edge_index_in_window(ctx, t0, t1):
    """[F7] Tanpa penambahan reverse-edge diam-diam. Dikendalikan config."""
    lo = int(np.searchsorted(ctx['t'], t0, side='left'))
    hi = int(np.searchsorted(ctx['t'], t1, side='left'))
    if hi <= lo:
        return torch.zeros((2, 0), dtype=torch.long)
    s, d = ctx['src'][lo:hi], ctx['dst'][lo:hi]
    if SYMMETRIC_EDGES:
        s, d = np.concatenate([s, d]), np.concatenate([d, s])
    return torch.tensor(np.stack([s, d]), dtype=torch.long)


def _window_degree(ctx, t0, t1):
    lo = int(np.searchsorted(ctx['t'], t0, side='left'))
    hi = int(np.searchsorted(ctx['t'], t1, side='left'))
    deg = np.zeros(ctx['num_nodes'], dtype=np.float32)
    if hi > lo:
        np.add.at(deg, ctx['src'][lo:hi], 1.0)
        np.add.at(deg, ctx['dst'][lo:hi], 1.0)
    return deg


def build_snapshot(ctx, centre, t_start,
                   ego_radius=EGO_RADIUS, seq_len=SEQ_LEN,
                   window=WINDOW_SEC, stride=STRIDE_SEC):
    """Bangun (ego, seq) untuk satu center pada satu window."""
    def one(t0, t1):
        ei = _edge_index_in_window(ctx, t0, t1)
        subset, local_ei, _, _ = k_hop_subgraph(
            int(centre), ego_radius, ei,
            relabel_nodes=True, num_nodes=ctx['num_nodes'], flow=EGO_FLOW)
        g = Data(x=ctx['X'][subset], edge_index=local_ei)
        g.t_start = int(t0)
        g.t_end = int(t1)
        return g

    ego = one(t_start, t_start + window)
    seq = [one(t_start - (seq_len - 1 - k) * stride,
               t_start - (seq_len - 1 - k) * stride + window)
           for k in range(seq_len)]
    return ego, seq


def select_candidates(ctx, t_start, window=WINDOW_SEC, mode='all',
                      top_n=25, min_window_degree=1):
    """[F8][F9] Pilih center proses yang aktif di window.

    mode='all'        : semua proses aktif (rekomendasi; attacker tidak hilang)
    mode='top'        : top-N menurut degree DALAM WINDOW (bukan degree global)
    mode='stratified' : sebar merata atas rentang degree, agar hub background
                        tidak memonopoli anggaran skoring
    """
    wdeg = _window_degree(ctx, t_start, t_start + window)
    active = np.nonzero(wdeg >= min_window_degree)[0]
    cand = active[ctx['is_process'][active]]
    if cand.size == 0:
        cand = active
    if cand.size == 0:
        return np.empty(0, dtype=np.int64), wdeg

    if mode == 'all':
        sel = cand[np.argsort(-wdeg[cand], kind='stable')]
    elif mode == 'top':
        sel = cand[np.argsort(-wdeg[cand], kind='stable')][:top_n]
    elif mode == 'stratified':
        ranked = cand[np.argsort(-wdeg[cand], kind='stable')]
        if ranked.size <= top_n:
            sel = ranked
        else:
            idx = np.unique(np.linspace(0, ranked.size - 1, top_n).astype(int))
            sel = ranked[idx]
    else:
        raise ValueError(f'mode tidak dikenal: {mode}')
    return sel.astype(np.int64), wdeg


def iter_windows(ctx, lookback=1, window=WINDOW_SEC, stride=STRIDE_SEC):
    """[F10] Hasilkan t_start untuk beberapa window terakhir, bukan hanya satu."""
    end = float(ctx['t'].max())
    for k in range(lookback):
        yield end - window - k * stride
