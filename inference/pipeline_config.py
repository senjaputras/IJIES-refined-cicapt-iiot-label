"""
Konfigurasi bersama antara training (notebook) dan inferensi (VM2).
ATURAN: nilai di file ini HARUS identik di kedua sisi. Kalau Anda mengubah
salah satunya, checkpoint lama menjadi tidak valid dan wajib dilatih ulang.
"""

# ── Skema fitur node (17 dim, urutan WAJIB sama dengan StandardScaler) ────────
FEAT_COLS = [
    'type_enc', 'subtype_enc', 'protocol_enc', 'operation_enc',
    'uid', 'gid', 'egid', 'euid', 'pid', 'ppid', 'remote_port',
    'permissions', 'epoch', 'version', 'hour_of_day', 'day_of_week', 'degree',
]

# ── Parameter jendela temporal ────────────────────────────────────────────────
WINDOW_SEC = 120
STRIDE_SEC = 60
SEQ_LEN    = 5
EGO_RADIUS = 2          # diturunkan dari 3: radius 3 menghasilkan ego 240+ node,
                        # dan mean-pool atas 240 node melarutkan sinyal minoritas.

# ── Normalisasi Time2Vec ──────────────────────────────────────────────────────
# Notebook lama: dt = (t_start - t0) / max(SEQ_LEN * WINDOW_SEC, 1) = /600
# model_def lama: dt = (tstart - t0) / 120.0            <-- BUG, beda 5x
# Sekarang satu sumber kebenaran:
T2V_DENOM = float(max(SEQ_LEN * WINDOW_SEC, 1))         # = 600.0

# ── Arah ekspansi ego-graph ───────────────────────────────────────────────────
# Provenance auditd berarah: Process -> Artifact. Dengan flow default PyG
# ('source_to_target') ekspansi dari sebuah proses hanya mengumpulkan
# pendahulunya, sehingga ego-graph runtuh menjadi 1 node pada data live.
# 'target_to_source' mengumpulkan artifact/socket yang disentuh proses itu,
# yang secara semantik memang yang kita inginkan.
#
# PERINGATAN: checkpoint dualstgnn_model.pt yang ada dilatih dengan
# 'source_to_target'. Nilai di bawah hanya valid SETELAH latih ulang.
EGO_FLOW = 'target_to_source'

# Jangan tambahkan reverse-edge secara diam-diam di inferensi. Kalau Anda mau
# graf tak-berarah, set True DI KEDUA SISI lalu latih ulang.
SYMMETRIC_EDGES = False

# ── Fitur yang bersumber dari EDGE ────────────────────────────────────────────
# protocol / operation / remote_port ada di edges, sedangkan skema training
# memperlakukannya sebagai kolom NODE.
#
# protocol  : aman diagregasi. Kosakata encoder hanya {tcp, unknown}, jadi
#             nilainya terbatas 0/1 dan tidak bisa meledak.
# remote_port: TIDAK aman. Kolom ini di training punya mean 18.1 dan sd 35.9
#             (hampir selalu 0 pada baris node CICAPT-IIoT). Menyalurkan port
#             asli auditd (sampai 65535) ke node membuat fitur ini masuk pada
#             +79 sigma — kesalahan yang jenisnya sama dengan bug permissions.
#             Karena kolom ini absen di live_nodes.csv, nilai 0 justru yang
#             paling dekat dengan distribusi training. Aktifkan HANYA bersama
#             latih ulang yang memakai fitur teragregasi yang sama.
USE_EDGE_PROTOCOL    = True
USE_EDGE_REMOTE_PORT = False

# ── Taksonomi label (MACRO-STAGE) ─────────────────────────────────────────
# 10 taktik tidak dapat dipertahankan secara statistik pada data CICAPT-IIoT:
# InitialAccess/LateralMovement/DefenseEvasion masing-masing hanya punya 2
# window sumber sehingga wajib dibuang pada split bebas-leakage. Solusi:
# gabungkan taktik menjadi 3 fase kill-chain besar + Benign. Semua kelas
# lolos ambang >=6 window sumber, tidak ada yang dibuang, dan granularitas
# ini tepat memetakan ke aksi respons SOAR4BC.

# Nama taktik CICAPT (referensi; indeks = id taktik lama)
TACTIC_NAMES = [
    'Benign', 'InitialAccess', 'Collection', 'Exfiltration',
    'C&C', 'Persistence', 'Discovery', 'CredentialAccess',
    'LateralMovement', 'DefenseEvasion',
]

# id taktik -> id macro-stage
TACTIC_TO_STAGE = {
    0: 0,   # Benign
    1: 1,   # InitialAccess     -> Intrusion (masuk & bergerak)
    9: 1,   # DefenseEvasion    -> Intrusion
    8: 1,   # LateralMovement   -> Intrusion
    7: 1,   # CredentialAccess  -> Intrusion
    5: 2,   # Persistence       -> Foothold (menetap & memetakan)
    6: 2,   # Discovery         -> Foothold
    2: 3,   # Collection        -> Impact (aksi pada tujuan)
    3: 3,   # Exfiltration      -> Impact
    4: 3,   # C&C               -> Impact
}

STAGE_NAMES = ['Benign', 'Intrusion', 'Foothold', 'Impact']
NUM_STAGES  = len(STAGE_NAMES)

# Ruang label utama pipeline v3 = macro-stage.
CLASS_NAMES = STAGE_NAMES
NUM_CLASSES = NUM_STAGES

# Head biner (Benign/APT) dilatih bersama head stage dari z* yang sama —
# untuk perbandingan apple-to-apple dengan paper asli (Softmax(2)).
BINARY_NAMES = ['Benign', 'APT']

# ── Mapping stage -> playbook SOAR4BC ─────────────────────────────────────────
# Granularitas deteksi mengikuti granularitas respons: setiap stage memicu
# satu playbook CACAO. Sesuaikan action-id dengan Knowledge Base SOAR4BC Anda.
SOAR_PLAYBOOK_MAP = {
    'Benign':    {'playbook': 'PB-000-monitor',        'actions': ['monitor']},
    'Intrusion': {'playbook': 'PB-100-contain-entry',  'actions': ['block_ip', 'monitor_host']},
    'Foothold':  {'playbook': 'PB-200-isolate-host',   'actions': ['isolate_host', 'kill_process', 'snapshot_forensics']},
    'Impact':    {'playbook': 'PB-300-cut-c2-recover', 'actions': ['cut_c2_egress', 'redirect_honeypot', 'recover_service']},
}
