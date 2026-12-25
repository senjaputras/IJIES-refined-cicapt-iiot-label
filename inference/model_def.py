"""
model_def.py — versi patch (Tahap 1)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from pipeline_config import NUM_CLASSES, T2V_DENOM


def _get_tstart(g) -> float:
    """[M2] Terima t_start maupun tstart; jangan pernah diam-diam jatuh ke 0."""
    for attr in ('t_start', 'tstart'):
        if hasattr(g, attr):
            return float(getattr(g, attr))
    raise AttributeError(
        'Snapshot tidak memiliki t_start/tstart. Tanpa itu Time2Vec menerima '
        'dt=0 untuk semua langkah dan cabang temporal menjadi tidak bermakna.')


def _safe_mean(h: torch.Tensor, dim: int = 0, keepdim: bool = False) -> torch.Tensor:
    """[M4] mean atas tensor kosong -> vektor nol, bukan NaN."""
    if h.numel() == 0 or h.shape[dim] == 0:
        shape = list(h.shape)
        shape[dim] = 1
        out = h.new_zeros(shape)
        return out if keepdim else out.squeeze(dim)
    return h.mean(dim=dim, keepdim=keepdim)


class Time2Vec(nn.Module):
    """Kazemi et al. 2019 (Eq. 9). Identik dengan notebook."""

    def __init__(self, d: int = 16):
        super().__init__()
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.randn(1))
        self.W = nn.Parameter(torch.randn(d - 1))
        self.B = nn.Parameter(torch.randn(d - 1))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        t = tau.float().unsqueeze(-1)
        return torch.cat((self.w0 * t + self.b0,
                          torch.sin(self.W * t + self.B)), dim=-1)


class StructuralBranch(nn.Module):
    """GraphSAGE 2 lapis + mean-pool + LayerNorm (Eq. 5-7)."""

    def __init__(self, in_ch: int, d: int = 128):
        super().__init__()
        self.s1 = SAGEConv(in_ch, d)
        self.s2 = SAGEConv(d, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, x, edge_index):
        h = self.s2(F.relu(self.s1(x, edge_index)), edge_index)
        return self.ln(_safe_mean(h, dim=0, keepdim=True))


class TemporalBranch(nn.Module):
    """SAGE + Time2Vec + Transformer + mean-pool (Eq. 8-14)."""

    def __init__(self, in_ch: int, d: int = 128, tv: int = 16, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.s1 = SAGEConv(in_ch, d)
        self.s2 = SAGEConv(d, d)
        self.t2v = Time2Vec(tv)
        self.proj = nn.Linear(d + tv, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 4,
            dropout=dropout, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d)

    def _snap(self, g, device):
        x = g.x.to(device)
        ei = g.edge_index.to(device)
        h = self.s2(F.relu(self.s1(x, ei)), ei)
        return _safe_mean(h, dim=0)

    def forward(self, seq, t0: float):
        device = next(self.parameters()).device
        z = torch.stack([self._snap(g, device) for g in seq])
        # [M1] penyebut tunggal, dibagikan dengan notebook lewat pipeline_config
        dt = torch.tensor([(_get_tstart(g) - t0) / T2V_DENOM for g in seq],
                          device=device, dtype=torch.float32)
        h = self.proj(torch.cat((z, self.t2v(dt)), dim=-1)).unsqueeze(0)
        return self.ln(_safe_mean(self.tf(h).squeeze(0), dim=0, keepdim=True))


class HFA(nn.Module):
    """Hierarchical Fusion Attention (Eq. 15-18). Identik dengan notebook."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.wg = nn.Linear(2 * d, 1)
        self.Wv = nn.Linear(2 * d, d)

    def forward(self, z_ego, z_seq):
        cat = torch.cat((z_ego, z_seq), dim=-1)
        alpha_g = torch.sigmoid(self.wg(cat))
        alpha_v = torch.sigmoid(self.Wv(cat))
        z_mix = alpha_g * (alpha_v * z_ego) + (1 - alpha_g) * ((1 - alpha_v) * z_seq)
        return torch.cat((z_mix, z_seq), dim=-1), alpha_g


class DualSTGNNHFAMultiClass(nn.Module):
    """Nama kelas dipertahankan agar state_dict lama tetap kompatibel.
      - cls     : macro-stage (NUM_CLASSES logit) -> pemilihan playbook SOAR
      - cls_bin : biner Benign/APT (2 logit)      -> perbandingan dengan paper
    """

    def __init__(self, inch: int, d: int = 128, tv: int = 16, nheads: int = 4,
                 nlayers: int = 2, nclasses: int = NUM_CLASSES,
                 dropout: float = 0.1, device=None, with_binary_head: bool = True):
        super().__init__()
        self.struct = StructuralBranch(inch, d)
        self.temp = TemporalBranch(inch, d, tv, nheads, nlayers, dropout)
        self.hfa = HFA(d)
        self.cls = nn.Sequential(
            nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d, nclasses))
        self.cls_bin = (nn.Sequential(
            nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d, 2)) if with_binary_head else None)
        self.n_classes = nclasses
        if device is not None:
            self.to(device)

    def forward(self, ego, seq, return_parts: bool = False):
        device = next(self.parameters()).device
        z_ego = self.struct(ego.x.to(device), ego.edge_index.to(device))
        z_seq = self.temp(seq, _get_tstart(seq[0]))
        z_star, alpha_g = self.hfa(z_ego, z_seq)
        logits = self.cls(z_star)
        logits_bin = self.cls_bin(z_star) if self.cls_bin is not None else None
        if return_parts:  # [M3][M6]
            return logits, logits_bin, z_ego, z_seq, alpha_g
        return logits


# Alias agar sama dengan nama di notebook.
DualSTGNN_HFA_MultiClass = DualSTGNNHFAMultiClass
