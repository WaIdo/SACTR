"""SACTR v2 building blocks: CTM, CTQ, ShiftExpand (spec sections B, C, E)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sactr_v2 import REPO_ROOT  # noqa: F401  (puts the repository root on sys.path)


def map_to_tokens(x):
    """[B, C, H, W] -> [B, S, C] with S = H*W (row-major)."""
    return x.flatten(2).transpose(1, 2)


def tokens_to_map(t, h, w):
    """[B, S, C] -> [B, C, H, W]."""
    b, s, c = t.shape
    return t.transpose(1, 2).reshape(b, c, h, w)


def locality_mask(h, w, r, device=None, dtype=torch.float32):
    """M_loc[p, q] = 1 iff |row_p - row_q| <= r and |col_p - col_q| <= r. Shape [S, S]."""
    rows = torch.arange(h, device=device).repeat_interleave(w)
    cols = torch.arange(w, device=device).repeat(h)
    dr = (rows[:, None] - rows[None, :]).abs()
    dc = (cols[:, None] - cols[None, :]).abs()
    return ((dr <= r) & (dc <= r)).to(dtype)


class CrossTokenMixerV2(nn.Module):
    """CTM: per-stream q/k/v = Linear(C, d), out = Linear(d, C), single head."""

    def __init__(self, channels=1024, d=128, lam_attn=0.2, alpha=0.2):
        super().__init__()
        self.d = d
        self.lam_attn = lam_attn
        self.alpha = alpha
        self.q_a = nn.Linear(channels, d)
        self.k_a = nn.Linear(channels, d)
        self.v_a = nn.Linear(channels, d)
        self.out_a = nn.Linear(d, channels)
        self.q_b = nn.Linear(channels, d)
        self.k_b = nn.Linear(channels, d)
        self.v_b = nn.Linear(channels, d)
        self.out_b = nn.Linear(d, channels)

    def _proj(self, stream):
        if stream == 'a':
            return self.q_a, self.k_a, self.v_a, self.out_a
        return self.q_b, self.k_b, self.v_b, self.out_b

    def _mix(self, f3, t_tilde):
        h, w = f3.shape[2:]
        f_tilde = tokens_to_map(t_tilde, h, w)
        return f_tilde + self.alpha * (f_tilde - f3)

    def forward(self, f3_a, f3_b):
        """Cross-stream exchange. Returns (F_mix_a, F_mix_b, A_ab, A_ba)."""
        ta, tb = map_to_tokens(f3_a), map_to_tokens(f3_b)
        scale = 1.0 / math.sqrt(self.d)
        a_ab = torch.softmax(torch.bmm(self.q_a(ta), self.k_b(tb).transpose(1, 2)) * scale, dim=-1)
        a_ba = torch.softmax(torch.bmm(self.q_b(tb), self.k_a(ta).transpose(1, 2)) * scale, dim=-1)
        ta_t = ta + self.lam_attn * self.out_a(torch.bmm(a_ab, self.v_b(tb)))
        tb_t = tb + self.lam_attn * self.out_b(torch.bmm(a_ba, self.v_a(ta)))
        return self._mix(f3_a, ta_t), self._mix(f3_b, tb_t), a_ab, a_ba

    def self_forward(self, f3, stream):
        """Single-modality inference ('self' bridge) with stream m's own projections."""
        q, k, v, out = self._proj(stream)
        t = map_to_tokens(f3)
        a = torch.softmax(torch.bmm(q(t), k(t).transpose(1, 2)) / math.sqrt(self.d), dim=-1)
        t_t = t + self.lam_attn * out(torch.bmm(a, v(t)))
        return self._mix(f3, t_t)


class CrossTokenQueryV2(nn.Module):
    """CTQ: q on own tokens, k/v on context tokens, out = Linear(d, C), LN(C) on the update."""

    def __init__(self, channels=1024, d=128):
        super().__init__()
        self.d = d
        self.q = nn.Linear(channels, d)
        self.k = nn.Linear(channels, d)
        self.v = nn.Linear(channels, d)
        self.out = nn.Linear(d, channels)
        self.ln = nn.LayerNorm(channels)

    def forward(self, context_map, x_map):
        h, w = x_map.shape[2:]
        tx, tc = map_to_tokens(x_map), map_to_tokens(context_map)
        a = torch.softmax(torch.bmm(self.q(tx), self.k(tc).transpose(1, 2)) / math.sqrt(self.d), dim=-1)
        upd = self.ln(self.out(torch.bmm(a, self.v(tc))))
        return x_map + tokens_to_map(upd, h, w)


class ShiftExpandV2(nn.Module):
    """e^(k) = e + mu_k(e) * s_k * U_dir[k], mu_k = sigmoid(h_k(e)); e_id = 0.5 (e + mean_k e^(k))."""

    def __init__(self, dim=2048, m=3, gate_hidden=16):
        super().__init__()
        self.m = m
        self.U_dir = nn.Parameter(torch.randn(m, dim) * 0.01)
        self.s = nn.Parameter(torch.ones(m))
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, gate_hidden), nn.ReLU(inplace=False), nn.Linear(gate_hidden, 1))
            for _ in range(m)])

    def forward(self, e):
        mu = torch.sigmoid(torch.cat([h(e) for h in self.gates], dim=1))  # [N, M]
        delta = mu * self.s[None, :]                                       # [N, M]
        views = e[:, None, :] + delta[:, :, None] * self.U_dir[None, :, :]  # [N, M, D]
        e_id = 0.5 * (e + views.mean(dim=1))
        return views, delta, mu, e_id
