"""SACTR v2 objectives (spec section "Losses")."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sactr_v2.modules import locality_mask


# ---------------------------------------------------------------- triplet
class BatchHardTriplet(nn.Module):
    """Batch-hard triplet loss (Hermans et al., 2017) on Euclidean distances.

    normalize=False measures distances between the descriptors as they are.
    normalize=True projects them onto the unit sphere first.
    """

    def __init__(self, margin=0.3, normalize=False):
        super().__init__()
        self.margin, self.normalize = margin, bool(normalize)

    def forward(self, x, labels):
        x = x.float()
        if self.normalize:
            x = F.normalize(x, dim=1)
        sq = x.pow(2).sum(1, keepdim=True)
        dist = (sq + sq.t() - 2.0 * x @ x.t()).clamp_min(1e-12).sqrt()
        same = labels[:, None].eq(labels[None, :])
        d_ap = dist.masked_fill(~same, float('-inf')).max(1)[0]
        d_an = dist.masked_fill(same, float('inf')).min(1)[0]
        return F.relu(d_ap - d_an + self.margin).mean()


# ---------------------------------------------------------------- locality
def locality_terms(a_ab, a_ba, h, w, r_loc):
    """L_loc = (1/(2 B S)) sum_{A in {A_ab, A_ba}} sum(A * (1 - M_loc)), plus diagnostics."""
    b, s, _ = a_ab.shape
    m = locality_mask(h, w, r_loc, device=a_ab.device, dtype=a_ab.dtype)
    outside = (a_ab * (1.0 - m)).sum() + (a_ba * (1.0 - m)).sum()
    loss = outside / (2.0 * b * s)
    diag = {}
    with torch.no_grad():
        for name, a in (('ab', a_ab), ('ba', a_ba)):
            diag['rho_' + name] = ((a * m).sum() / a.sum()).item()
            diag['entropy_' + name] = (-(a * torch.log(a.clamp_min(1e-30))).sum(-1)).mean().item()
    return loss, diag


# ---------------------------------------------------------------- XRA
def channel_norm(x, eps=1e-6):
    """CN: per sample and channel, standardize over the H x W grid (population variance)."""
    mu = x.mean(dim=(2, 3), keepdim=True)
    var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps)


def d1(x, y):
    return (channel_norm(x) - channel_norm(y)).abs().mean()


def dcos(x, y, eps=1e-8):
    xv, yv = x.flatten(1), y.flatten(1)
    cos = (xv * yv).sum(1) / (xv.norm(dim=1) * yv.norm(dim=1) + eps)
    return (1.0 - cos).mean()


class _ChannelLN(nn.Module):
    """LayerNorm(C) applied over the channel axis of a [B, C, H, W] map."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _Decoder(nn.Module):
    """R(x) = x + Conv(C/2 -> C)(ReLU(Conv(C -> C/2)(x)))."""

    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c // 2, 1)
        self.c2 = nn.Conv2d(c // 2, c, 1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(x)))


class XRAv2(nn.Module):
    def __init__(self, channels=1024, lam_sr=0.5, lam_cr=1.0, beta=0.2, detach_target=False):
        super().__init__()
        c = channels
        self.lam_sr, self.lam_cr, self.beta = lam_sr, lam_cr, beta
        self.detach_target = detach_target
        self.dec_a = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), _ChannelLN(c))
        self.dec_b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), _ChannelLN(c))
        self.fusion = nn.Sequential(nn.Conv2d(2 * c, c // 4, 1), nn.ReLU(), nn.Conv2d(c // 4, c, 1))
        self.decoder = _Decoder(c)

    def forward(self, f_ref_a, f_ref_b):
        fsr_a = self.decoder(self.dec_a(f_ref_a))
        fsr_b = self.decoder(self.dec_b(f_ref_b))
        fcr = self.decoder(self.fusion(torch.cat([f_ref_a, f_ref_b], dim=1)))
        ta, tb = (f_ref_a.detach(), f_ref_b.detach()) if self.detach_target else (f_ref_a, f_ref_b)
        l_sr = 0.5 * (d1(ta, fsr_a) + d1(tb, fsr_b))
        l_cr = 0.5 * (d1(ta, fcr) + d1(tb, fcr)) + self.beta * (dcos(ta, fcr) + dcos(tb, fcr))
        l_xra = self.lam_sr * l_sr + self.lam_cr * l_cr
        return l_xra, {'L_sr': l_sr.item(), 'L_cr': l_cr.item()}


# ---------------------------------------------------------------- center consistency
class CenterBank(nn.Module):
    def __init__(self, n_class, dim=2048, eta=0.95):
        super().__init__()
        self.eta = eta
        self.register_buffer('centers', torch.zeros(n_class, dim))
        self.register_buffer('counts', torch.zeros(n_class, dtype=torch.long))

    @torch.no_grad()
    def update(self, e, labels):
        e = e.detach()
        for y in torch.unique(labels):
            mean = e[labels == y].mean(dim=0)
            yi = int(y)
            if self.counts[yi] == 0:
                self.centers[yi] = mean
            else:
                self.centers[yi] = self.eta * self.centers[yi] + (1 - self.eta) * mean
            self.counts[yi] += 1

    def loss(self, views, labels):
        """mean over samples i and views k of ||e_i^(k) - c_{y_i}||^2 (centers constant)."""
        c = self.centers[labels].detach()
        return ((views - c[:, None, :]) ** 2).sum(-1).mean()


# ---------------------------------------------------------------- Gram term
def gram_terms(views, e, form='signed'):
    n, m, _ = views.shape
    g = torch.bmm(views, views.transpose(1, 2))  # [N, M, M]
    iu = torch.triu_indices(m, m, offset=1, device=views.device)
    vn = F.normalize(views, dim=-1)
    cosm = torch.bmm(vn, vn.transpose(1, 2))
    if form == 'signed':
        vals = g[:, iu[0], iu[1]]
    elif form == 'abs':
        vals = g[:, iu[0], iu[1]].abs()
    elif form == 'sqcos':
        vals = cosm[:, iu[0], iu[1]] ** 2
    else:
        raise ValueError(form)
    loss = vals.sum() / (n * max(m - 1, 1))
    with torch.no_grad():
        off = g[:, iu[0], iu[1]]
        diag = {
            'gram_frac_neg': (off < 0).float().mean().item() if off.numel() else 0.0,
            'gram_mean_offdiag': off.mean().item() if off.numel() else 0.0,
            'gram_mean_offdiag_cos': cosm[:, iu[0], iu[1]].mean().item() if off.numel() else 0.0,
            'mean_e_sqnorm': (e ** 2).sum(-1).mean().item(),
        }
    return loss, diag


# ---------------------------------------------------------------- SES
def ses_terms(delta, u_dir, labels, n_a, r, svd_eps=1e-6, m_s=0.2,
              use_subort=True, use_align=True, use_sep=True):
    """Returns dict of tensors L_subort, L_align, L_sep, d2 and a diagnostics dict.

    delta: [N, M] gate-scale coefficients; u_dir: [M, D]; labels: [N];
    samples [0, n_a) belong to stream a, [n_a, N) to stream b.
    """
    n, m = delta.shape
    if r > m:
        raise ValueError('r must be <= M')
    dmat = delta.double()[:, :, None] * u_dir.double()[None, :, :]   # D_i = diag(Delta_i) U_dir
    if svd_eps > 0:
        dmat = dmat + svd_eps * torch.randn_like(dmat)
    _, sv, vh = torch.linalg.svd(dmat, full_matrices=False)         # vh: [N, M, D]
    q = vh[:, :r, :]                                                  # rows = Q_i^T  [N, r, D]
    qf = q.reshape(n * r, -1)
    p = (qf @ qf.t()).reshape(n, r, n, r)
    d2 = 2.0 * r - 2.0 * (p ** 2).sum(dim=(1, 3))                     # [N, N]

    eye = torch.eye(n, dtype=torch.bool, device=delta.device)
    same = labels[:, None] == labels[None, :]
    stream = torch.arange(n, device=delta.device) >= n_a
    cross = stream[:, None] != stream[None, :]
    align_mask = same & ~eye & cross
    pos_mask = same & ~eye
    neg_mask = ~same

    zero = delta.new_zeros(())
    eye_m = torch.eye(m, dtype=u_dir.dtype, device=u_dir.device)
    l_subort = ((u_dir @ u_dir.t() - eye_m) ** 2).sum()
    l_align = d2[align_mask].mean().float() if align_mask.any() else zero
    valid = pos_mask.any(1) & neg_mask.any(1)
    if valid.any():
        dpos = d2.masked_fill(~pos_mask, float('-inf')).max(1).values
        dneg = d2.masked_fill(~neg_mask, float('inf')).min(1).values
        l_sep = F.relu(m_s + dpos - dneg)[valid].mean().float()
    else:
        l_sep = zero
    terms = {
        'L_subort': l_subort if use_subort else zero,
        'L_align': l_align if use_align else zero,
        'L_sep': l_sep if use_sep else zero,
    }
    with torch.no_grad():
        dd = d2.detach()
        diag = {}
        for name, mask in (('sameid_cross', align_mask), ('sameid_any', pos_mask), ('diffid', neg_mask)):
            v = dd[mask]
            diag['d2_mean_' + name] = v.mean().item() if v.numel() else float('nan')
            diag['d2_max_' + name] = v.max().item() if v.numel() else float('nan')
        diag['L_subort_value'] = l_subort.item()
        diag['L_align_value'] = l_align.item()
        diag['L_sep_value'] = l_sep.item()
        if m > 1:
            gaps = (sv[:, :-1] - sv[:, 1:]) / sv[:, :-1].clamp_min(1e-300)
            diag['sv_min_rel_gap'] = gaps.min().item()
        else:
            diag['sv_min_rel_gap'] = float('nan')
    return terms, d2, diag


def ses_weight(epoch, off_epochs=5, ramp_epochs=3):
    """0 for epoch < off; (epoch - off + 1)/ramp during ramp; 1 afterwards."""
    if epoch < off_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, (epoch - off_epochs + 1) / float(ramp_epochs))


# ---------------------------------------------------------------- total
def compute_losses(model, out, labels, epoch, cfg, triplet):
    """Assemble every term. cfg: argparse-like namespace. Returns
    (total, raw_terms, weighted_terms, diagnostics)."""
    dev = labels.device
    zero = torch.zeros((), device=dev)
    n = labels.numel()
    b = n // 2
    raw, wt, diag = {}, {}, {}

    raw['L_id'] = F.cross_entropy(out['logits'], labels)
    wt['L_id'] = raw['L_id']

    if out.get('logits_aux') is not None:
        raw['L_aux'] = F.cross_entropy(out['logits_aux'], labels)
    else:
        raw['L_aux'] = zero
    wt['L_aux'] = cfg.lam_aux * raw['L_aux']

    views = out.get('views')
    if cfg.tri_on == 'rand_shift':
        if views is not None:
            idx = torch.randint(0, views.size(1), (n,), device=dev)
            tri_feat = views[torch.arange(n, device=dev), idx]
        else:
            tri_feat = out['e']
    elif cfg.tri_on == 'center':
        tri_feat = out['e']
    elif cfg.tri_on == 'id':
        tri_feat = out['e_id']
    else:
        raise ValueError(cfg.tri_on)
    raw['L_tri'] = triplet(tri_feat, labels)
    wt['L_tri'] = raw['L_tri']

    if out.get('A_ab') is not None:
        h, w = out['grid']
        raw['L_loc'], ld = locality_terms(out['A_ab'], out['A_ba'], h, w, cfg.r_loc)
        diag.update(ld)
    else:
        raw['L_loc'] = zero
    wt['L_loc'] = cfg.lam_loc * raw['L_loc']

    if out.get('L_xra') is not None:
        raw['L_xra'] = out['L_xra']
        diag.update(out['xra_diag'])
    else:
        raw['L_xra'] = zero
    wt['L_xra'] = raw['L_xra']

    if views is not None:
        model.centers.update(out['e'], labels)
        raw['L_shift'] = model.centers.loss(views, labels)
        raw['L_corr'], gd = gram_terms(views, out['e'], cfg.gram_form)
        diag.update(gd)
    else:
        raw['L_shift'] = zero
        raw['L_corr'] = zero
    wt['L_shift'] = cfg.gamma * raw['L_shift']
    wt['L_corr'] = cfg.lam_corr * raw['L_corr']

    # control term, off by default: squared norm of the descriptor
    lam_norm = getattr(cfg, 'lam_norm', 0.0)
    raw['L_norm'] = out['e'].float().pow(2).sum(1).mean()
    wt['L_norm'] = lam_norm * raw['L_norm']

    w_ses = ses_weight(epoch, cfg.ses_off_epochs, cfg.ses_ramp_epochs)
    lam_sub = 0.0 if cfg.no_ses else cfg.lam_sub
    diag['ses_w'] = w_ses
    if views is not None:
        st, _, sd = ses_terms(out['delta'], model.shift.U_dir, labels, b, cfg.r, cfg.svd_eps, cfg.m_s,
                              not cfg.no_subort, not cfg.no_align, not cfg.no_sep)
        diag.update(sd)
        raw['L_subort'], raw['L_align'], raw['L_sep'] = st['L_subort'], st['L_align'], st['L_sep']
    else:
        raw['L_subort'] = raw['L_align'] = raw['L_sep'] = zero
    raw['L_sub'] = raw['L_subort'] + raw['L_align'] + raw['L_sep']
    coef = lam_sub * w_ses
    wt['L_sub_alignsep'] = coef * (raw['L_align'] + raw['L_sep'])
    wt['L_sub_subort'] = coef * raw['L_subort']

    total = wt['L_id'] + wt['L_aux'] + wt['L_tri'] + wt['L_loc'] + wt['L_xra'] + wt['L_shift'] + wt['L_corr']
    if coef > 0:
        total = total + wt['L_sub_alignsep'] + wt['L_sub_subort']
    if lam_norm > 0:
        total = total + wt['L_norm']
    return total, raw, wt, diag
