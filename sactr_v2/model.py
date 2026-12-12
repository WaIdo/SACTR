"""SACTR v2 network (spec sections A-F)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sactr_v2 import REPO_ROOT  # noqa: F401
from resnet import resnet50
from mfa import MFA_block, weights_init_kaiming, weights_init_classifier
from sactr_v2.modules import CrossTokenMixerV2, CrossTokenQueryV2, ShiftExpandV2
from sactr_v2.losses import XRAv2, CenterBank


class Stem(nn.Module):
    """conv1/bn1/relu/maxpool of its own resnet50 (one stem per modality)."""

    def __init__(self, pretrained):
        super().__init__()
        r = resnet50(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool

    def forward(self, x):
        return self.maxpool(self.relu(self.bn1(self.conv1(x))))


class Trunk(nn.Module):
    """Shared layer1-4 from a third resnet50 copy (shared by both modalities)."""

    def __init__(self, pretrained):
        super().__init__()
        r = resnet50(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4


class SACTRv2(nn.Module):
    C = 1024
    D = 2048

    def __init__(self, n_class, pretrained=True, use_mfa=True, use_ctm_attn=True, use_ctq=True,
                 stopgrad=True, delta=0.2, m_shift=3, d_attn=128, lam_attn=0.2, alpha=0.2,
                 use_xra=True, lam_sr=0.5, lam_cr=1.0, beta=0.2, xra_detach_target=True, eta=0.95,
                 bridge_detach_input=False, aux_scale=1.0):
        super().__init__()
        C, D = self.C, self.D
        self.use_mfa, self.use_ctm_attn, self.use_ctq = use_mfa, use_ctm_attn, use_ctq
        self.stopgrad, self.delta, self.m_shift, self.use_xra = stopgrad, delta, m_shift, use_xra
        # True: CTM/CTQ/XRA read F3 without sending gradients back into the backbone
        self.bridge_detach_input = bool(bridge_detach_input)
        # scale on the logits of the auxiliary head; e_ctm has unit norm, so with scale 1 the
        # logits are bounded by the class-weight norms and the auxiliary loss stays near chance
        self.aux_scale = float(aux_scale)
        # A. backbone
        self.stem_a = Stem(pretrained)
        self.stem_b = Stem(pretrained)
        self.trunk = Trunk(pretrained)
        if use_mfa:
            self.MFA1 = MFA_block(256, 64, 0)
            self.MFA2 = MFA_block(512, 256, 1)
            self.MFA3 = MFA_block(1024, 512, 1)
        # B / C. bridge
        self.ctm = CrossTokenMixerV2(C, d_attn, lam_attn, alpha) if use_ctm_attn else None
        if use_ctq:
            self.ctq_a = CrossTokenQueryV2(C, d_attn)
            self.ctq_b = CrossTokenQueryV2(C, d_attn)
        # D. residual descriptor
        if delta != 0:
            self.W_p = nn.Linear(C, D, bias=False)
            self.W_p.apply(weights_init_classifier)
            self.bn_p = nn.BatchNorm1d(D)
            self.bn_p.apply(weights_init_kaiming)
            self.cls_ctm = nn.Linear(D, n_class, bias=False)
        # E. ShiftExpand + BNNeck + classifier
        self.shift = ShiftExpandV2(D, m_shift) if m_shift > 0 else None
        self.bottleneck = nn.BatchNorm1d(D)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.classifier = nn.Linear(D, n_class, bias=False)
        self.classifier.apply(weights_init_classifier)
        # training-only
        self.xra = XRAv2(C, lam_sr, lam_cr, beta, xra_detach_target) if use_xra else None
        self.centers = CenterBank(n_class, D, eta) if m_shift > 0 else None

    # ------------------------------------------------------------ shared pieces
    def _stage123(self, x):
        t = self.trunk
        x_ = x
        for k, layer in ((1, t.layer1), (2, t.layer2), (3, t.layer3)):
            y = layer(x_)
            x_ = getattr(self, 'MFA%d' % k)(y, x_) if self.use_mfa else y
        return x_

    def _descriptor(self, f3, f_ref):
        e_base = F.adaptive_avg_pool2d(self.trunk.layer4(f3), 1).flatten(1)
        e_ctm = None
        if self.delta != 0:
            src = f_ref.detach() if self.stopgrad else f_ref
            pooled = F.adaptive_avg_pool2d(src, 1).flatten(1)
            e_ctm = F.normalize(self.bn_p(self.W_p(pooled)), dim=1)
            e = e_base + self.delta * e_ctm
        else:
            e = e_base
        return e_base, e_ctm, e

    def _expand(self, e):
        if self.shift is not None:
            views, delta, mu, e_id = self.shift(e)
        else:
            views, delta, mu, e_id = None, None, None, e
        return views, delta, mu, e_id

    # ------------------------------------------------------------ training forward
    def forward(self, x_a, x_b):
        b = x_a.size(0)
        x = torch.cat([self.stem_a(x_a), self.stem_b(x_b)], dim=0)
        f3 = self._stage123(x)
        f3_a, f3_b = f3[:b], f3[b:]
        out = {'grid': tuple(f3.shape[2:]), 'A_ab': None, 'A_ba': None}
        b3_a, b3_b = (f3_a.detach(), f3_b.detach()) if self.bridge_detach_input else (f3_a, f3_b)
        if self.ctm is not None:
            fm_a, fm_b, a_ab, a_ba = self.ctm(b3_a, b3_b)
            out['A_ab'], out['A_ba'] = a_ab, a_ba
        else:
            fm_a, fm_b = b3_a, b3_b
        if self.use_ctq:
            fr_a = self.ctq_a(fm_b, fm_a)
            fr_b = self.ctq_b(fr_a, fm_b)
        else:
            fr_a, fr_b = fm_a, fm_b
        f_ref = torch.cat([fr_a, fr_b], dim=0)
        e_base, e_ctm, e = self._descriptor(f3, f_ref)  # stage 4 receives original F3
        views, delta, mu, e_id = self._expand(e)
        out.update(F3=f3, F_ref_a=fr_a, F_ref_b=fr_b, e_base=e_base, e_ctm=e_ctm, e=e,
                   views=views, delta=delta, mu=mu, e_id=e_id,
                   logits=self.classifier(self.bottleneck(e_id)),
                   logits_aux=self.aux_scale * self.cls_ctm(e_ctm) if e_ctm is not None else None)
        out['L_xra'] = None
        if self.xra is not None and self.training:
            out['L_xra'], out['xra_diag'] = self.xra(fr_a, fr_b)
        return out

    # ------------------------------------------------------------ inference
    def extract(self, x, stream, infer_bridge='bypass'):
        """Single-modality batch of stream 'a' or 'b'. Returns (f_main, f_bn[, f_exp])."""
        stem = self.stem_a if stream == 'a' else self.stem_b
        f3 = self._stage123(stem(x))
        if infer_bridge == 'bypass':
            f_ref = f3
        elif infer_bridge == 'self':
            f_mix = self.ctm.self_forward(f3, stream) if self.ctm is not None else f3
            if self.use_ctq:
                ctq = self.ctq_a if stream == 'a' else self.ctq_b
                f_ref = ctq(f_mix, f_mix)
            else:
                f_ref = f_mix
        else:
            raise ValueError(infer_bridge)
        _, _, e = self._descriptor(f3, f_ref)
        views, _, _, e_id = self._expand(e)
        f_main = F.normalize(e, dim=1)
        f_bn = F.normalize(self.bottleneck(e_id), dim=1)
        if views is None:
            return f_main, f_bn
        f_exp = F.normalize(torch.cat([e] + [views[:, k] for k in range(views.size(1))], dim=1), dim=1)
        return f_main, f_bn, f_exp

    # ------------------------------------------------------------ bookkeeping
    def param_groups_for_count(self):
        def cnt(mods):
            return sum(p.numel() for m in mods if m is not None for p in m.parameters())
        g = {
            'backbone (stems+trunk)': cnt([self.stem_a, self.stem_b, self.trunk]),
            'MFA': cnt([getattr(self, 'MFA%d' % k, None) for k in (1, 2, 3)]),
            'CTM': cnt([self.ctm]),
            'CTQ (both)': cnt([getattr(self, 'ctq_a', None), getattr(self, 'ctq_b', None)]),
            'XRA': cnt([self.xra]),
            'ShiftExpand': cnt([self.shift]),
            'W_p+BN': cnt([getattr(self, 'W_p', None), getattr(self, 'bn_p', None)]),
            'classifiers': cnt([self.classifier, getattr(self, 'cls_ctm', None)]),
            'BNNeck': cnt([self.bottleneck]),
        }
        g['total'] = sum(p.numel() for p in self.parameters())
        return g
