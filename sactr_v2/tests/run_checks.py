"""CPU checks for SACTR. Usage: python sactr_v2/tests/run_checks.py [--only 1,2,...]"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(os.path.dirname(_HERE))
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sactr_v2.train import build_parser, build_model  # noqa: E402
from sactr_v2.losses import compute_losses, ses_terms, locality_terms, BatchHardTriplet  # noqa: E402
from sactr_v2 import evaluate as ev  # noqa: E402

DATA_ROOT = os.environ.get('SACTR_DATA_ROOT', './CMshipReID-dataset')
SCRATCH = os.environ.get('SACTR_SCRATCH', os.path.join(os.path.dirname(os.path.abspath(__file__)), '_scratch'))
os.makedirs(SCRATCH, exist_ok=True)
# 112x112 gives a 7x7 stage-3 grid; PNL in mfa.py reshapes
# [B, C/2, S] as [B, C, -1], which fails for odd S=49. 128x128 (8x8 grid) is used instead.
P, K, HW, NCLS = 2, 2, 128, 10
RESULTS = []


def report(idx, name, ok, extra=''):
    tag = 'PASS' if ok else 'FAIL'
    RESULTS.append((idx, tag))
    print('[{}] check {} {}{}'.format(tag, idx, name, (' :: ' + extra) if extra else ''), flush=True)


def make_args(extra=()):
    a = build_parser().parse_args(['--no_pretrained', '--device', 'cpu', '--P', str(P), '--K', str(K)] + list(extra))
    if a.r is None:
        a.r = a.M
    return a


def make_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    xa = torch.randn(P * K, 3, HW, HW, generator=g)
    xb = torch.randn(P * K, 3, HW, HW, generator=g)
    ya = torch.arange(P).repeat_interleave(K)
    return xa, xb, torch.cat([ya, ya]).long()


def forward_losses(model, args, epoch=10, seed=0):
    xa, xb, y = make_batch(seed)
    model.train()
    out = model(xa, xb)
    trip = BatchHardTriplet(margin=args.margin, normalize=args.tri_norm)
    total, raw, wt, diag = compute_losses(model, out, y, epoch, args, trip)
    return out, total, raw, wt, diag


def gnorm(t, params):
    gs = torch.autograd.grad(t, params, retain_graph=True, allow_unused=True)
    nn = [None if g is None else float(g.norm()) for g in gs]
    tot = float(np.sqrt(sum(x ** 2 for x in nn if x is not None)))
    return tot, sum(x is None for x in nn), sum(x is not None and x > 0 for x in nn), len(nn)


def check1(model, args):
    out, total, raw, wt, diag = forward_losses(model, args)
    total.backward()
    vals = {k: float(v.detach()) for k, v in raw.items()}
    vals['total'] = float(total)
    ok = all(np.isfinite(v) for v in vals.values()) and wt['L_sub_alignsep'].requires_grad
    report(1, 'forward+backward, all terms finite', ok, json.dumps({k: round(v, 6) for k, v in vals.items()}))
    model.zero_grad(set_to_none=True)


def check2(model, args):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=5e-4)
    ids = {id(p) for g in opt.param_groups for p in g['params']}
    mods = {'ctm': model.ctm, 'ctq_a': model.ctq_a, 'ctq_b': model.ctq_b, 'xra': model.xra,
            'shift': model.shift, 'W_p': model.W_p, 'bn_p': model.bn_p, 'classifier': model.classifier,
            'cls_ctm': model.cls_ctm}
    missing = {k: sum(id(p) not in ids for p in m.parameters()) for k, m in mods.items()}
    counts = {k: sum(1 for _ in m.parameters()) for k, m in mods.items()}
    ok = all(v == 0 for v in missing.values()) and all(c > 0 for c in counts.values())
    report(2, 'module params in optimizer', ok, 'missing={} n_tensors={}'.format(missing, counts))


def check3(model, args):
    out, total, raw, wt, diag = forward_losses(model, args, seed=1)
    ctm_p = list(model.ctm.parameters())
    ctq_p = list(model.ctq_a.parameters()) + list(model.ctq_b.parameters())
    qk = [model.ctm.q_a.weight, model.ctm.k_a.weight, model.ctm.q_b.weight, model.ctm.k_b.weight]
    r = {}
    r['idtri_ctm'] = gnorm(raw['L_id'] + raw['L_tri'], ctm_p)
    r['idtri_ctq'] = gnorm(raw['L_id'] + raw['L_tri'], ctq_p)
    r['loc_qk'] = gnorm(raw['L_loc'], qk)
    r['xra_ctm'] = gnorm(raw['L_xra'], ctm_p)
    r['xra_ctq'] = gnorm(raw['L_xra'], ctq_p)
    r['aux_Wp'] = gnorm(raw['L_aux'], [model.W_p.weight])
    r['aux_ctm'] = gnorm(raw['L_aux'], ctm_p)
    for k, v in r.items():
        print('    {:10s} norm={:.6e} n_none={} n_nonzero={} n_params={}'.format(k, *v))
    ok = (r['idtri_ctm'][2] == 0 and r['idtri_ctq'][2] == 0
          and r['loc_qk'][2] == len(qk)
          and r['xra_ctm'][2] == len(ctm_p) and r['xra_ctq'][2] == len(ctq_p)
          and r['aux_Wp'][0] > 0 and r['aux_ctm'][2] == 0)
    args_ns = make_args(['--no_stopgrad'])
    torch.manual_seed(0)
    m2 = build_model(args_ns, NCLS)
    out2, _, raw2, _, _ = forward_losses(m2, args_ns, seed=1)
    r2 = gnorm(raw2['L_id'], list(m2.ctm.parameters()))
    print('    no_stopgrad id_ctm norm={:.6e} n_none={} n_nonzero={} n_params={}'.format(*r2))
    ok = ok and r2[0] > 0
    report(3, 'gradient routing', ok)


def check4(model, args):
    out, total, raw, wt, diag = forward_losses(model, args, seed=2)
    h, w = out['grid']
    lloc, d = locality_terms(out['A_ab'], out['A_ba'], h, w, args.r_loc)
    ref = 1 - 0.5 * (d['rho_ab'] + d['rho_ba'])
    err = abs(float(lloc) - ref)
    report(4, 'L_loc == 1 - mean(rho)', err < 1e-6,
           'grid={}x{} L_loc={:.8f} 1-mean(rho)={:.8f} |diff|={:.2e} entropy_ab={:.4f}'.format(
               h, w, float(lloc), ref, err, d['entropy_ab']))


def check5(model, args):
    torch.manual_seed(5)
    from sactr_v2.modules import ShiftExpandV2
    se = ShiftExpandV2(2048, 3)
    # gates keep their random default PyTorch initialisation
    e = torch.randn(2 * P * K, 2048)
    _, delta, _, _ = se(e)
    y = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    _, d2, _ = ses_terms(delta, se.U_dir, y, P * K, r=3, svd_eps=1e-6)
    off = d2[~torch.eye(len(y), dtype=torch.bool)]
    mx = float(off.detach().abs().max())
    ok_a = mx < 1e-5
    q, _ = torch.linalg.qr(torch.randn(2048, 3, dtype=torch.float64))
    with torch.no_grad():
        se.U_dir.copy_(q.t().float())
    _, delta, _, _ = se(e)
    _, d2b, _ = ses_terms(delta, se.U_dir, y, P * K, r=2, svd_eps=1e-6)
    offb = d2b[~torch.eye(len(y), dtype=torch.bool)]
    dist = torch.minimum(offb.abs(), (offb - 2).abs())
    ok_b = float(dist.max()) < 1e-3
    report(5, 'SES d2 sanity', ok_a and ok_b,
           'r=M=3 max|d2|={:.3e}; M=3,r=2 orthonormal: d2 values={} max dist to {{0,2}}={:.3e} '
           'delta range=[{:.3f},{:.3f}]'.format(mx, sorted(set(np.round(offb.detach().numpy(), 6).tolist())),
                                                 float(dist.max()), float(delta.min()), float(delta.max())))


def check6(model, args):
    model.eval()
    xa, _, _ = make_batch(3)
    msgs, ok = [], True
    with torch.no_grad():
        for mode in ('bypass', 'self'):
            for stream in ('a', 'b'):
                fs = model.extract(xa, stream, mode)
                dims = [f.shape[1] for f in fs]
                nerr = max(float((f.norm(dim=1) - 1).abs().max()) for f in fs)
                ok = ok and dims == [2048, 2048, (args.M + 1) * 2048] and nerr < 1e-5
                msgs.append('{}/{} dims={} max|norm-1|={:.1e}'.format(mode, stream, dims, nerr))
    report(6, 'eval descriptors', ok, '; '.join(msgs))


def check7(args):
    torch.manual_seed(0)
    m = build_model(args, 100)
    g = m.param_groups_for_count()
    print('    {:24s} {:>10s}'.format('component', 'params (M)'))
    for k, v in g.items():
        print('    {:24s} {:10.4f}'.format(k, v / 1e6))
    parts = sum(v for k, v in g.items() if k != 'total')
    report(7, 'parameter table', parts == g['total'], 'sum of parts={} total={}'.format(parts, g['total']))


def reference_block(dist_mats, query_label, gall_label, gall_cam, args, cmship_config):
    """Evaluation block of the previous release (train.py, test_cmship), comments removed.
    Check 8 compares it with sactr_v2/evaluate.py."""
    from utils import sample_gallery_k_per_id_per_cam, apply_eval_level
    from cmship_dataset import build_cmship_shot_subsets
    from eval_metrics import eval_regdb
    use_gallery_sampling = args.gallery_shot_per_cam > 0
    repeats = args.gallery_repeats if use_gallery_sampling else 1
    shot_agg = None
    shot_order = None
    effective_shot_list = cmship_config['shots']
    for rep in range(repeats):
        if use_gallery_sampling:
            sel = sample_gallery_k_per_id_per_cam(
                gall_label, gall_cam, k=args.gallery_shot_per_cam,
                seed=args.gallery_seed + rep)
        else:
            sel = np.arange(len(gall_label))
        dist_sum = sum(mat[:, sel] for mat in dist_mats)
        gall_label_sel = gall_label[sel]
        gall_cam_sel = gall_cam[sel]
        shot_indices = build_cmship_shot_subsets(
            gall_label_sel,
            effective_shot_list if not use_gallery_sampling else ['multi'])
        if shot_order is None:
            shot_order = list(shot_indices.keys())
            shot_agg = {
                name: {'cmc': None, 'mAP': 0.0, 'mINP': 0.0,
                       'rank1_list': [], 'mAP_list': [], 'mINP_list': []}
                for name in shot_order
            }
        for shot_name, indices in shot_indices.items():
            dist_subset = dist_sum[:, indices]
            g_label_subset = gall_label_sel[indices]
            g_cam_subset = gall_cam_sel[indices]
            dist_subset, g_label_subset, g_cam_subset = apply_eval_level(
                dist_subset, g_label_subset, g_cam_subset, args.eval_level)
            cmc, mAP, mINP = eval_regdb(-dist_subset, query_label, g_label_subset)
            stats = shot_agg[shot_name]
            if stats['cmc'] is None:
                stats['cmc'] = cmc
            else:
                stats['cmc'] += cmc
            stats['mAP'] += mAP
            stats['mINP'] += mINP
            stats['rank1_list'].append(cmc[0])
            stats['mAP_list'].append(mAP)
            stats['mINP_list'].append(mINP)
    shot_metrics = []
    for shot_name in shot_order:
        shot_data = shot_agg[shot_name]
        cmc_avg = shot_data['cmc'] / repeats
        mAP_avg = shot_data['mAP'] / repeats
        mINP_avg = shot_data['mINP'] / repeats
        shot_entry = {'name': shot_name, 'cmc': cmc_avg, 'mAP': mAP_avg, 'mINP': mINP_avg}
        shot_metrics.append(shot_entry)
    return shot_metrics


def check8():
    if not os.path.isdir(DATA_ROOT):
        print('[SKIP] check 8 protocol equivalence (dataset not mounted)')
        RESULTS.append((8, 'SKIP'))
        return
    from cmship_dataset import resolve_image_root, read_id_file, resolve_modality, parse_shot_list
    root = resolve_image_root(DATA_ROOT)
    test_ids = read_id_file(os.path.join(DATA_ROOT, 'exp'), 'test')
    qm, gm = resolve_modality('vis'), resolve_modality('tir')
    (qimg, qlab, qcam), (gimg, glab, gcam) = ev.build_eval_lists(root, qm, gm, test_ids)
    rng = np.random.RandomState(0)
    mats = [rng.randn(len(qlab), len(glab)) for _ in range(3)]
    ns = argparse.Namespace(gallery_shot_per_cam=1, gallery_repeats=10, gallery_seed=0, eval_level='image')
    cfg = {'shots': parse_shot_list('multi,1,3,5,10')}
    leg = reference_block(mats, qlab, glab, gcam, ns, cfg)[0]
    new = ev.protocol_metrics(sum(mats), qlab, qcam, glab, gcam, 1, 10, 0, 'image')
    dc = float(np.abs(leg['cmc'] - new['cmc']).max())
    dm = abs(leg['mAP'] - new['mAP'])
    report(8, 'protocol equivalence vis->tir', dc < 1e-12 and dm < 1e-12,
           'nq={} ng={} ids={} reference R1={:.6f} mAP={:.6f} | new R1={:.6f} mAP={:.6f} | max|dCMC|={:.1e} |dmAP|={:.1e}'
           .format(len(qlab), len(glab), len(set(qlab.tolist())), leg['cmc'][0], leg['mAP'], new['R1'],
                   new['mAP'], dc, dm))


def check9():
    if not os.path.isdir(DATA_ROOT):
        print('[SKIP] check 9 tiny real-data run (dataset not mounted)')
        RESULTS.append((9, 'SKIP'))
        return
    out = os.path.join(SCRATCH, 'tiny_run')
    if os.path.isdir(out):
        for f in os.listdir(out):
            os.remove(os.path.join(out, f))
    cmd = [sys.executable, os.path.join(_CODE, 'sactr_v2', 'train.py'), '--cmship-root', DATA_ROOT,
           '--modal-a', 'vis', '--modal-b', 'tir', '--no_pretrained', '--max_iters', '2', '--epochs', '1',
           '--eval_max_images', '48', '--device', 'cpu', '--workers', '0', '--save_features', '--out', out]
    print('    cmd: ' + ' '.join("'{}'".format(c) if ' ' in c else c for c in cmd))
    log = os.path.join(SCRATCH, 'tiny_run.log')
    with open(log, 'w') as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    need = ['args.json', 'train_log.jsonl', 'metrics.jsonl', 'last.pt', 'features_last.npz',
            'per_query_last.npz', 'DONE']
    present = {n: os.path.isfile(os.path.join(out, n)) for n in need}
    done = open(os.path.join(out, 'DONE')).read().strip() if present['DONE'] else None
    report(9, 'tiny real-data run', rc == 0 and all(present.values()) and done == '0',
           'rc={} DONE={} files={} log={}'.format(rc, done, present, log))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='1,2,3,4,5,6,7,8,9')
    only = {int(x) for x in ap.parse_args().only.split(',')}
    torch.manual_seed(0)
    args = make_args()
    model = build_model(args, NCLS) if only & {1, 2, 3, 4, 6} else None
    for i, fn in ((1, check1), (2, check2), (3, check3), (4, check4), (5, check5), (6, check6)):
        if i in only:
            fn(model, args)
    if 7 in only:
        check7(args)
    if 8 in only:
        check8()
    if 9 in only:
        check9()
    print('SUMMARY: ' + ' '.join('{}:{}'.format(i, t) for i, t in RESULTS))


if __name__ == '__main__':
    main()
