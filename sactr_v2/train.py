"""SACTR training and evaluation entry point.

Run from anywhere:  python sactr_v2/train.py --cmship-root ... --out ...
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _HERE]  # import package modules as sactr_v2.*
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.utils.data as data  # noqa: E402
import torchvision.transforms as transforms  # noqa: E402

from sactr_v2.model import SACTRv2  # noqa: E402
from sactr_v2.losses import compute_losses, BatchHardTriplet  # noqa: E402
from sactr_v2 import evaluate as ev  # noqa: E402
from data_loader import CMShipData  # noqa: E402
from utils import IdentitySampler, GenIdx, set_seed  # noqa: E402
from random_erasing import RandomErasing  # noqa: E402
from cmship_dataset import (resolve_modality, resolve_image_root, read_id_file,  # noqa: E402
                            parse_direction_tokens, format_direction)

NONFINITE_ABORT = 50


class NonFiniteAbort(Exception):
    pass


def build_parser():
    p = argparse.ArgumentParser(description='SACTR training')
    # data
    p.add_argument('--cmship-root', default='./CMshipReID-dataset', type=str)
    p.add_argument('--modal-a', default='vis', type=str)
    p.add_argument('--modal-b', default='nir', type=str)
    p.add_argument('--img_w', default=144, type=int)
    p.add_argument('--img_h', default=384, type=int)
    p.add_argument('--erasing_p', default=0.5, type=float)
    p.add_argument('--cmship-random-split', default='off', choices=['off', 'on'])
    p.add_argument('--eval-directions', default='forward,backward', type=str)
    p.add_argument('--P', '--batch-size', dest='P', default=6, type=int, help='identities per batch')
    p.add_argument('--K', '--num_pos', dest='K', default=4, type=int, help='images per identity per stream')
    p.add_argument('--test-batch', default=4, type=int)
    p.add_argument('--workers', default=4, type=int)
    # optimisation
    p.add_argument('--lr', default=1e-3, type=float)
    p.add_argument('--adam-beta1', default=0.9, type=float)
    p.add_argument('--adam-beta2', default=0.999, type=float)
    p.add_argument('--weight-decay', default=5e-4, type=float)
    p.add_argument('--warmup_epochs', default=10, type=int)
    p.add_argument('--lr_steps', default=[40, 70], type=int, nargs='*')
    p.add_argument('--epochs', default=90, type=int)
    p.add_argument('--seed', default=0, type=int)
    # model
    p.add_argument('--no_mfa', action='store_true')
    p.add_argument('--no_ctm_attn', action='store_true')
    p.add_argument('--no_ctq', action='store_true')
    p.add_argument('--no_stopgrad', action='store_true')
    p.add_argument('--d_attn', default=128, type=int)
    p.add_argument('--lam_attn', default=0.2, type=float)
    p.add_argument('--alpha', default=0.2, type=float)
    p.add_argument('--delta', default=0.2, type=float)
    p.add_argument('--M', default=3, type=int)
    # losses
    p.add_argument('--lam_aux', default=0.5, type=float)
    p.add_argument('--margin', default=0.3, type=float)
    p.add_argument('--tri_norm', default=0, type=int, choices=[0, 1],
                   help='1 = L2-normalise descriptors before the triplet distance')
    p.add_argument('--tri_on', default='rand_shift', choices=['rand_shift', 'center', 'id'])
    p.add_argument('--r_loc', default=3, type=int)
    p.add_argument('--lam_loc', default=0.05, type=float)
    p.add_argument('--no_xra', action='store_true')
    p.add_argument('--xra_detach_target', default=True, action=argparse.BooleanOptionalAction,
                   help='hold the XRA reconstruction targets constant (stop-gradient), Eqs. (8)-(9)')
    p.add_argument('--aux_scale', default=1.0, type=float,
                   help='scale on the auxiliary-head logits computed from the unit-norm e_ctm')
    p.add_argument('--bridge_detach_input', action='store_true',
                   help='CTM/CTQ/XRA read F3 without sending gradients back into the backbone')
    p.add_argument('--lam_sr', default=0.5, type=float)
    p.add_argument('--lam_cr', default=1.0, type=float)
    p.add_argument('--beta', default=0.2, type=float)
    p.add_argument('--eta', default=0.95, type=float)
    p.add_argument('--gamma', default=0.05, type=float)
    p.add_argument('--lam_corr', default=0.05, type=float)
    p.add_argument('--gram_form', default='signed', choices=['signed', 'abs', 'sqcos'])
    p.add_argument('--lam_norm', default=0.0, type=float,
                   help='control: weight of mean ||e||^2 (not part of the method)')
    p.add_argument('--lam_sub', default=0.5, type=float)
    p.add_argument('--r', default=None, type=int, help='SES rank (default = M)')
    p.add_argument('--svd_eps', default=1e-6, type=float)
    p.add_argument('--m_s', default=0.2, type=float)
    p.add_argument('--no_subort', action='store_true')
    p.add_argument('--no_align', action='store_true')
    p.add_argument('--no_sep', action='store_true')
    p.add_argument('--no_ses', action='store_true')
    p.add_argument('--ses_off_epochs', default=5, type=int)
    p.add_argument('--ses_ramp_epochs', default=3, type=int)
    # evaluation
    p.add_argument('--eval_every', default=1, type=int)
    p.add_argument('--gallery_shot_per_cam', default=1, type=int)
    p.add_argument('--gallery_repeats', default=10, type=int)
    p.add_argument('--gallery_seed', default=0, type=int)
    p.add_argument('--eval_level', default='image', choices=['image', 'id'])
    # debug / io
    p.add_argument('--no_pretrained', action='store_true')
    p.add_argument('--max_iters', default=0, type=int, help='0 = full epoch')
    p.add_argument('--eval_max_images', default=0, type=int, help='0 = all images')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', choices=['cpu', 'cuda'])
    p.add_argument('--save_features', action='store_true', help='write features_last.npz at the final epoch')
    p.add_argument('--init_ckpt', default='', type=str,
                   help='initialise from a checkpoint of another dataset; identity classifiers are skipped')
    p.add_argument('--out', default='runs_v2/default', type=str)
    return p


def lr_factor(epoch, args):
    f = (epoch + 1) / float(args.warmup_epochs) if epoch < args.warmup_epochs else 1.0
    for s in args.lr_steps:
        if epoch >= s:
            f *= 0.1
    return f


def build_transforms(args):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform_cmship = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((int(args.img_h * 1.1), int(args.img_w * 1.1))),
        transforms.RandomCrop((args.img_h, args.img_w)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        normalize,
        RandomErasing(probability = args.erasing_p, sl = 0.02, sh = 0.4, r1 = 0.3, mean=[0.485, 0.456, 0.406]),
    ])
    transform_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((args.img_h, args.img_w)),
        transforms.ToTensor(),
        normalize,
    ])
    return transform_cmship, transform_test


def build_model(args, n_class):
    return SACTRv2(
        n_class, pretrained=not args.no_pretrained, use_mfa=not args.no_mfa,
        use_ctm_attn=not args.no_ctm_attn, use_ctq=not args.no_ctq, stopgrad=not args.no_stopgrad,
        delta=args.delta, m_shift=args.M, d_attn=args.d_attn, lam_attn=args.lam_attn, alpha=args.alpha,
        use_xra=not args.no_xra, lam_sr=args.lam_sr, lam_cr=args.lam_cr, beta=args.beta,
        xra_detach_target=args.xra_detach_target, eta=args.eta,
        bridge_detach_input=args.bridge_detach_input, aux_scale=args.aux_scale)


def load_init(model, path):
    """Copy every tensor with the same name and shape, except the identity classifiers."""
    src = torch.load(path, map_location='cpu', weights_only=False)['model']
    cur = model.state_dict()
    take = {k: v for k, v in src.items()
            if not k.startswith(('classifier.', 'cls_ctm.')) and k in cur and cur[k].shape == v.shape}
    model.load_state_dict(take, strict=False)
    print('[init] {} of {} tensors from {}; not initialised: {}'.format(
        len(take), len(cur), path, sorted(set(cur) - set(take))[:12]), flush=True)


def shift_params(model):
    return list(model.shift.parameters()) if model.shift is not None else []


GRAD_TERMS = ['L_id', 'L_aux', 'L_tri', 'L_shift', 'L_corr', 'L_sub_alignsep', 'L_sub_subort']


def grad_diagnostics(model, out, wt):
    """L2 norm of d(weighted term)/d(e) and d(weighted term)/d(ShiftExpand params)."""
    res = {}
    sp = shift_params(model)
    for name in GRAD_TERMS:
        t = wt[name]
        if not torch.is_tensor(t) or not t.requires_grad:
            res['gnorm_e_' + name] = 0.0
            res['gnorm_shift_' + name] = 0.0
            continue
        ge = torch.autograd.grad(t, [out['e']], retain_graph=True, allow_unused=True)[0]
        res['gnorm_e_' + name] = float(ge.norm()) if ge is not None else 0.0
        if sp:
            gs = torch.autograd.grad(t, sp, retain_graph=True, allow_unused=True)
            sq = sum(float(g.pow(2).sum()) for g in gs if g is not None)
            res['gnorm_shift_' + name] = math.sqrt(sq)
        else:
            res['gnorm_shift_' + name] = 0.0
    return res


def dir_tag(q, g):
    return '{}2{}'.format(q, g)


def evaluate_epoch(model, args, eval_sets, stream_of, directions, device, epoch, final, out_dir):
    modes = ['bypass'] if (args.no_ctm_attn and args.no_ctq) else ['bypass', 'self']
    feats_cache = {}
    records, feat_dump, pq_dump = [], {}, {}
    for mode in modes:
        for modal, (ds, paths, labels, cams) in eval_sets.items():
            feats_cache[(modal, mode)] = ev.extract_features(model, ds, stream_of[modal], mode, device,
                                                             args.test_batch, 0)
    for (qm, gm) in directions:
        _, qpaths, qlab, qcam = eval_sets[qm]
        _, gpaths, glab, gcam = eval_sets[gm]
        for mode in modes:
            fq, fg = feats_cache[(qm, mode)], feats_cache[(gm, mode)]
            fq, qlab_p, qcam_p = ev.multi_query_off(fq, qlab, qcam)
            S = ev.score_matrix(fq, fg)
            res = ev.protocol_metrics(S, qlab_p, qcam_p, glab, gcam, args.gallery_shot_per_cam,
                                      args.gallery_repeats, args.gallery_seed, args.eval_level,
                                      return_per_query=final)
            rec = {'epoch': epoch, 'direction': format_direction(qm, gm), 'infer_bridge': mode}
            rec.update({k: v for k, v in res.items() if k not in ('cmc', 'per_query')})
            records.append(rec)
            if final:
                tag = '{}_{}'.format(dir_tag(qm, gm), mode)
                names = ['f_main', 'f_bn', 'f_exp']
                for i, f in enumerate(fq):
                    feat_dump['{}_query_{}'.format(tag, names[i])] = f.astype(np.float32)
                for i, f in enumerate(fg):
                    feat_dump['{}_gallery_{}'.format(tag, names[i])] = f.astype(np.float32)
                feat_dump[tag + '_query_labels'] = qlab_p
                feat_dump[tag + '_gallery_labels'] = glab
                feat_dump[tag + '_query_paths'] = np.array(qpaths)
                feat_dump[tag + '_gallery_paths'] = np.array(gpaths)
                pq = res['per_query']
                for r, rep in enumerate(pq['reps']):
                    pq_dump['{}_rep{}_gallery_idx'.format(tag, r)] = rep['sel']
                    pq_dump['{}_rep{}_first_correct_rank'.format(tag, r)] = rep['rank']
                    pq_dump['{}_rep{}_ap'.format(tag, r)] = rep['ap']
                pq_dump[tag + '_full_first_correct_rank'] = pq['full_rank']
                pq_dump[tag + '_full_ap'] = pq['full_ap']
                pq_dump[tag + '_query_labels'] = qlab_p
                pq_dump[tag + '_query_paths'] = np.array(qpaths)
                pq_dump[tag + '_gallery_labels'] = glab
                pq_dump[tag + '_gallery_paths'] = np.array(gpaths)
    with open(os.path.join(out_dir, 'metrics.jsonl'), 'a') as f:
        for rec in records:
            f.write(json.dumps(rec) + '\n')
            print('[eval] ep{} {} {}: R1={:.4f} R5={:.4f} R10={:.4f} mAP={:.4f} | full R1={:.4f} mAP={:.4f}'
                  .format(epoch, rec['direction'], rec['infer_bridge'], rec['R1'], rec['R5'], rec['R10'],
                          rec['mAP'], rec['full_R1'], rec['full_mAP']), flush=True)
    if final:
        if args.save_features:
            np.savez(os.path.join(out_dir, 'features_last.npz'), **feat_dump)
        np.savez(os.path.join(out_dir, 'per_query_last.npz'), **pq_dump)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    if args.r is None:
        args.r = args.M
    # the default 144x384 is replaced by the 224x224 input of the paper
    if args.img_w == 144 and args.img_h == 384:
        args.img_w = 224
        args.img_h = 224
    set_seed(args.seed)
    device = torch.device(args.device)

    # ---- data
    data_path = resolve_image_root(args.cmship_root)
    exp_root = os.path.join(args.cmship_root, 'exp')
    root_base = os.path.basename(os.path.normpath(args.cmship_root)).lower()
    data_base = os.path.basename(os.path.normpath(data_path)).lower()
    variant = None
    if 'tri-band' in root_base or 'triband' in root_base or 'tri-band' in data_base:
        variant = 'triband'
    elif 'vais' in root_base or 'vais' in data_base:
        variant = 'vais'
    if args.cmship_random_split == 'on':
        available_ids = read_id_file(exp_root, 'available')
        n_train = len(read_id_file(exp_root, 'train'))
        n_val = len(read_id_file(exp_root, 'val'))
        n_test = len(read_id_file(exp_root, 'test'))
        all_ids = sorted(available_ids)
        if n_train + n_val + n_test > len(all_ids):
            raise ValueError('Requested random split sizes exceed available IDs.')
        rng = np.random.RandomState(args.seed)
        perm = rng.permutation(len(all_ids))
        train_ids = [all_ids[i] for i in perm[:n_train]]
        val_ids = [all_ids[i] for i in perm[n_train:n_train + n_val]]
        test_ids = [all_ids[i] for i in perm[n_train + n_val:n_train + n_val + n_test]]
    else:
        train_ids = read_id_file(exp_root, 'train')
        val_ids = read_id_file(exp_root, 'val')
        test_ids = read_id_file(exp_root, 'test')
    train_ids_all = sorted(set(train_ids + val_ids))
    modal_a = resolve_modality(args.modal_a)
    modal_b = resolve_modality(args.modal_b)
    transform_cmship, transform_test = build_transforms(args)
    trainset = CMShipData(data_path, modal_a, modal_b, train_ids_all, transform=transform_cmship)
    color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)
    n_class = len(np.unique(trainset.train_color_label))
    directions = parse_direction_tokens(args.eval_directions, modal_a, modal_b)
    stream_of = {modal_a: 'a', modal_b: 'b'}

    args_dump = dict(vars(args))
    args_dump.update({'_resolved_image_root': data_path, '_dataset_variant': variant, '_n_class': n_class,
                      '_modal_a': modal_a, '_modal_b': modal_b, '_directions': directions})
    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(args_dump, f, indent=2)
    print('n_class={} train imgs a={} b={} variant={}'.format(
        n_class, len(trainset.train_color_label), len(trainset.train_thermal_label), variant), flush=True)

    # ---- evaluation sets (images cached once)
    eval_sets = {}
    for (qm, gm) in directions:
        lists = ev.build_eval_lists(data_path, qm, gm, test_ids)
        if lists is None:
            print('[{}] Skipped (no overlapping identities).'.format(format_direction(qm, gm)))
            continue
        for modal, (paths, lab, cam) in ((qm, lists[0]), (gm, lists[1])):
            if modal in eval_sets:
                continue
            if args.eval_max_images > 0:
                paths, lab, cam = paths[:args.eval_max_images], lab[:args.eval_max_images], cam[:args.eval_max_images]
            ds = ev.make_test_set(paths, lab, transform_test, args.img_w, args.img_h)
            eval_sets[modal] = (ds, paths, lab, cam)
    directions = [d for d in directions if d[0] in eval_sets and d[1] in eval_sets]

    # ---- model / optimiser
    model = build_model(args, n_class)
    if args.init_ckpt:
        load_init(model, args.init_ckpt)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(args.adam_beta1, args.adam_beta2),
                                 weight_decay=args.weight_decay)
    B = args.P * args.K
    triplet = BatchHardTriplet(margin=args.margin, normalize=args.tri_norm)
    nonfinite_total = 0

    for epoch in range(args.epochs):
        t0 = time.time()
        lr = args.lr * lr_factor(epoch, args)
        for g in optimizer.param_groups:
            g['lr'] = lr
        sampler = IdentitySampler(trainset.train_color_label, trainset.train_thermal_label,
                                  color_pos, thermal_pos, args.K, args.P, epoch)
        trainset.cIndex = sampler.index1
        trainset.tIndex = sampler.index2
        loader = data.DataLoader(trainset, batch_size=B, sampler=sampler, num_workers=args.workers,
                                 drop_last=True)
        model.train()
        sums, counts, nonfinite_epoch, gdiag = {}, {}, 0, {}
        n_done = 0
        for it, (x_a, x_b, y_a, y_b) in enumerate(loader):
            if args.max_iters > 0 and it >= args.max_iters:
                break
            n_done += 1
            x_a, x_b = x_a.to(device), x_b.to(device)
            labels = torch.cat([y_a, y_b], 0).long().to(device)
            out = model(x_a, x_b)
            total, raw, wt, diag = compute_losses(model, out, labels, epoch, args, triplet)
            if it == 0:
                gdiag = grad_diagnostics(model, out, wt)
            if not torch.isfinite(total):
                nonfinite_epoch += 1
                nonfinite_total += 1
                optimizer.zero_grad(set_to_none=True)
                if nonfinite_total >= NONFINITE_ABORT:
                    raise NonFiniteAbort('{} non-finite steps'.format(nonfinite_total))
                continue
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            items = {'total': float(total.detach())}
            items.update({k: float(torch.as_tensor(v).detach()) for k, v in raw.items()})
            items.update({'w_' + k: float(torch.as_tensor(v).detach()) for k, v in wt.items()})
            items.update({'diag_' + k: float(v) for k, v in diag.items()})
            for k, v in items.items():
                if math.isfinite(v):
                    sums[k] = sums.get(k, 0.0) + v
                    counts[k] = counts.get(k, 0) + 1
            if it % 50 == 0:
                print('ep{} it{} total={:.4f} id={:.4f} tri={:.4f}'.format(
                    epoch, it, items['total'], items['L_id'], items['L_tri']), flush=True)
        rec = {'epoch': epoch, 'lr': lr, 'iters': n_done}
        rec.update({k: sums[k] / counts[k] for k in sums})
        rec.update(gdiag)
        rec['nonfinite_steps'] = nonfinite_epoch
        rec['nonfinite_total'] = nonfinite_total
        final = epoch == args.epochs - 1
        if (epoch + 1) % args.eval_every == 0 or final:
            evaluate_epoch(model, args, eval_sets, stream_of, directions, device, epoch, final, args.out)
        rec['seconds'] = time.time() - t0
        with open(os.path.join(args.out, 'train_log.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)},
                   os.path.join(args.out, 'last.pt'))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    code = 1
    try:
        code = run(args)
    except NonFiniteAbort as e:
        print('ABORT: ' + str(e), flush=True)
        code = 3
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        with open(os.path.join(args.out, 'DONE'), 'w') as f:
            f.write('{}\n'.format(code))
    return code


if __name__ == '__main__':
    sys.exit(main())
