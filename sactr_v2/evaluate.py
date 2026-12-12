"""Evaluation protocol of SACTR with the three-view score."""
import numpy as np
import torch
import torch.utils.data as data

from sactr_v2 import REPO_ROOT  # noqa: F401
from data_loader import TestData
from eval_metrics import eval_regdb
from utils import sample_gallery_k_per_id_per_cam, apply_eval_level, multi_query_pool
from cmship_dataset import (filter_ids_by_modality, process_query_cmship, process_gallery_cmship,
                            build_cmship_shot_subsets)


def build_eval_lists(image_root, query_modal, gallery_modal, test_ids):
    """Query/gallery construction: identities present in both modalities, then process_*_cmship."""
    aq = set(filter_ids_by_modality(image_root, query_modal, test_ids))
    ag = set(filter_ids_by_modality(image_root, gallery_modal, test_ids))
    shared_ids = sorted(aq & ag)
    if not shared_ids:
        return None
    q = process_query_cmship(image_root, query_modal, shared_ids)
    g = process_gallery_cmship(image_root, gallery_modal, shared_ids)
    return q, g


def _stats(arr):
    """Unbiased std (ddof=1) and 95% CI half-width over gallery draws."""
    arr = np.array(arr, dtype=np.float64)
    if arr.size <= 1:
        return 0.0, 0.0
    std = arr.std(ddof=1)
    return float(std), float(1.96 * std / np.sqrt(arr.size))


def _r(cmc, k):
    return float(cmc[k - 1] if len(cmc) > k - 1 else cmc[-1])


def per_query_rank_ap(dist, q_pids, g_pids):
    """Per query: 1-based rank of first correct match and AP, using eval_regdb's ordering
    (np.argsort(distmat, axis=1)). Queries without a positive get rank -1 and AP nan."""
    order = np.argsort(dist, axis=1)
    matches = (g_pids[order] == q_pids[:, None]).astype(np.int32)
    ranks = np.full(len(q_pids), -1, dtype=np.int64)
    aps = np.full(len(q_pids), np.nan, dtype=np.float64)
    for i in range(len(q_pids)):
        raw = matches[i]
        if not raw.any():
            continue
        ranks[i] = int(np.argmax(raw)) + 1
        cum = raw.cumsum()
        prec = cum / (np.arange(len(raw)) + 1.0)
        aps[i] = float((prec * raw).sum() / raw.sum())
    return ranks, aps


def protocol_metrics(score, query_label, query_cam, gall_label, gall_cam,
                     gallery_shot_per_cam=1, gallery_repeats=10, gallery_seed=0,
                     eval_level='image', return_per_query=False):
    """Metrics from the score matrix S (multi_query off, shot 'multi' under gallery sampling).
    Also computes full-gallery metrics."""
    use_sampling = gallery_shot_per_cam > 0
    repeats = gallery_repeats if use_sampling else 1
    cmc_sum, map_sum, minp_sum = None, 0.0, 0.0
    r1, r5, r10, maps = [], [], [], []
    per_rep = []
    for rep in range(repeats):
        if use_sampling:
            sel = sample_gallery_k_per_id_per_cam(gall_label, gall_cam, k=gallery_shot_per_cam,
                                                  seed=gallery_seed + rep)
        else:
            sel = np.arange(len(gall_label))
        dist_sum = score[:, sel]
        gl, gc = gall_label[sel], gall_cam[sel]
        shot_indices = build_cmship_shot_subsets(gl, ['multi'])  # only 'multi' under sampling
        idx = shot_indices['multi']
        ds, gls, gcs = apply_eval_level(dist_sum[:, idx], gl[idx], gc[idx], eval_level)
        cmc, mAP, mINP = eval_regdb(-ds, query_label, gls)
        cmc_sum = cmc.copy() if cmc_sum is None else cmc_sum + cmc
        map_sum += mAP
        minp_sum += mINP
        r1.append(_r(cmc, 1)); r5.append(_r(cmc, 5)); r10.append(_r(cmc, 10)); maps.append(float(mAP))
        if return_per_query:
            rk, ap = per_query_rank_ap(-ds, query_label, gls)
            per_rep.append({'sel': sel, 'rank': rk, 'ap': ap})
    cmc_avg = cmc_sum / repeats
    res = {
        'R1': _r(cmc_avg, 1), 'R5': _r(cmc_avg, 5), 'R10': _r(cmc_avg, 10),
        'mAP': float(map_sum / repeats), 'mINP': float(minp_sum / repeats),
        'R1_std': _stats(r1)[0], 'R5_std': _stats(r5)[0], 'R10_std': _stats(r10)[0],
        'mAP_std': _stats(maps)[0], 'repeats': repeats, 'cmc': cmc_avg,
    }
    cmc_f, map_f, _ = eval_regdb(-score, query_label, gall_label)
    res.update({'full_R1': _r(cmc_f, 1), 'full_R5': _r(cmc_f, 5), 'full_R10': _r(cmc_f, 10),
                'full_mAP': float(map_f)})
    if return_per_query:
        rk, ap = per_query_rank_ap(-score, query_label, gall_label)
        res['per_query'] = {'reps': per_rep, 'full_rank': rk, 'full_ap': ap}
    return res


def score_matrix(fq, fg):
    """S = f_main_q f_main_g^T + f_bn_q f_bn_g^T [+ f_exp_q f_exp_g^T]."""
    return sum(np.matmul(a, b.T) for a, b in zip(fq, fg))


@torch.no_grad()
def extract_features(model, dataset, stream, infer_bridge, device, batch_size=4, workers=0):
    model.eval()
    loader = data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    feats = None
    for x, _ in loader:
        outs = model.extract(x.to(device), stream, infer_bridge)
        if feats is None:
            feats = [[] for _ in outs]
        for i, o in enumerate(outs):
            feats[i].append(o.cpu().numpy())
    return [np.concatenate(f, axis=0) for f in feats]


def make_test_set(img_paths, labels, transform, img_w, img_h):
    return TestData(img_paths, labels, transform=transform, img_size=(img_w, img_h))


def multi_query_off(feats, q_label, q_cam):
    """multi_query_pool with method='off' (identity)."""
    return multi_query_pool(feats, q_label, q_cam, method='off')
