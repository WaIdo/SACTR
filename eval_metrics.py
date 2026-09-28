# ============================================================================
# 文件: eval_metrics.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: 跨模态 ReID 评估指标 (Cross-Modal Re-Identification Evaluation Metrics)
#   - eval_llcm  : LLCM/SYSU 协议 (跨摄像头/视角, 同摄像头 gallery 样本被剔除)
#   - eval_sysu  : SYSU-MM01 协议 (剔除 cam-2 全 IR 场景中 cam-3 query 的同模态干扰)
#   - eval_regdb : RegDB 协议 (跨模态全对全, 用于 CMShipReID 主实验)
#   返回标准 ReID 指标: CMC (Cumulative Matching Characteristic)、mAP、mINP.
#
# 这些指标用于评估专利权 1 完整方法在公开数据集上的性能, 特别是用于评估
# 「权利要求 10 加性集成相似度」检索性能 — 通过对 query/gallery 之间的距离矩阵
# distmat 进行排序、命中、累积匹配率统计, 输出 Rank-1/Rank-5/Rank-10/Rank-20、
# mAP、mINP 等检索指标.
#
# 本文件属于实验评估工具, 不涉及任何权利要求保护的网络结构/损失函数/训练流程.
# 标注: 「非权利要求范围」.
# ============================================================================

# ----------------------------------------------------------------------------
# 模块导入
#   - __future__ : 兼容 Python 2/3 的 print 与绝对导入 (历史代码遗留)
#   - numpy      : 距离矩阵排序、cumsum、argsort 等向量化运算
#   - pdb        : 调试器 (本文件未实际调用, 仅为开发期保留)
# ----------------------------------------------------------------------------
from __future__ import print_function, absolute_import
import numpy as np  # 核心数值库, 提供 argsort/cumsum/where/asarray 等关键算子
import pdb  # 非权利要求范围: 仅调试用, 运行期无副作用


# ============================================================================
# 函数: eval_llcm
# ----------------------------------------------------------------------------
# 功能:
#   对 LLCM (Low-Light Cross-Modality) 数据集执行标准 ReID 检索评估,
#   采用「同摄像头同身份」剔除策略, 输出 CMC、mAP、mINP 三大指标.
#
# 评估原理 (核心 4 步):
#   1) 排序:   对每个 query 行的 distmat[q,:] 升序排序, 得到 gallery 索引顺序
#   2) 命中:   按排序顺序对照 query 的 pid, 生成 0/1 匹配二值向量 matches[q,:]
#   3) 过滤:   剔除与 query 同 pid 且同 camid 的 gallery 样本 (协议要求)
#   4) 统计:   累积匹配率 CMC = cumsum(matches), 截断到 max_rank 后求均值;
#              mAP = 平均精度均值; mINP = mean Inverse Negative Penalty
#
# 输入:
#   distmat   : (num_q, num_g) ndarray, query-gallery 距离矩阵
#               (对应专利权利要求 10 输出的加性集成相似度, 取负号后即为距离)
#   q_pids    : (num_q,) ndarray, query 身份标签
#   g_pids    : (num_g,) ndarray, gallery 身份标签
#   q_camids  : (num_q,) ndarray, query 摄像头/视角 ID
#   g_camids  : (num_g,) ndarray, gallery 摄像头/视角 ID
#   max_rank  : int, CMC 截断秩 (默认 20, 输出 Rank-1..Rank-20)
#
# 输出:
#   new_all_cmc : (max_rank,) ndarray, 去重后的 CMC 曲线
#   mAP         : float, 平均精度均值
#   mINP        : float, 负样本惩罚均值 (难样本召回率)
#
# 与专利对应关系:
#   本函数是评估工具, 非权利要求保护范围. 但其输入 distmat 直接来自
#   权利要求 10 的加性集成相似度公式 (跨模态 + 模态内 + 通道增强),
#   输出指标用于证明专利方法在 LLCM 协议下的有效性.
# ============================================================================
def eval_llcm(distmat, q_pids, g_pids, q_camids, g_camids, max_rank = 20):
    """Evaluation with sysu metric
    Key: for each query identity, its gallery images from the same camera view are discarded. "Following the original setting in ite dataset"

    LLCM/SYSU 协议评估函数.

    Args:
        distmat (np.ndarray): 形状 (num_q, num_g), query-gallery 距离矩阵, 越小越相似.
            该矩阵通常由权利要求 10「加性集成相似度」取负号得到 (相似度 -> 距离).
        q_pids (np.ndarray): 形状 (num_q,), query 端身份 ID.
        g_pids (np.ndarray): 形状 (num_g,), gallery 端身份 ID.
        q_camids (np.ndarray): 形状 (num_q,), query 端摄像头 ID, 用于排除同视角干扰.
        g_camids (np.ndarray): 形状 (num_g,), gallery 端摄像头 ID.
        max_rank (int): CMC 截断秩, 默认 20. 控制返回 Rank-1..Rank-max_rank.

    Returns:
        tuple: (new_all_cmc, mAP, mINP)
            - new_all_cmc (np.ndarray): 形状 (max_rank,), 去重后的 CMC 曲线.
            - mAP (float): 平均精度均值, 反映总体检索精度.
            - mINP (float): 负样本惩罚均值, 反映最难正样本的召回位置.

    Note:
        与标准 ReID 协议略有不同: 采用作者源码版本的去重 CMC 计算
        (对每个 query, gallery 同身份多张图只计第一张命中, 即 new_all_cmc).
    """
    # ------------------------------------------------------------------------
    # 步骤 0: 读取距离矩阵形状, 处理 gallery 过小时的边界 case
    # ------------------------------------------------------------------------
    num_q, num_g = distmat.shape  # num_q: query 数, num_g: gallery 数
    if num_g < max_rank:  # gallery 不足 max_rank 时降级
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))

    # ------------------------------------------------------------------------
    # 步骤 1: 按距离升序排序, 得到每个 query 的 gallery 排序索引
    #   indices   : (num_q, num_g), 每行是 distmat[q] 升序后的 gallery 索引
    #   pred_label: (num_q, num_g), 排序后 gallery 对应的 pid (用于去重 CMC)
    #   matches   : (num_q, num_g), 0/1 二值, 1 表示该位置 gallery pid == query pid
    # ------------------------------------------------------------------------
    indices = np.argsort(distmat, axis=1)  # 每行独立升序, O(num_q * num_g log num_g)
    pred_label = g_pids[indices]  # fancy indexing: 排序后 pid 序列
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)  # 广播比较生成命中矩阵

    # ------------------------------------------------------------------------
    # 步骤 2: 逐 query 计算 CMC / AP / INP, 累加到列表后求均值
    # ------------------------------------------------------------------------
    # compute cmc curve for each query
    new_all_cmc = []  # 去重 CMC 列表 (作者源码协议)
    all_cmc = []      # 标准 CMC 列表 (未去重, 仅用作中间统计)
    all_AP = []       # 每个 query 的 AP 值
    all_INP = []      # 每个 query 的 INP 值
    num_valid_q = 0. # number of valid query - 有效 query 数 (gallery 中存在同身份样本)
    for q_idx in range(num_q):
        # --------------------------------------------------------------------
        # 步骤 2.1: 取出当前 query 的 pid/camid
        # --------------------------------------------------------------------
        # get query pid and camid
        q_pid = q_pids[q_idx]      # 当前 query 身份
        q_camid = q_camids[q_idx]  # 当前 query 摄像头

        # remove gallery samples that have the same pid and camid with query
        # --------------------------------------------------------------------
        # 步骤 2.2: 协议过滤 — 剔除「同身份 + 同摄像头」gallery
        #   原因: ReID 协议要求跨视角检索, 同视角同身份样本算作冗余
        #   order : (num_g,), 当前 query 排序后的 gallery 索引序列
        #   remove: (num_g,), bool, True 表示需剔除
        #   keep  : (num_g,), bool, 保留 mask
        # --------------------------------------------------------------------
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)  # 双条件 AND
        keep = np.invert(remove)  # bool 取反, 得到保留 mask

        # compute cmc curve
        # the cmc calculation is different from standard protocol
        # we follow the protocol of the author's released code
        # --------------------------------------------------------------------
        # 步骤 2.3: 去重 CMC 计算 (作者源码协议)
        #   思路: 对排序后保留的 pid 序列做 unique, 仅保留首次出现的 pid,
        #         然后比对是否等于 q_pid 得到 0/1 命中向量, cumsum 即为 CMC
        # --------------------------------------------------------------------
        new_cmc = pred_label[q_idx][keep]  # 保留后的 pid 序列, 形状 (n_keep,)
        new_index = np.unique(new_cmc, return_index=True)[1]  # 每个 unique pid 的首次出现下标

        new_cmc = [new_cmc[index] for index in sorted(new_index)]  # 按首次出现顺序去重排列

        new_match = (new_cmc == q_pid).astype(np.int32)  # 0/1 命中向量 (去重后)
        new_cmc = new_match.cumsum()  # 累积匹配 -> CMC 雏形 (单调非降)
        new_all_cmc.append(new_cmc[:max_rank])  # 截断到 max_rank

        # --------------------------------------------------------------------
        # 步骤 2.4: 取标准命中向量, 用于 AP / mINP 计算
        # --------------------------------------------------------------------
        orig_cmc = matches[q_idx][keep] # binary vector, positions with value 1 are correct matches
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue  # 该 query 在 gallery 中无正样本, 跳过 (不计入 num_valid_q)

        cmc = orig_cmc.cumsum()  # 标准 CMC 累积匹配序列

        # compute mINP
        # refernece Deep Learning for Person Re-identification: A Survey and Outlook
        # --------------------------------------------------------------------
        # 步骤 2.5: mINP (mean Inverse Negative Penalty) 计算
        #   原理: 找到最后一个正样本位置 pos_max_idx, INP = (累积正样本数) / (位置+1)
        #         反映「最难正样本」的召回位置, 越接近 1 表示模型对难样本越敏感
        # --------------------------------------------------------------------
        pos_idx = np.where(orig_cmc == 1)  # 所有正样本位置 (tuple of arrays)
        pos_max_idx = np.max(pos_idx)  # 最后一个正样本下标
        inp = cmc[pos_max_idx]/ (pos_max_idx + 1.0)  # INP 公式: 累积命中 / (最远位置+1)
        all_INP.append(inp)

        cmc[cmc > 1] = 1  # 截断为 0/1 (Rank-k 命中指示, 而非命中数)

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        # --------------------------------------------------------------------
        # 步骤 2.6: AP (Average Precision) 计算
        #   AP = sum_k [P(k) * rel(k)] / num_rel
        #   其中 P(k) = (前 k 个中正样本数) / k, rel(k) 为第 k 个是否正样本 (0/1)
        # --------------------------------------------------------------------
        num_rel = orig_cmc.sum()  # 该 query 的正样本总数
        tmp_cmc = orig_cmc.cumsum()  # 累积正样本数
        tmp_cmc = [x / (i+1.) for i, x in enumerate(tmp_cmc)]  # P(k) = 累积正样本 / 位置
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc  # 仅在正样本位置保留 P(k)
        AP = tmp_cmc.sum() / num_rel  # AP = sum(P*rel) / num_rel
        all_AP.append(AP)

    # ------------------------------------------------------------------------
    # 步骤 3: 聚合所有有效 query 的指标, 求均值
    # ------------------------------------------------------------------------
    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)  # (num_valid_q, max_rank)
    all_cmc = all_cmc.sum(0) / num_valid_q   # standard CMC - 按 query 维度求均值

    new_all_cmc = np.asarray(new_all_cmc).astype(np.float32)  # 去重 CMC 聚合
    new_all_cmc = new_all_cmc.sum(0) / num_valid_q  # 形状 (max_rank,)
    mAP = np.mean(all_AP)  # mean Average Precision
    mINP = np.mean(all_INP)  # mean Inverse Negative Penalty
    return new_all_cmc, mAP, mINP  # 返回 (CMC 曲线, mAP, mINP)


# ============================================================================
# 函数: eval_sysu
# ----------------------------------------------------------------------------
# 功能:
#   SYSU-MM01 数据集专用评估协议, 与 eval_llcm 几乎一致, 唯一差别在「过滤逻辑」:
#       LLCM/RegDB : 剔除「同 pid 且同 camid」的 gallery
#       SYSU       : 剔除「query 来自 cam3 且 gallery 来自 cam2」的特殊配对
#                    (因为 cam2/cam3 都在室内同一房间, 属于同模态干扰)
#
# 输入/输出: 与 eval_llcm 完全一致, 参考上方 docstring.
#
# 与专利对应关系:
#   评估工具, 非权利要求范围. 仅用于在 SYSU-MM01 上对比实验时调用.
# ============================================================================
def eval_sysu(distmat, q_pids, g_pids, q_camids, g_camids, max_rank = 20):
    """Evaluation with sysu metric
    Key: for each query identity, its gallery images from the same camera view are discarded. "Following the original setting in ite dataset"

    SYSU-MM01 协议评估函数.

    Args:
        distmat (np.ndarray): 形状 (num_q, num_g), query-gallery 距离矩阵.
        q_pids (np.ndarray): query 身份 ID, 形状 (num_q,).
        g_pids (np.ndarray): gallery 身份 ID, 形状 (num_g,).
        q_camids (np.ndarray): query 摄像头 ID, 形状 (num_q,). SYSU 中 cam=3 为 IR.
        g_camids (np.ndarray): gallery 摄像头 ID, 形状 (num_g,). SYSU 中 cam=2 为 IR.
        max_rank (int): CMC 截断秩, 默认 20.

    Returns:
        tuple: (new_all_cmc, mAP, mINP) — 同 eval_llcm.

    Note:
        SYSU 过滤条件: remove = (q_camid == 3) & (g_camids == 2),
        意为剔除 query 来自 cam3、gallery 来自 cam2 的样本对 (同为室内 IR, 属于
        同模态/同房间干扰, 协议要求剔除以保证跨模态检索的纯净性).
    """
    # ------------------------------------------------------------------------
    # 步骤 0: 形状与边界处理 (同 eval_llcm)
    # ------------------------------------------------------------------------
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))

    # ------------------------------------------------------------------------
    # 步骤 1: 距离矩阵排序与命中矩阵构建 (同 eval_llcm)
    # ------------------------------------------------------------------------
    indices = np.argsort(distmat, axis=1)  # (num_q, num_g), 升序排序索引
    pred_label = g_pids[indices]  # 排序后 gallery pid
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)  # 命中矩阵

    # compute cmc curve for each query
    # ------------------------------------------------------------------------
    # 步骤 2: 逐 query 评估指标累积容器
    # ------------------------------------------------------------------------
    new_all_cmc = []
    all_cmc = []
    all_AP = []
    all_INP = []
    num_valid_q = 0. # number of valid query
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # remove gallery samples that have the same pid and camid with query
        # --------------------------------------------------------------------
        # SYSU 协议过滤: 仅剔除 query cam3 -> gallery cam2 的配对
        # 这是与 eval_llcm 的唯一关键差别
        # --------------------------------------------------------------------
        order = indices[q_idx]
        remove = (q_camid == 3) & (g_camids[order] == 2)  # SYSU 协议特有过滤逻辑
        keep = np.invert(remove)

        # compute cmc curve
        # the cmc calculation is different from standard protocol
        # we follow the protocol of the author's released code
        # --------------------------------------------------------------------
        # 步骤 2.3: 去重 CMC (同 eval_llcm)
        # --------------------------------------------------------------------
        new_cmc = pred_label[q_idx][keep]
        new_index = np.unique(new_cmc, return_index=True)[1]
        new_cmc = [new_cmc[index] for index in sorted(new_index)]

        new_match = (new_cmc == q_pid).astype(np.int32)  # 去重后的 0/1 命中向量
        new_cmc = new_match.cumsum()  # 累积命中
        new_all_cmc.append(new_cmc[:max_rank])

        orig_cmc = matches[q_idx][keep] # binary vector, positions with value 1 are correct matches
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = orig_cmc.cumsum()  # 标准命中累积

        # compute mINP
        # refernece Deep Learning for Person Re-identification: A Survey and Outlook
        # --------------------------------------------------------------------
        # mINP 计算 (同 eval_llcm)
        # --------------------------------------------------------------------
        pos_idx = np.where(orig_cmc == 1)
        pos_max_idx = np.max(pos_idx)  # 最难正样本位置
        inp = cmc[pos_max_idx]/ (pos_max_idx + 1.0)  # INP 公式
        all_INP.append(inp)

        cmc[cmc > 1] = 1  # 截断为 Rank-k 命中指示

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        # --------------------------------------------------------------------
        # AP 计算 (同 eval_llcm)
        # --------------------------------------------------------------------
        num_rel = orig_cmc.sum()  # 正样本总数
        tmp_cmc = orig_cmc.cumsum()
        tmp_cmc = [x / (i+1.) for i, x in enumerate(tmp_cmc)]  # P(k) 序列
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc  # 仅正样本位置保留 P(k)
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    # ------------------------------------------------------------------------
    # 步骤 3: 聚合输出 (同 eval_llcm)
    # ------------------------------------------------------------------------
    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q   # standard CMC

    new_all_cmc = np.asarray(new_all_cmc).astype(np.float32)
    new_all_cmc = new_all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    return new_all_cmc, mAP, mINP


# ============================================================================
# 函数: eval_regdb
# ----------------------------------------------------------------------------
# 功能:
#   RegDB 数据集评估协议 — 跨模态全对全检索. 与 LLCM/SYSU 不同, RegDB 只有
#   两个虚拟摄像头 (一个 RGB、一个 IR), 不存在「同摄像头同身份」冗余,
#   因此过滤条件实际上不会真正剔除样本 (q_camid 全为 1, g_camid 全为 2).
#
#   本函数是专利主实验 CMShipReID 数据集所采用的评估协议.
#
# 评估原理 (同 eval_llcm, 但省略去重 CMC, 仅用标准 CMC):
#   1) argsort 距离矩阵
#   2) 生成命中矩阵 matches
#   3) 形式上过滤同 pid 同 camid (RegDB 中始终无效, 但保留接口一致性)
#   4) 累积命中 -> CMC, 计算 AP, INP
#
# 输入:
#   distmat : (num_q, num_g) ndarray, query-gallery 距离矩阵
#             (对应专利权利要求 10 的加性集成相似度取负号结果)
#   q_pids  : (num_q,) ndarray, query 身份标签
#   g_pids  : (num_g,) ndarray, gallery 身份标签
#   max_rank: int, CMC 截断秩, 默认 20
#
# 输出:
#   all_cmc : (max_rank,) ndarray, 标准 CMC 曲线 (Rank-1..Rank-max_rank)
#   mAP     : float, mean Average Precision
#   mINP    : float, mean Inverse Negative Penalty
#
# 与专利对应关系:
#   评估工具, 输入 distmat 由权利要求 10 的加性集成相似度生成.
#   本函数是 CMShipReID (海事舰船跨模态 ReID) 主实验所用评估流程,
#   验证专利方法相对于基线在 Rank-1/mAP/mINP 上的提升.
# ============================================================================
def eval_regdb(distmat, q_pids, g_pids, max_rank = 20):
    """RegDB / CMShipReID 协议评估函数 (跨模态全对全检索).

    Args:
        distmat (np.ndarray): 形状 (num_q, num_g), query-gallery 距离矩阵.
            通常由权利要求 10「加性集成相似度」s_total 取负号得到 (s_total 越大,
            距离越小). 公式回顾:
                s_total = s_cross + alpha * s_intra + beta * s_channel
            其中三项分别为跨模态、模态内、通道增强相似度.
        q_pids (np.ndarray): 形状 (num_q,), query 身份标签.
        g_pids (np.ndarray): 形状 (num_g,), gallery 身份标签.
        max_rank (int): CMC 截断秩, 默认 20.

    Returns:
        tuple: (all_cmc, mAP, mINP)
            - all_cmc (np.ndarray): 形状 (max_rank,), 标准 CMC 曲线.
              all_cmc[0] 即 Rank-1 准确率, all_cmc[4] 即 Rank-5, 以此类推.
            - mAP (float): 平均精度均值, 衡量总体检索质量.
            - mINP (float): 负样本惩罚均值, 衡量难样本召回位置.

    Note:
        RegDB 假设两模态各 1 个虚拟摄像头, 因此本函数固定生成
        q_camids=1, g_camids=2 — 实际上 same-pid-same-camid 过滤永远不命中.
    """
    # ------------------------------------------------------------------------
    # 步骤 0: 距离矩阵形状, 边界处理
    # ------------------------------------------------------------------------
    num_q, num_g = distmat.shape  # query 数 num_q, gallery 数 num_g
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))

    # ------------------------------------------------------------------------
    # 步骤 1: 排序 + 命中矩阵构建
    #   indices: (num_q, num_g), 每行升序排序后的 gallery 索引
    #   matches: (num_q, num_g), 0/1 命中矩阵
    # ------------------------------------------------------------------------
    indices = np.argsort(distmat, axis=1)  # 按距离升序得到 gallery 索引矩阵
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)  # 广播比较

    # compute cmc curve for each query
    # ------------------------------------------------------------------------
    # 步骤 2: 逐 query 指标累积容器
    # ------------------------------------------------------------------------
    all_cmc = []        # CMC 曲线列表
    all_AP = []         # AP 列表
    all_INP = []        # INP 列表
    num_valid_q = 0. # number of valid query - 有效 query 计数

    # only two cameras
    # ------------------------------------------------------------------------
    # 步骤 2.0: RegDB 假设两个虚拟摄像头 (RGB=1, IR=2)
    #   因此 q_camid 全 1, g_camid 全 2, 过滤条件 (same pid AND same camid)
    #   永不成立 (pid 相同时 camid 必不同), 实际不剔除任何 gallery 样本
    # ------------------------------------------------------------------------
    q_camids = np.ones(num_q).astype(np.int32)       # query 全部置为 cam1 (RGB)
    g_camids = 2* np.ones(num_g).astype(np.int32)    # gallery 全部置为 cam2 (IR)

    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]      # 当前 query 身份
        q_camid = q_camids[q_idx]  # 当前 query 摄像头 (恒为 1)

        # remove gallery samples that have the same pid and camid with query
        # --------------------------------------------------------------------
        # 步骤 2.1: 协议过滤 (RegDB 中实际无效, 但保持代码统一接口)
        # --------------------------------------------------------------------
        order = indices[q_idx]  # 当前 query 排序后的 gallery 索引
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)  # 永为 False
        keep = np.invert(remove)  # 实际全 True

        # compute cmc curve
        # --------------------------------------------------------------------
        # 步骤 2.2: 标准 CMC 计算
        #   raw_cmc: (num_g,), 0/1 命中向量
        # --------------------------------------------------------------------
        raw_cmc = matches[q_idx][keep] # binary vector, positions with value 1 are correct matches
        if not np.any(raw_cmc):
            # this condition is true when query identity does not appear in gallery
            continue  # 该 query 无正样本, 跳过

        cmc = raw_cmc.cumsum()  # 累积命中数 (单调非降序列)

        # compute mINP
        # refernece Deep Learning for Person Re-identification: A Survey and Outlook
        # --------------------------------------------------------------------
        # 步骤 2.3: mINP 计算
        #   INP = 累积正样本数 / (最后一个正样本位置 + 1)
        #   反映「最难召回正样本」所在位置, 越接近 1 表示模型对难样本鲁棒
        # --------------------------------------------------------------------
        pos_idx = np.where(raw_cmc == 1)        # 所有正样本位置
        pos_max_idx = np.max(pos_idx)           # 最难正样本位置 (最大下标)
        inp = cmc[pos_max_idx]/ (pos_max_idx + 1.0)  # INP 公式
        all_INP.append(inp)

        cmc[cmc > 1] = 1  # 截断为 Rank-k 是否命中指示 (>=1 都置为 1)

        all_cmc.append(cmc[:max_rank])  # 截取前 max_rank 位
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        # --------------------------------------------------------------------
        # 步骤 2.4: AP 计算
        #   AP = sum_k [P(k) * rel(k)] / num_rel
        #   P(k) = (前 k 个中正样本数) / k, rel(k) 是第 k 个是否正样本
        # --------------------------------------------------------------------
        num_rel = raw_cmc.sum()  # 正样本总数
        tmp_cmc = raw_cmc.cumsum()  # 累积命中
        tmp_cmc = [x / (i+1.) for i, x in enumerate(tmp_cmc)]  # P(k) 序列
        tmp_cmc = np.asarray(tmp_cmc) * raw_cmc  # 仅在正样本位置保留 P(k)
        AP = tmp_cmc.sum() / num_rel  # AP 公式: sum(P*rel) / num_rel
        all_AP.append(AP)

    # ------------------------------------------------------------------------
    # 步骤 3: 聚合所有有效 query, 求均值
    # ------------------------------------------------------------------------
    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)  # (num_valid_q, max_rank)
    all_cmc = all_cmc.sum(0) / num_valid_q  # 按 query 维度求均值 -> CMC 曲线
    mAP = np.mean(all_AP)   # mean Average Precision
    mINP = np.mean(all_INP) # mean Inverse Negative Penalty
    return all_cmc, mAP, mINP  # 返回 (CMC 曲线, mAP, mINP)
