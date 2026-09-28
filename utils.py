# ============================================================================
# 文件: utils.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: 训练/测试通用工具函数, 主要包括:
#   - GenIdx           : 按身份生成索引 (供 IdentitySampler 使用)
#   - IdentitySampler  : 实现专利权 1 中的 "对每个身份按模态采样 N_s 个样本" 策略,
#                        构造跨模态 batch 以支持 batch-hard Triplet (权 9) 与
#                        Grassmann 子空间损失 (权 8) 的跨模态对齐
#   - AverageMeter     : 训练指标累加器
#   - Logger           : 训练日志记录
#   - set_seed         : 训练随机性控制
#   - multi_query_pool / sample_gallery_k_per_id_per_cam / collapse_gallery_by_id /
#     apply_eval_level : CMShipReID 数据集多视角下的查询/库构造与评估
#
# 这些工具不直接构成权利要求保护内容, 而是支撑权 1 完整训练-推理流程的工程实现.
# ============================================================================

# ---------------------------------------------------------------------------
# 标准库 / 第三方依赖导入
#   - os, os.path : 文件系统辅助 (日志目录创建等)
#   - numpy       : 索引数组操作 (按身份分桶、随机采样)
#   - torch       : 随机种子控制 + 张量池化运算
#   - Sampler     : PyTorch 自定义采样器基类, IdentitySampler 继承之
#   - F           : functional API, 用于 multi-query 池化后的 L2 归一化
#   - OrderedDict / defaultdict : 保持 ID 出现顺序的分组 / 默认桶
# 上述均为工程依赖, 不构成权利要求范围.
# ---------------------------------------------------------------------------
import os
import numpy as np
from torch.utils.data.sampler import Sampler
import sys
import os.path as osp
import torch
import torch.nn.functional as F
from collections import OrderedDict, defaultdict

def GenIdx( train_color_label, train_thermal_label):
    """根据训练集中可见光 / 红外两种模态的标签数组, 分别建立 "身份 -> 样本下标列表" 的映射.

    功能:
        为 IdentitySampler 的 "按身份采样" 提供索引池 (color_pos / thermal_pos),
        使得后续可以在每个 batch 中, 针对每一个被选中的身份, 从对应模态的样本池中
        随机抽取 N_s (=num_pos) 个样本, 构造跨模态对齐 batch (对应专利权 1 步骤 S1).

    Args:
        train_color_label   (list/np.ndarray): 可见光训练样本的身份 ID 标签序列.
        train_thermal_label (list/np.ndarray): 红外训练样本的身份 ID 标签序列.

    Returns:
        color_pos   (list[list[int]]): 第 i 个元素为标签为 unique_label_color[i] 的所有
                                       可见光样本在 train_color_label 中的下标.
        thermal_pos (list[list[int]]): 同上, 但针对红外模态.
    """
    # --- 可见光分支: 对每个唯一身份, 收集其在训练集中所有出现位置 ---
    color_pos = []
    unique_label_color = np.unique(train_color_label)  # 唯一身份列表 (升序)
    for i in range(len(unique_label_color)):
        # 收集标签等于第 i 个身份的所有样本下标 -> 该身份的 "可见光样本池"
        tmp_pos = [k for k,v in enumerate(train_color_label) if v==unique_label_color[i]]
        color_pos.append(tmp_pos)

    # --- 红外分支: 同样按身份建立样本池, 与可见光分支结构对称 ---
    thermal_pos = []
    unique_label_thermal = np.unique(train_thermal_label)
    for i in range(len(unique_label_thermal)):
        tmp_pos = [k for k,v in enumerate(train_thermal_label) if v==unique_label_thermal[i]]
        thermal_pos.append(tmp_pos)
    return color_pos, thermal_pos

class IdentitySampler(Sampler):
    """按身份均匀采样的自定义 Sampler (跨模态 ReID 标准做法).

    功能:
        实现专利权利要求 1 中的 batch 构造策略 ——
        在每个 mini-batch 中先无放回地选取 P 个身份 (=batchSize),
        再对每个身份在可见光 / 红外两种模态各采样 N_s (=num_pos) 张图像,
        最终构成大小为 (P*N_s) 的可见光分支 + (P*N_s) 的红外分支, 二者一一对齐.
        这样的 batch 结构是后续:
            * 跨模态 batch-hard Triplet 损失 (对应专利权 9)
            * Grassmann 子空间一致性损失 (对应专利权 8)
        正确计算的前提条件.

    输入:
        train_color_label, train_thermal_label : 两模态训练样本标签序列
        color_pos, thermal_pos                 : GenIdx 产出的 "身份 -> 样本下标" 列表
        num_pos                                : 每个身份每模态在一个 batch 内采样的张数 N_s
        batchSize                              : 每个 batch 中的身份数 P
        epoch                                  : 当前 epoch (此处仅作占位/调试参考)

    输出 (通过 __iter__ 返回):
        一系列整数下标, 由 trainer 端结合 self.index1 / self.index2 形成两模态对齐的 DataLoader 索引.

    关键设计:
        - 当某身份在该模态样本数 < num_pos 时, 采用 replace=True 重复采样, 保证 batch 形状一致;
        - index1 / index2 一一对应同一身份位置, 从而天然构成 "正对" 关系.
    """

    def __init__(self, train_color_label, train_thermal_label, color_pos, thermal_pos, num_pos, batchSize, epoch):
        # 1) 统计训练集涉及的身份总数 (假定两模态共享身份空间, 用可见光分支统计即可)
        uni_label = np.unique(train_color_label)
        self.n_classes = len(uni_label)


        # 2) 估算一个 epoch 内大约需要构造多少个 batch:
        #    取两模态样本数的较大者作为 N, 保证较稀疏的模态也能被充分覆盖.
        N = np.maximum(len(train_color_label), len(train_thermal_label))
        # 通过 N / (batchSize*num_pos) 计算需要的 batch 个数 (+1 防止不足)
        for j in range(int(N/(batchSize*num_pos))+1):
            # --- 步骤 S1-a: 在所有身份中无放回地随机抽取 batchSize 个身份 ---
            batch_idx = np.random.choice(uni_label, batchSize, replace = False)
            for i in range(batchSize):
                # 取出该身份在两模态下的样本池
                color_pool = color_pos[batch_idx[i]]
                thermal_pool = thermal_pos[batch_idx[i]]
                # 若该身份在某模态下不足 num_pos 张, 则启用有放回采样
                replace_color = len(color_pool) < num_pos
                replace_thermal = len(thermal_pool) < num_pos
                # --- 步骤 S1-b: 在每模态下采样 N_s (num_pos) 张, 形成对齐 batch ---
                sample_color  = np.random.choice(color_pool, num_pos, replace=replace_color)
                sample_thermal = np.random.choice(thermal_pool, num_pos, replace=replace_thermal)

                # 初次循环时直接赋值, 之后通过 hstack 拼接 -> 最终长度 = P * N_s * 估算 batch 数
                if j ==0 and i==0:
                    index1= sample_color
                    index2= sample_thermal
                else:
                    index1 = np.hstack((index1, sample_color))
                    index2 = np.hstack((index2, sample_thermal))

        # 3) 缓存索引序列与采样规模, 供 DataLoader 通过 __iter__ / __len__ 访问
        self.index1 = index1   # 形状: (num_batches * batchSize * num_pos,) — 可见光样本下标序列
        self.index2 = index2   # 形状同上 — 红外样本下标序列, 与 index1 按位对齐
        self.N  = N            # epoch 名义长度 (供 __len__ 返回)

    def __iter__(self):
        """返回 0..len(index1)-1 的整数序列; DataLoader 据此遍历 self.index1 / self.index2."""
        return iter(np.arange(len(self.index1)))

    def __len__(self):
        """返回 epoch 名义长度 N (两模态样本数的较大者)."""
        return self.N

class AverageMeter(object):
    """通用的均值统计器.

    功能:
        训练 / 测试过程中持续累加某个标量指标 (loss、accuracy 等),
        实时维护当前值 val、累积总和 sum、样本数 count 与运行均值 avg.
        本类为工程辅助, 不在专利权利要求范围内.
    """
    def __init__(self):
        # 初始化时直接复用 reset 逻辑, 保证字段一致
        self.reset()

    def reset(self):
        """将统计量全部清零, 在每个 epoch 开始时调用."""
        self.val = 0      # 最近一次更新的值
        self.avg = 0      # 当前运行均值
        self.sum = 0      # 累积加权和
        self.count = 0    # 累积样本数

    def update(self, val, n=1):
        """累加一次新观测.

        Args:
            val : 本次观测的标量值
            n   : 本次观测对应的样本数 (默认 1, 一般为 batch_size)
        """
        self.val = val
        self.sum += val * n     # 加权求和
        self.count += n         # 样本数累计
        self.avg = self.sum / self.count  # 重新计算运行均值

def mkdir_if_missing(directory):
    """若目标目录不存在则递归创建; 已存在则静默忽略.

    Args:
        directory (str): 待创建的目录路径.
    备注: 工程辅助函数, 非权利要求范围.
    """
    os.makedirs(directory, exist_ok=True)
class Logger(object):
    """
    Write console output to external text file.
    Code imported from https://github.com/Cysu/open-reid/blob/master/reid/utils/logging.py.

    功能:
        将所有 print 输出同时写到控制台与指定的日志文件 (fpath),
        便于训练过程的离线复现与曲线绘制. 仅工程辅助, 非权利要求范围.
    """
    def __init__(self, fpath=None):
        # 始终保留对原始 stdout 的引用, 用于真正的控制台输出
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            # 自动创建日志文件所在目录, 防止 open 抛 FileNotFoundError
            mkdir_if_missing(osp.dirname(fpath))
            self.file = open(fpath, 'w')

    def __del__(self):
        # 对象被析构时确保文件句柄关闭
        self.close()

    def __enter__(self):
        # 支持 `with Logger(...) as logger` 用法 (此处不需要返回特别对象)
        pass

    def __exit__(self, *args):
        # `with` 块结束时关闭文件
        self.close()

    def write(self, msg):
        """同时向控制台与日志文件写入消息 (sys.stdout 兼容接口)."""
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        """强制 flush 控制台与文件缓冲, 并 fsync 到磁盘 (训练中断时减少日志丢失)."""
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        """同时关闭控制台与日志文件句柄."""
        self.console.close()
        if self.file is not None:
            self.file.close()

def set_seed(seed, cuda=True):
    """统一设置 numpy / torch (CPU + CUDA) 随机种子, 保证实验可复现.

    Args:
        seed (int) : 随机种子值
        cuda (bool): 是否同时设置 CUDA 端种子
    备注: 工程辅助, 非权利要求范围.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)

def set_requires_grad(nets, requires_grad=False):
            """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
            Parameters:
                nets (network list)   -- a list of networks
                requires_grad (bool)  -- whether the networks require gradients or not

            功能:
                批量冻结 / 解冻一组子网络的参数. 在专利的训练流程中, 例如固定
                ImageNet 预训练的两支干网 (权 2) 仅训练注意力 / 损失头时可用.
                工程辅助函数.
            """
            # 允许传入单个模块或模块列表, 统一规整为 list 处理
            if not isinstance(nets, list):
                nets = [nets]
            for net in nets:
                if net is not None:
                    # 遍历该子网的所有参数, 设置 requires_grad 开关
                    for param in net.parameters():
                        param.requires_grad = requires_grad


def multi_query_pool(feat_list, q_pids, q_camids=None, method='off', gem_p=3.0):
    """Multi-query (MQ) 池化: 将同一身份的多张 query 特征聚合为单条 query 特征.

    功能:
        在 CMShipReID 等存在多视角同一身份的数据集上, 评测时可采用 multi-query 协议,
        即对同一身份的所有 query 图像在特征空间做平均 / GeM / max 池化, 然后 L2 归一化,
        从而获得更稳健的查询特征. 这属于测试协议适配, 非权利要求范围.

    Args:
        feat_list (np.ndarray | list[np.ndarray]) : 查询特征数组或其列表, 每个形状 (Nq, D).
        q_pids    (np.ndarray)                    : 查询身份标签数组, 形状 (Nq,).
        q_camids  (np.ndarray | None)             : 查询相机/视角标签, 形状 (Nq,). 可选.
        method    (str)                           : 池化方式, 取值 {'off','none','mean','gem','max'}.
        gem_p     (float)                         : GeM 池化的 p 参数 (当 method='gem' 时生效).

    Returns:
        pooled_feats (list[np.ndarray]) : 每个特征源池化后的数组, 形状 (Nid, D).
        new_pids     (np.ndarray)       : 聚合后唯一身份标签数组, 形状 (Nid,).
        new_camids   (np.ndarray|None)  : 聚合后相机标签数组 (取首个样本的 cam), 或 None.
    """
    # 统一规整 method 字符串 (大小写 + None 兼容)
    method = (method or 'off').lower()
    # 'off' / 'none' -> 不做 MQ 池化, 直接原样返回
    if method in ('off', 'none'):
        return feat_list, q_pids, q_camids

    # 允许传入单个 ndarray, 内部统一按 list 处理
    if not isinstance(feat_list, (list, tuple)):
        feat_list = [feat_list]

    # 空输入直接返回, 防止后续 stack 报错
    if len(feat_list) == 0:
        return feat_list, q_pids, q_camids

    q_pids = np.asarray(q_pids)
    if q_camids is not None:
        q_camids = np.asarray(q_camids)

    # --- 步骤 1: 按身份分桶 (保持首次出现顺序) ---
    groups = OrderedDict()
    for idx, pid in enumerate(q_pids):
        pid = int(pid)
        groups.setdefault(pid, []).append(idx)

    # --- 步骤 2: 准备输出容器 ---
    pooled_feats = [[] for _ in feat_list]   # 与输入 feat_list 一一对应的池化结果列表
    new_pids = []                            # 聚合后的身份标签
    new_camids = []                          # 聚合后的相机标签 (取桶内首个样本)

    # --- 步骤 3: 对每个身份执行所选池化方式, 并做 L2 归一化 ---
    for pid, idxs in groups.items():
        new_pids.append(pid)
        if q_camids is not None:
            # 用桶内第一个样本的 camera id 作为该身份聚合后的 cam (评测时用于过滤同视角)
            new_camids.append(q_camids[idxs[0]])
        for feat_idx, feats in enumerate(feat_list):
            # 取出该身份对应的所有特征, 形状 (k, D)
            feat_tensor = torch.from_numpy(feats[idxs]).float()
            if method == 'mean':
                # 算术平均池化, 输出 (D,)
                pooled = feat_tensor.mean(dim=0)
            elif method == 'gem':
                # GeM 池化: (mean(x^p))^(1/p), 通过 clamp 防止 0 取幂数值不稳
                pooled = torch.clamp(feat_tensor, min=1e-6).pow(gem_p).mean(dim=0).pow(1.0 / gem_p)
            elif method == 'max':
                # 最大值池化, 输出 (D,)
                pooled, _ = feat_tensor.max(dim=0)
            else:
                raise ValueError('Unsupported multi_query pooling: {}'.format(method))
            # L2 归一化, 使聚合后的特征落在单位超球上 (与训练阶段特征归一化保持一致)
            pooled = F.normalize(pooled, dim=0)
            pooled_feats[feat_idx].append(pooled.numpy())

    # --- 步骤 4: 列表 -> ndarray, 统一返回形状 (Nid, D) 与 (Nid,) ---
    pooled_feats = [np.stack(feats, axis=0) for feats in pooled_feats]
    new_pids = np.array(new_pids, dtype=q_pids.dtype)
    if q_camids is not None:
        new_camids = np.array(new_camids, dtype=q_camids.dtype)
    else:
        new_camids = None

    return pooled_feats, new_pids, new_camids


def sample_gallery_k_per_id_per_cam(g_pids, g_camids=None, k=1, seed=0):
    """每个 (身份, 相机) 组合最多保留 k 张 gallery 图像的子集采样.

    功能:
        在 CMShipReID 多视角数据集上, 同一身份在同一相机下可能存在大量近似帧;
        为了模拟现实 "每路相机存档代表帧" 的评测语境, 可对每个 (pid, cam) 桶
        最多保留 k 张图像作为 gallery. 这是评测协议适配, 非权利要求范围.

    Args:
        g_pids   (np.ndarray)        : gallery 身份标签数组, 形状 (Ng,).
        g_camids (np.ndarray | None) : gallery 相机标签数组, 形状 (Ng,). None 时视为单相机.
        k        (int)               : 每个 (pid, cam) 桶最多保留的样本数; <=0 表示不采样.
        seed     (int)               : numpy Generator 种子, 控制可复现.

    Returns:
        np.ndarray[int64]: 选中的 gallery 原始下标数组.
    """
    # k <= 0: 不做子采样, 保留全部 gallery
    if k <= 0:
        return np.arange(len(g_pids))
    g_pids = np.asarray(g_pids)
    if g_camids is not None:
        g_camids = np.asarray(g_camids)
    else:
        # 无相机信息时, 视为所有样本属于同一虚拟相机 -1
        g_camids = np.full_like(g_pids, fill_value=-1)

    # 按 (pid, cam) 双键分桶
    buckets = defaultdict(list)
    for idx, (pid, cam) in enumerate(zip(g_pids, g_camids)):
        buckets[(int(pid), int(cam))].append(idx)

    # 使用固定种子的随机数发生器, 保证不同次评测可复现
    rng = np.random.default_rng(seed)
    selected = []
    for indices in buckets.values():
        if len(indices) <= k:
            # 桶内数量已不足 k, 全部保留
            selected.extend(indices)
        else:
            # 无放回随机抽 k 个
            chosen = rng.choice(indices, size=k, replace=False)
            selected.extend(chosen.tolist())
    return np.array(selected, dtype=np.int64)


def collapse_gallery_by_id(distmat, g_pids, g_camids=None):
    """ID-level 评测: 将 gallery 维按身份折叠, 每身份取与 query 的最近距离.

    功能:
        将形状 (Nq, Ng) 的距离矩阵 distmat 折叠为 (Nq, Nid),
        其中第 j 列对应第 j 个 unique 身份, 取该身份所有 gallery 样本中
        与每个 query 的最小距离 (image-level -> id-level 评测).
        非权利要求范围, 仅是评测协议变换.

    Args:
        distmat  (np.ndarray)        : 距离矩阵, 形状 (Nq, Ng).
        g_pids   (np.ndarray)        : gallery 身份标签, 形状 (Ng,).
        g_camids (np.ndarray | None) : gallery 相机标签, 形状 (Ng,).

    Returns:
        collapsed   (np.ndarray): 折叠后距离矩阵, 形状 (Nq, Nid).
        g_pids_new  (np.ndarray): 折叠后身份标签, 形状 (Nid,).
        cam_new     (np.ndarray|None): 折叠后相机标签 (取桶内首个样本), 形状 (Nid,) 或 None.
    """
    g_pids = np.asarray(g_pids)
    if g_camids is not None:
        g_camids = np.asarray(g_camids)
    else:
        g_camids = None

    # 按身份分桶, 保持首次出现顺序
    groups = OrderedDict()
    for idx, pid in enumerate(g_pids):
        pid = int(pid)
        groups.setdefault(pid, []).append(idx)

    # collapsed: (Nq, Nid); 对每个身份, 取该身份所有 gallery 列的最小距离
    collapsed = np.zeros((distmat.shape[0], len(groups)), dtype=distmat.dtype)
    cam_new = np.zeros(len(groups), dtype=g_camids.dtype) if g_camids is not None else None
    for col, (pid, idxs) in enumerate(groups.items()):
        inds = np.array(idxs, dtype=np.int64)              # 该身份对应的 gallery 原下标
        collapsed[:, col] = distmat[:, inds].min(axis=1)   # 取最小距离 -> id-level 最近邻
        if cam_new is not None:
            cam_new[col] = g_camids[inds[0]]               # 取首个样本的 cam 作为该身份的代表 cam
    g_pids_new = np.array(list(groups.keys()), dtype=g_pids.dtype)
    return collapsed, g_pids_new, cam_new


def apply_eval_level(distmat, g_pids, g_camids=None, eval_level='image'):
    """根据 eval_level 参数选择 image-level 或 id-level 评测模式.

    功能:
        - 'image': 直接返回原始 (Nq, Ng) 距离矩阵 -> 标准图像级 CMC/mAP 评测;
        - 'id'   : 调用 collapse_gallery_by_id 折叠 gallery 维 -> 身份级评测.
        非权利要求范围, 评测协议开关.

    Args:
        distmat    (np.ndarray): 原始距离矩阵 (Nq, Ng).
        g_pids     (np.ndarray): gallery 身份标签.
        g_camids   (np.ndarray|None): gallery 相机标签 (可选).
        eval_level (str): 'image' 或 'id'.

    Returns:
        与 collapse_gallery_by_id 相同的三元组结构, 或原样返回 (image 模式).
    """
    level = (eval_level or 'image').lower()
    if level == 'image':
        # image-level: 保持原样, 每个 gallery 图像独立计入 CMC/mAP
        return distmat, g_pids, g_camids
    if level == 'id':
        # id-level: 按身份折叠 gallery, 取最小距离
        return collapse_gallery_by_id(distmat, g_pids, g_camids)
    raise ValueError('Unsupported eval level: {}'.format(eval_level))
