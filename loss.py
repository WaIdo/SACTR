# ============================================================================
# 文件: loss.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: 各损失函数实现
#   - SubspaceExpansionModule  : 邻域位移矩阵 + SVD → 身份子空间基 B_n (权 8)
#   - SubspacePairLoss         : Grassmann 流形上的身份子空间总损失 ℒ_sub (权 8)
#       含 ℒ_sub-ort (基稳定项), ℒ_sub-align (跨模态对齐), ℒ_sub-sep (分离项)
#   - OriTripletLoss           : batch-hard 形式的 Triplet 损失 ℒ_tri (权 9)
#   - TripletLoss_WRT          : 加权正则 Triplet 备选实现 (实验对照用)
#   - pdist_torch / pdist_np   : 成对距离工具
#
# 详细的代码-专利对应表参见同目录 "专利-代码对应表.md".
# ============================================================================

# ----------------------------------------------------------------------------
# 基础依赖导入
#   - torch / torch.nn / torch.nn.functional : PyTorch 张量与神经网络模块
#   - numpy                                  : pdist_np 提供 CPU 备用距离计算
#   - Function / Variable                    : 兼容旧版 PyTorch 自定义算子接口
# ----------------------------------------------------------------------------
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function   # 工程辅助: 兼容旧版自定义反向, 非权利要求范围
from torch.autograd import Variable             # 工程辅助: 兼容旧版自动求导接口, 非权利要求范围


class SubspaceExpansionModule(nn.Module):
    """子空间抽取模块 SES (Subspace Expansion via SVD) — 对应专利权 8.

    实现专利权 8 描述的「邻域位移矩阵 + SVD + 取左奇异向量前 r 列」流程:

      1. 以第 n 个样本的初始邻域样本 e_n^(0) 为基准,
         将其余 K 个邻域样本与该基准做差, 构建邻域位移矩阵:
              Δ_n = [e_n^(1) − e_n^(0), …, e_n^(K) − e_n^(0)] ∈ ℝ^{D×K}
      2. 对 Δ_n 进行奇异值分解:
              Δ_n = U_n · S_n · V_n^⊤
         (注: 此处 V_n 为 SVD 右奇异向量矩阵, 与表示可见光模态的字母 V 含义独立)
      3. 取左奇异向量的前 r 列作为身份子空间正交基:
              B_n = U_n(:, 1:r) ∈ ℝ^{D×r}
      由此每个样本 n 被升格为 Grassmann 流形 G(r, D) 上的一个 r 维身份子空间.

    输入:
        embs: [M, N, D]
            M = 1 + K  (1 个 base 分支 + K 个扩展分支)
            N = 样本数 (例如 2B, 包含 VIS 和 IR)
            D = 特征维度
            embs[0] 为初始邻域样本 e^(0) (即最终融合嵌入 e_fused);
            embs[1:] 为 K 个扩展样本 e^(1), …, e^(K).

    输出:
        basis: [N, D, r]
            每个样本 n 的身份子空间正交基矩阵 B_n.

    与专利的对应关系:
        本模块完整实现专利权 8 中「显式构造身份子空间」的算子,
        是后续 SubspacePairLoss (ℒ_sub) 的前置依赖.
    """
    def __init__(self, rank: int = 3):
        """初始化 SES 模块.

        Args:
            rank (int): 身份子空间维度 r, 即取 U_n 的前 r 列, 默认 3.
                需满足 1 ≤ r ≤ min(K, D); 该超参数对应专利权 8 中 "r 维子空间".
        """
        super(SubspaceExpansionModule, self).__init__()
        # 关键超参数: 子空间维度 r, 决定 Grassmann 流形 G(r, D) 中点的维度
        self.rank = rank  # 子空间维度 r, 满足 1 ≤ r ≤ min(K, D)

    def forward(self, embs: torch.Tensor) -> torch.Tensor:
        """前向构造每个样本的身份子空间正交基 B_n.

        Args:
            embs (torch.Tensor): 形状 [M, N, D], 多分支特征张量.
                M = 1 + K (1 个 base + K 个扩展分支);
                N 为 batch 样本数; D 为特征维度.

        Returns:
            torch.Tensor: 形状 [N, D, r], 每个样本 n 的正交基 B_n.
                当 M < 2 (无扩展分支) 时退化为 [N, D, 0] 的空张量.
        """
        # 解析输入形状: M 为分支数, N 为样本数, D 为特征维度
        # embs: [M, N, D]
        M, N, D = embs.shape
        device = embs.device  # 工程辅助: 记录设备以便构造同设备张量
        if M < 2:
            # 边界保护: 没有扩展分支 (M=1) 时无法做差, 退化为 0 维子空间
            # 这一退化分支属于工程鲁棒性处理, 非权利要求范围
            return embs.new_zeros((N, D, 0))

        # === 第 1 步: 构建邻域位移矩阵 Δ_n - 专利权 8 ===
        # 取分支 0 作为基准 e^(0), 形状 [N, D]
        base = embs[0]          # e^(0), [N, D]
        # 取分支 1..K 作为扩展样本 e^(1..K), 形状 [K, N, D]
        exp = embs[1:]          # e^(1), …, e^(K), [K, N, D]
        K = exp.size(0)  # 扩展分支数 K
        # 计算差分 e^(k) − e^(0), 形状 [K, N, D]
        # 对应专利公式: 第 k 列 = e_n^(k) − e_n^(0)
        diffs = exp - base.unsqueeze(0)
        # 重排为 [N, D, K] — 每个样本 n 对应一个 Δ_n ∈ ℝ^{D×K}
        # 维度置换: [K, N, D] → [N, D, K], 便于 batched SVD 按样本独立分解
        diffs = diffs.permute(1, 2, 0).contiguous()

        # === 第 2 步: 对 Δ_n 进行奇异值分解 - 专利权 8 ===
        # batched SVD: diffs[n] = U[n] · S[n] · Vh[n]
        # 输出 U: [N, D, K], S: [N, K], Vh: [N, K, K]
        # 注: V_n 仅为 SVD 记号, 与表示可见光模态的字母 V 含义独立
        try:
            # full_matrices=False 取经济型 SVD, 节省显存
            U, S, Vh = torch.linalg.svd(diffs, full_matrices=False)
        except RuntimeError:
            # 数值不稳定时加微小确定性对角扰动, 避免数值奇异;
            # 用 eye 矩阵替代 torch.randn_like 以保持可复现性 (不污染全局 RNG),
            # 论文/专利复现时同 seed 下结果数值稳定.
            # 工程鲁棒性处理: 仅用于训练过程稳定, 非权利要求范围.
            eye = torch.eye(diffs.size(-2), diffs.size(-1),
                            device=diffs.device, dtype=diffs.dtype)
            diffs = diffs + 1e-6 * eye.unsqueeze(0).expand_as(diffs)
            U, S, Vh = torch.linalg.svd(diffs, full_matrices=False)

        # === 第 3 步: 取左奇异向量前 r 列作为身份子空间正交基 B_n - 专利权 8 ===
        # B_n = U_n(:, 1:r) ∈ ℝ^{D×r}
        # 当用户配置的 rank 超过实际 SVD 输出维度时, 取 min 防止越界
        r = min(self.rank, U.size(-1))
        basis = U[:, :, :r]   # [N, D, r] — 切片得到每个样本的 B_n
        # 保险起见再做一次 ℓ2 归一化, 确保 B_n 列向量为单位向量
        # 工程稳健化: 数学上 SVD 输出已正交, 此处仅作数值精度兜底
        basis = F.normalize(basis, dim=1)
        return basis


class SubspacePairLoss(nn.Module):
    """身份子空间总损失 ℒ_sub — 对应专利权 1 步骤 S6 与权 8.

    将 ShiftExpand/SEM 产生的多分支特征显式构造为 Grassmann 流形 G(r, D) 上的
    身份子空间, 并在该流形上定义 3 个子损失项, 共同约束子空间表示的稳定性、
    跨模态对齐性与可分离性:

      (1) 基稳定项损失 ℒ_sub-ort — 专利权 8
          专利公式 (含标准 1/2 前置系数):
              ℒ_sub-ort = (1/2) · ‖B_n^⊤ · B_n − I_r‖_F²
          本实现 (无 1/2 系数, 与下方代码一致):
              ℒ_sub-ort^impl = ‖B_n^⊤ · B_n − I_r‖_F²
                             = 2 · ℒ_sub-ort^patent
          注: 1/2 系数是 Frobenius 范数平方的标准前置因子 (源自对 ‖·‖_F² 求导
              产生的 2 倍因子). 本实现取消该 1/2 系数, 由外部权重 λ_sub-ort
              统一吸收 2 倍量纲差异, 与专利公式数学等价 (常数倍不改变优化解).
          作用: 保证 B_n 的 r 列向量两两正交, 消除度量退化.

      (2) 跨模态对齐项 ℒ_sub-align — 专利权 8
          对同一 ID 且模态不同的子空间对 (n, n') ∈ P×, 最小化
              ℒ_sub-align = (1/|P×|) · Σ_{(n,n')∈P×} d²(B_n, B_{n'})
          其中 P× = {(n, n') | y_n = y_{n'}, m_n ≠ m_{n'}, n ≠ n'},
          Grassmann 平方投影距离:
              d²(B_n, B_{n'}) = 2r − 2·‖B_n^⊤ · B_{n'}‖_F²
          作用: 拉近同身份跨模态的子空间, 实现跨模态对齐.

      (3) 边际分离项 ℒ_sub-sep — 专利权 8 (Triplet on Grassmann)
          对每个 anchor 子空间 n, 以 batch-hard 形式选择:
              d_pos(n) = 同 ID 中距离最大的子空间 (最难正样本)
              d_neg(n) = 不同 ID 中距离最近的子空间 (最难负样本)
          要求: d_neg(n) ≥ d_pos(n) + margin
          作用: 将不同身份的子空间在 Grassmann 流形上分开.

    总损失:
        ℒ_sub = λ_sub-ort · ℒ_sub-ort
              + λ_sub-align · ℒ_sub-align
              + λ_sub-sep · ℒ_sub-sep

    与专利权 9 总损失 ℒ_total 中的 λ_1 · ℒ_sub 对应.

    输入:
        inputs:     [M*N, D]   ShiftExpand/SEM 多分支特征
        labels:     [M*N]       身份标签 (重复 M 次)
        modalities: [M*N]       模态标签 (重复 M 次, 0=VIS, 1=IR)
        num_branches: int       M = 1 + K

    输出:
        total_loss: 标量 Tensor, 即 ℒ_sub.
    """

    def __init__(self, margin=0.2, rank=3,
                 lambda_ort=1.0, lambda_align=1.0, lambda_sep=1.0):
        """初始化子空间损失模块的超参数与内部 SES 实例.

        Args:
            margin (float): Grassmann 三元组损失中的边际 m_sub.
            rank (int): 身份子空间维度 r, 传入内部 SES.
            lambda_ort (float): 基稳定项 ℒ_sub-ort 的权重 λ_sub-ort.
            lambda_align (float): 跨模态对齐项 ℒ_sub-align 的权重 λ_sub-align.
            lambda_sep (float): 边际分离项 ℒ_sub-sep 的权重 λ_sub-sep.
        """
        super(SubspacePairLoss, self).__init__()
        # 关键超参数初始化 — 对应专利权 8 中的 m_sub 与 3 个权重系数
        self.margin = margin                # Grassmann triplet 的边际 m_sub
        self.rank = rank                    # 子空间维度 r
        self.lambda_ort = lambda_ort        # 基稳定项权重
        self.lambda_align = lambda_align    # 跨模态对齐项权重
        self.lambda_sep = lambda_sep        # 边际分离项权重
        # 内部子空间抽取模块, 由当前损失独占使用 (无可学习参数, 只做 SVD)
        self.sem = SubspaceExpansionModule(rank=rank)

    def forward(self,
                inputs: torch.Tensor,
                labels: torch.Tensor,
                modalities: torch.Tensor,
                num_branches: int) -> torch.Tensor:
        """计算身份子空间总损失 ℒ_sub.

        Args:
            inputs:     [num_branches * N, D]
                ShiftExpand / SEM 输出的多分支特征拼接结果。
                假设顺序为：branch0 全部样本, branch1 全部样本, ..., branchK 全部样本。

            labels:     [num_branches * N]
                labels_base 重复 num_branches 次:
                    labels = labels_base.repeat(num_branches)

            modalities: [num_branches * N]
                模态标记 (0: VIS, 1: IR)，同样重复 num_branches 次:
                    modalities = modalities_base.repeat(num_branches)

            num_branches: int
                分支数 M = 1 + K  (1 个 base 分支 + K 个扩展分支)

        Returns:
            total_loss: 标量 Tensor, 即
                ℒ_sub = λ_sub-ort·ℒ_sub-ort + λ_sub-align·ℒ_sub-align + λ_sub-sep·ℒ_sub-sep
        """
        # 边界保护: 空输入直接返回 0 标量, 避免 view 出错
        if inputs.numel() == 0:
            return inputs.new_tensor(0.0)

        # 解析输入形状: B_total = M * N (总样本数), D 为特征维度
        B_total, D = inputs.shape
        device = inputs.device

        # 形状一致性断言: 总数必须可整除分支数
        assert B_total % num_branches == 0, \
            "inputs length must be a multiple of num_branches"
        N = B_total // num_branches  # 样本数 (例如 2B, 即 VIS + IR 同时存在)

        # === 输入张量重排: 把扁平特征还原为 [M, N, D] 多分支形态 ===
        # reshape -> [M, N, D]
        embs = inputs.view(num_branches, N, D)
        # labels/modalities 在所有分支上完全一致, 取第 0 分支即可还原为 [N]
        labels = labels.view(num_branches, N)[0]        # [N]
        modalities = modalities.view(num_branches, N)[0]  # [N]

        # === SES: 邻域位移 + SVD 显式构造身份子空间基 B_n - 专利权 8 ===
        # 调用内部 SES 模块, 输出 [N, D, r] 的批量正交基张量
        basis = self.sem(embs)   # [N, D, r] — 每个样本 n 一个 B_n
        N, D, r = basis.shape
        if r == 0:
            # r=0 表示 SES 退化 (无扩展分支), 返回 0 标量以保证训练不崩溃
            return inputs.new_tensor(0.0)

        # === 基稳定项损失 ℒ_sub-ort — 专利权 8 ===
        # 专利公式: ℒ_sub-ort = (1/2) · ‖B_n^⊤ · B_n − I_r‖_F²  (含标准 1/2 前置系数)
        # 本实现: 取消 1/2 系数, 由外部权重 λ_sub-ort 吸收 2 倍量纲差异 (数学等价)
        #         ‖B_n^⊤ · B_n − I_r‖_F²  对 batch 内 N 个样本取均值
        # 目的: 强制 B_n 的列向量两两正交, 防止子空间退化到低秩流形
        basis_t = basis.transpose(1, 2)                              # [N, r, D] — 转置便于 bmm
        G = torch.bmm(basis_t, basis)                                # G = B_n^⊤ · B_n, [N, r, r]
        I = torch.eye(r, device=device, dtype=G.dtype).unsqueeze(0)  # I_r, [1, r, r]
        diff = G - I                                                  # [N, r, r] — 偏离单位阵的残差
        # Frobenius 范数平方, 再对 N 个样本取均值, 得到标量损失
        loss_ort = (diff ** 2).sum(dim=(1, 2)).mean()

        # === 预计算 Grassmann 平方投影距离矩阵 — 专利权 8 ===
        # d²(B_n, B_{n'}) = 2r − 2 · ‖B_n^⊤ · B_{n'}‖_F²
        # 该矩阵被 ℒ_sub-align 与 ℒ_sub-sep 共同使用
        # 形状 [N, N] — 对角线为 0 (B_n 与自身距离), 离对角越大表示子空间越远
        dist = inputs.new_zeros((N, N))
        for i in range(N):
            Ui = basis[i]            # B_n, [D, r]
            UiT = Ui.t()             # B_n^⊤, [r, D]
            for j in range(N):
                Uj = basis[j]                        # B_{n'}, [D, r]
                M_ij = UiT @ Uj                      # B_n^⊤ · B_{n'}, [r, r]
                fro2 = (M_ij ** 2).sum()              # ‖·‖_F²
                # Grassmann 平方投影距离公式
                d2 = 2.0 * r - 2.0 * fro2
                # 数值稳健: clamp 到非负, 防止浮点误差导致负距离
                dist[i, j] = torch.clamp(d2, min=0.0)

        # === 构建跨模态对齐与正负样本掩码 ===
        # eye_mask: 对角掩码, 用于排除 anchor 与自身的配对
        eye_mask = torch.eye(N, device=device, dtype=torch.bool)
        # 同身份对: labels[i] == labels[j], 形状 [N, N] 的 bool 矩阵
        same_id = labels.unsqueeze(0).eq(labels.unsqueeze(1))            # 同身份对 [N, N]
        # 同模态对: modalities[i] == modalities[j]
        same_mod = modalities.unsqueeze(0).eq(modalities.unsqueeze(1))  # 同模态对
        # 跨模态对: 同模态的逻辑非
        cross_mod = ~same_mod                                            # 跨模态对

        # === 跨模态对齐项 ℒ_sub-align — 专利权 8 ===
        # 跨模态正样本集合 P× = {(n, n') | y_n = y_{n'}, m_n ≠ m_{n'}, n ≠ n'}
        # ℒ_sub-align = (1/|P×|) · Σ_{(n,n')∈P×} d²(B_n, B_{n'})
        # 三个条件相与: 同身份 & 跨模态 & 非自身
        mask_cross = same_id & cross_mod & (~eye_mask)
        if mask_cross.any():
            # 对 P× 中所有配对的平方距离取均值
            loss_align = dist[mask_cross].mean()
        else:
            # batch 内无合法跨模态正对时返回 0, 训练继续
            loss_align = dist.new_tensor(0.0)

        # === 边际分离项 ℒ_sub-sep (Triplet on Grassmann) — 专利权 8 ===
        # 正样本: 同 ID 且 n ≠ n' (含同模态与跨模态同身份对)
        pos_mask = same_id & (~eye_mask)
        # 负样本: 不同 ID (无论模态)
        neg_mask = ~same_id

        # anchor 必须同时存在正样本和负样本才能形成有效 triplet
        valid_anchor = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if valid_anchor.any():
            # batch-hard 正样本距离: 同 ID 中距离最大的 d²(B_n, B_{n'}), 即"最难正样本"
            # 通过将非正样本位置设为 -∞ 实现 masked max
            pos_dist = dist.clone()
            pos_dist[~pos_mask] = -1e6           # 屏蔽非正样本位置
            d_pos = pos_dist.max(dim=1).values  # [N] — 每个 anchor 的最难正样本距离

            # batch-hard 负样本距离: 不同 ID 中距离最近的 d²(B_n, B_{n'}), 即"最难负样本"
            # 通过将非负样本位置设为 +∞ 实现 masked min
            neg_dist = dist.clone()
            neg_dist[~neg_mask] = 1e6           # 屏蔽非负样本位置
            d_neg = neg_dist.min(dim=1).values  # [N] — 每个 anchor 的最难负样本距离

            # 过滤掉无效 anchor (没有同身份或没有异身份的样本)
            d_pos = d_pos[valid_anchor]
            d_neg = d_neg[valid_anchor]

            # hinge 损失: max(0, margin + d_pos − d_neg)
            # 当 d_neg ≥ d_pos + margin 时损失为 0, 否则惩罚到满足边际为止
            loss_sep = F.relu(self.margin + d_pos - d_neg).mean()
        else:
            # batch 内无合法 triplet 时返回 0
            loss_sep = dist.new_tensor(0.0)

        # === 身份子空间总损失 ℒ_sub — 专利权 1 步骤 S6 / 权 8 ===
        # ℒ_sub = λ_sub-ort·ℒ_sub-ort + λ_sub-align·ℒ_sub-align + λ_sub-sep·ℒ_sub-sep
        # 三项加权求和, 作为 ℒ_total 中 λ_1·ℒ_sub 的成分项返回
        total = self.lambda_ort * loss_ort \
              + self.lambda_align * loss_align \
              + self.lambda_sep * loss_sep
        return total


class OriTripletLoss(nn.Module):
    """Triplet 损失 ℒ_tri (batch-hard 形式) — 对应专利权 9 与权 1 第 5 步.

    在嵌入空间执行 batch-hard 三元组挖掘:
        ℒ_tri = Σ_n [ m_tri + max_{p∈P(n)} d_{n,p} − min_{q∈N(n)} d_{n,q} ]_+
    其中:
        d_{n,n'} = ‖f_n − f_{n'}‖_2 为嵌入间欧氏距离;
        P(n) / N(n) 分别为样本 n 的正样本集与负样本集;
        m_tri 为 Triplet 边际;
        [·]_+ 为 ReLU.

    与专利权 9 总损失 ℒ_total = ℒ_id + λ_aux·ℒ_id-aux + ℒ_tri + … 中的 ℒ_tri 项一致.

    输入:
        inputs:  [B, D] 嵌入特征 (内部会做 ℓ2 归一化)
        targets: [B]     身份标签

    输出:
        loss: 标量 Tensor, 即 ℒ_tri.

    参考: Hermans et al. "In Defense of the Triplet Loss for Person ReID",
          arXiv:1703.07737.
    """

    def __init__(self, batch_size, margin=0.3):
        """初始化 OriTripletLoss.

        Args:
            batch_size (int): 仅用于接口兼容, 实际未在内部使用 (工程冗余参数, 非权利要求范围).
            margin (float): Triplet 损失的边际 m_tri, 默认 0.3.
        """
        super(OriTripletLoss, self).__init__()
        # 关键超参数: Triplet margin m_tri, 对应专利权 9 公式中的 m_tri
        self.margin = margin
        # nn.MarginRankingLoss 内部即实现 max(0, -y*(x1-x2) + margin) 的 hinge 形式
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        """计算 batch-hard Triplet 损失.

        Args:
            inputs: feature matrix with shape (batch_size, feat_dim)
                嵌入特征矩阵, 形状 [B, D].
            targets: ground truth labels with shape (num_classes)
                身份标签向量, 形状 [B].

        Returns:
            loss: 标量 Tensor, 即 batch-hard ℒ_tri.
        """
        # 专利权 9 公式中 ℒ_tri 输入为归一化嵌入 f_n = Norm_ℓ2(e_{id,n}) (P1-1)
        # 此处保证欧氏距离在单位球面上计算, 与 d_{n,n'} = ‖f_n − f_{n'}‖_2 定义严格一致
        inputs = F.normalize(inputs, dim=1)
        n = inputs.size(0)  # batch 内样本数 B

        # === 计算成对欧氏距离矩阵 dist ∈ ℝ^{B×B} ===
        # Compute pairwise distance, replace by the official when merged
        # 利用 (a-b)^2 = a^2 + b^2 − 2ab 展开式, 避免显式 broadcast 大张量
        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)  # ‖f_i‖² 沿列广播
        dist = dist + dist.t()                                              # 加上 ‖f_j‖² 沿行广播
        # 使用新版 keyword-arg API: dist ← 1·dist + (-2)·(inputs @ inputs.t())
        # 旧式 addmm_(beta, alpha, mat1, mat2) 自 PyTorch 1.2 起被弃用, 必须改写为 addmm_(mat1, mat2, beta=..., alpha=...)
        dist = dist.addmm_(inputs, inputs.t(), beta=1, alpha=-2)            # 减去 2·f_i·f_j^⊤
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability  — 数值兜底防止 sqrt(负数)

        # === Batch-Hard 挖掘: 对每个 anchor 找"最难正样本"与"最难负样本" ===
        # For each anchor, find the hardest positive and negative
        # mask[i,j] = True ↔ targets[i] == targets[j], 即同身份指示矩阵, 形状 [B, B]
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        for i in range(n):
            # dist_ap: 同身份样本中距离最大的 (最难正样本) — d_pos
            dist_ap.append(dist[i][mask[i]].max().unsqueeze(0))
            # dist_an: 不同身份样本中距离最小的 (最难负样本) — d_neg
            dist_an.append(dist[i][mask[i] == 0].min().unsqueeze(0))
        dist_ap = torch.cat(dist_ap)  # [B] — 每个 anchor 的最难正样本距离
        dist_an = torch.cat(dist_an)  # [B] — 每个 anchor 的最难负样本距离

        # === 计算 margin ranking hinge 损失 ===
        # Compute ranking hinge loss
        # y=1 表示希望 dist_an > dist_ap, 即 MarginRankingLoss 等价于
        #   max(0, margin + dist_ap − dist_an), 与专利公式 ℒ_tri 一致
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)

        # === 训练诊断: 统计满足 d_an ≥ d_ap 的样本数 (非权利要求范围) ===
        # compute accuracy
        # correct 仅用于训练日志监控, 不参与梯度反传
        correct = torch.ge(dist_an, dist_ap).sum().item()
        return loss


# ============================================================================
# 以下为工程辅助 / 实验对照实现, 不在专利权利要求主路径中
# ============================================================================

# Adaptive weights
def softmax_weights(dist, mask):
    """对距离张量按 softmax 加权 (TripletLoss_WRT 的辅助函数, 非权利要求范围).

    Args:
        dist: 距离矩阵 [N, N].
        mask: 与 dist 同形的 0/1 掩码, 仅保留掩码位置参与 softmax.

    Returns:
        W: softmax 加权矩阵 [N, N], 行内 mask 位置和为 1.
    """
    # 数值稳健: 先减去行内最大值再做 exp, 避免溢出
    max_v = torch.max(dist * mask, dim=1, keepdim=True)[0]
    diff = dist - max_v
    # 仅在 mask 位置计算 exp, 加 1e-6 防止分母为 0
    Z = torch.sum(torch.exp(diff) * mask, dim=1, keepdim=True) + 1e-6 # avoid division by zero
    W = torch.exp(diff) * mask / Z
    return W

def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.

    工程辅助函数: 沿指定轴做 ℓ2 归一化 (与 F.normalize 等价, 兼容旧代码).

    Args:
      x: pytorch Variable
        输入张量.
      axis: int
        归一化沿用的轴, 默认 -1 (最后一维).
    Returns:
      x: pytorch Variable, same shape as input
        归一化后的张量, 形状不变.
    """
    # 加 1e-12 防止零向量除零
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x

class TripletLoss_WRT(nn.Module):
    """加权正则 Triplet 损失 (实验对照用, 主路径默认使用 OriTripletLoss).

    采用 softmax 加权而非 max/min, 对 batch 中各正/负样本对取加权和.
    与权 9 中 ℒ_tri 等价但实现细节略有差异, 仅供实验比较.

    工程定位: 本类属于备选实现, 不进入专利权利要求主路径, 仅用于消融对照.

    输入:
        inputs:  [B, D] 嵌入特征
        targets: [B]    身份标签
        normalize_feature: bool, 是否在内部做 ℓ2 归一化

    输出:
        loss:    标量 Tensor — 加权 SoftMargin Triplet 损失
        correct: int — 满足 d_an ≥ d_ap 的样本数 (训练监控)
    """

    def __init__(self):
        """初始化加权 Triplet 实验对照实现.

        采用 SoftMarginLoss: ℒ = log(1 + exp(−y·(d_neg − d_pos))),
        不显式设置 margin (隐式 margin), 与 OriTripletLoss 形成对照.
        """
        super(TripletLoss_WRT, self).__init__()
        # SoftMargin: 不显式 margin, 而以 log-exp 形式实现平滑 hinge
        self.ranking_loss = nn.SoftMarginLoss()

    def forward(self, inputs, targets, normalize_feature=False):
        """计算加权 Triplet 对照损失.

        Args:
            inputs: [B, D] 嵌入特征矩阵.
            targets: [B] 身份标签.
            normalize_feature: 是否在内部对 inputs 做 ℓ2 归一化.

        Returns:
            loss: 标量 Tensor, 加权 Triplet 损失.
            correct: int, 满足 d_neg ≥ d_pos 的样本数, 用于训练日志.
        """
        # 可选 ℓ2 归一化分支 (与专利权 9 中 P1-1 操作一致)
        if normalize_feature:
            inputs = normalize(inputs, axis=-1)
        # 计算 [B, B] 成对欧氏距离矩阵
        dist_mat = pdist_torch(inputs, inputs)

        N = dist_mat.size(0)
        # === 构建同身份 / 异身份指示矩阵 ===
        # shape [N, N]
        is_pos = targets.expand(N, N).eq(targets.expand(N, N).t()).float()  # 同身份 = 1
        is_neg = targets.expand(N, N).ne(targets.expand(N, N).t()).float()  # 异身份 = 1

        # === 分离正/负样本距离矩阵 ===
        # `dist_ap` means distance(anchor, positive)
        # both `dist_ap` and `relative_p_inds` with shape [N, 1]
        dist_ap = dist_mat * is_pos    # 仅保留正样本对距离, 其余位置置 0
        dist_an = dist_mat * is_neg    # 仅保留负样本对距离, 其余位置置 0

        # === 用 softmax 加权代替 hard max/min ===
        # 对正样本距离做正向 softmax 加权 — 距离越大权重越高 (强调难正样本)
        weights_ap = softmax_weights(dist_ap, is_pos)
        # 对负样本距离做负向 softmax 加权 — 距离越小权重越高 (强调难负样本)
        weights_an = softmax_weights(-dist_an, is_neg)
        # 加权求和得到每个 anchor 的"软最远正样本"与"软最近负样本"距离
        furthest_positive = torch.sum(dist_ap * weights_ap, dim=1)  # [N]
        closest_negative = torch.sum(dist_an * weights_an, dim=1)   # [N]

        # === SoftMargin 损失: log(1 + exp(−(d_neg − d_pos))) ===
        y = furthest_positive.new().resize_as_(furthest_positive).fill_(1)
        loss = self.ranking_loss(closest_negative - furthest_positive, y)


        # 训练诊断指标 (非权利要求范围)
        # compute accuracy
        correct = torch.ge(closest_negative, furthest_positive).sum().item()
        return loss, correct

def pdist_torch(emb1, emb2):
    '''
    compute the eucilidean distance matrix between embeddings1 and embeddings2
    using gpu

    工程辅助函数: GPU 上批量计算欧氏距离矩阵.

    Args:
        emb1: [M, D] 嵌入矩阵 1.
        emb2: [N, D] 嵌入矩阵 2.

    Returns:
        dist_mtx: [M, N] 欧氏距离矩阵,
            其中 dist_mtx[i, j] = ‖emb1[i] − emb2[j]‖_2.
    '''
    m, n = emb1.shape[0], emb2.shape[0]
    # 利用 (a-b)^2 = a^2 + b^2 − 2ab 展开式提升数值效率
    emb1_pow = torch.pow(emb1, 2).sum(dim = 1, keepdim = True).expand(m, n)   # ‖emb1‖² 沿列广播 [M, N]
    emb2_pow = torch.pow(emb2, 2).sum(dim = 1, keepdim = True).expand(n, m).t()  # ‖emb2‖² 沿行广播 [M, N]
    dist_mtx = emb1_pow + emb2_pow
    # in-place 减去 2·emb1·emb2^⊤
    # 使用新版 keyword-arg API 替换已弃用的 addmm_(1, -2, emb1, emb2.t());
    # 形式: dist_mtx ← 1·dist_mtx + (-2)·(emb1 @ emb2.t())
    dist_mtx = dist_mtx.addmm_(emb1, emb2.t(), beta=1, alpha=-2)
    # dist_mtx = dist_mtx.clamp(min = 1e-12)
    # clamp 下界后开方, 避免浮点误差导致 sqrt(负数) 报错
    dist_mtx = dist_mtx.clamp(min = 1e-12).sqrt()
    return dist_mtx


def pdist_np(emb1, emb2):
    '''
    compute the eucilidean distance matrix between embeddings1 and embeddings2
    using cpu

    工程辅助函数: CPU/NumPy 上计算欧氏距离平方矩阵 (注意返回的是距离平方, 未开方).

    Args:
        emb1: [M, D] NumPy 嵌入矩阵 1.
        emb2: [N, D] NumPy 嵌入矩阵 2.

    Returns:
        dist_mtx: [M, N] 欧氏距离平方矩阵,
            其中 dist_mtx[i, j] = ‖emb1[i] − emb2[j]‖_2².
    '''
    m, n = emb1.shape[0], emb2.shape[0]
    # 与 GPU 版相同的 (a-b)^2 = a^2 + b^2 − 2ab 展开
    emb1_pow = np.square(emb1).sum(axis = 1)[..., np.newaxis]   # [M, 1]
    emb2_pow = np.square(emb2).sum(axis = 1)[np.newaxis, ...]   # [1, N]
    dist_mtx = -2 * np.matmul(emb1, emb2.T) + emb1_pow + emb2_pow  # [M, N]
    # dist_mtx = np.sqrt(dist_mtx.clip(min = 1e-12))
    # 注: 此处未开方, 调用方若需要欧氏距离需自行 sqrt (工程辅助, 非权利要求范围)
    return dist_mtx
