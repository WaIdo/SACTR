# ============================================================================
# 文件: model.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: 顶层网络 embed_net 与各核心子模块定义
#       - 双流骨干网络 (权 1 / 权 3)
#       - 多特征对齐模块 MFA (权 1)
#       - 跨令牌混合器 CTM (权 3)
#       - 自/跨重建对齐 XRA (权 4)
#       - 中层线索注入 + 自适应融合 (权 5)
#       - 邻域扩展 ShiftExpand (权 6 / 权 7)
# 详细对应关系参见同目录 "专利-代码对应表.md"
# ============================================================================

import torch
import torch.nn as nn
from torch.nn import init
from resnet import resnet50, resnet18
import torch.nn.functional as F
from typing import Optional, Dict
import math

from sactr_blocks import (
    FuseBlock,        # 权 4: 融合算子 F (用于跨重建)
    DecoupleBlock,    # 权 4: 模态特定解耦器 D_v / D_IR
    BasicConv,        # 通用卷积块 (Conv+BN+ReLU)
    CrossQuery,       # 权 3: 跨令牌查询 CTQ
    ShiftInject,      # 权 6: 可学习的位移向量 v_k 与尺度系数 s_k
    ShiftStrategy,    # ShiftInject 策略枚举
    DualExpertHead,   # 工程性辅助头, 不在权利要求保护范围内
    dual_expert_losses,
)

class Normalize(nn.Module):
    """ℓ_p 范数归一化算子. 默认 p=2 对应专利 Norm_ℓ2(·).

    用于推理阶段对最终融合嵌入 e_fused, BNNeck 嵌入 e_id, 扩展嵌入
    e_exp 三类向量做 ℓ_2 归一化, 以匹配权 10 中加性集成相似度的输入要求.
    """

    def __init__(self, power=2):
        """初始化范数算子.

        参数:
          power : 范数阶数 p, 默认 2 即 ℓ_2 范数.
        """
        super(Normalize, self).__init__()
        self.power = power  # 范数阶数 p (专利中固定为 2, 即 ℓ_2 归一化)

    def forward(self, x):
        """ℓ_p 归一化前向: out = x / ‖x‖_p (按行/样本维度归一化).

        参数:
          x : [B, D] 待归一化的嵌入向量
        返回:
          out : [B, D] 满足 ‖out‖_p = 1 的归一化向量
        """
        # 计算每行 (每个样本) 的 ℓ_p 范数; sum(1) 沿通道维求和, keepdim 用于广播
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)  # [B, 1]
        out = x.div(norm)  # 广播除法, 得到单位范数向量, 形状 [B, D]
        return out


# #####################################################################
# 通用权重初始化辅助函数 (非权利要求范围, 工程实践常用配方)
# #####################################################################
def weights_init_kaiming(m):
    """Kaiming He 初始化策略 — 用于 Conv / Linear / BN1d 层.

    Conv 使用 fan_in 模式 (适配 ReLU 后向传播方差守恒);
    Linear 使用 fan_out 模式 + 零偏置;
    BatchNorm1d 权重初始为 N(1.0, 0.01), 偏置为 0.
    非权利要求范围, 仅为常用工程初始化配方.
    """
    classname = m.__class__.__name__
    # print(classname)
    if classname.find('Conv') != -1:
        # 卷积层: Kaiming 正态初始化, 适用于 ReLU 激活函数前向传播方差守恒
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        # 全连接层: 同样使用 Kaiming, 但模式为 fan_out (考虑反向传播方差)
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.zeros_(m.bias.data)  # 偏置项置零, 防止初始 bias 偏移
    elif classname.find('BatchNorm1d') != -1:
        # BN 层: γ 初始为接近 1 的小扰动, β 初始为 0, 使初始 BN 近似恒等映射
        init.normal_(m.weight.data, 1.0, 0.01)
        init.zeros_(m.bias.data)

def weights_init_classifier(m):
    """分类器线性层专用初始化 — 小方差正态分布.

    适用于 ID 分类器 self.classifier 的权重, 使初始 logits 接近零均匀分布,
    交叉熵损失在初始阶段更加稳定.
    非权利要求范围, 工程实践.
    """
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        # 分类层权重使用极小标准差 (0.001) 的正态分布, 防止初始 logits 过大
        init.normal_(m.weight.data, 0, 0.001)
        if m.bias is not None:
            init.zeros_(m.bias.data)


class ChannelNorm(nn.Module):
    """通道标准化算子 CN(·) — 对应专利权 4.

    在通道维做零均值单位方差标准化, 公式:
        CN(x)_{b,c,h,w} = (x_{b,c,h,w} - μ_{b,h,w}) / σ_{b,h,w}
    其中 μ, σ 分别为沿通道维计算的均值与标准差.

    用途: 在自重建 ℒ_sr 与跨重建 ℒ_cr 的 L1 损失之前对精炼特征图与
    解码输出做通道标准化, 抑制模态尺度差异.
    """

    def __init__(self, eps: float = 1e-6):
        """初始化通道标准化算子.

        参数:
          eps : 数值稳定项, 避免除以 0 的小常数 (默认 1e-6)
        """
        super().__init__()
        self.eps = eps  # 数值稳定项 ε, 加在方差上避免除零

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """通道维标准化前向 — 沿 C 轴计算均值/方差.

        参数:
          x : [B, C, H, W] 输入特征图
        返回:
          标准化后特征图, 形状与输入相同
        """
        # 沿通道维 (dim=1) 计算逐空间位置的均值 μ, 形状 [B, 1, H, W]
        mean = x.mean(dim=1, keepdim=True)
        # 沿通道维计算无偏=False 的方差 (与 BatchNorm 一致), 加 eps 再开根号得 σ
        std = x.var(dim=1, keepdim=True, unbiased=False).add(self.eps).sqrt()
        # 标准化: (x - μ) / σ; 广播运算保持原形状 [B, C, H, W]
        return (x - mean) / std


class XRADecoder(nn.Module):
    """跨模态共享解码器 R — 对应专利权 4.

    由 3 层 3x3 卷积构成的轻量解码网络, 前两层带 BN+ReLU, 末层仅卷积.
    在 XRA 模块中同时承担两种角色:
      - 自重建支路:  F_sr^m = R(E^m)       (E^m 为单模态特征)
      - 跨重建支路:  F_cr^m = R(F_fus)     (F_fus 为融合特征)
    两路共享同一个解码器 R, 确保自重建与跨重建在同一表示空间对齐.
    """

    def __init__(self, channels: int):
        """初始化共享解码器 R.

        参数:
          channels : 输入/输出通道数 (= stage-3 特征图通道数, 一般为 1024)
        """
        super().__init__()
        # 三层 3x3 卷积串联 — 前两层 Conv+BN+ReLU, 末层仅 Conv (恢复原始特征分布)
        # 末层不加 BN/ReLU 是因为后续要与原始 F_{3,ref} 做 L1 距离, 需要保留原特征空间分布
        self.decode = nn.Sequential(
            BasicConv(channels, channels, kernel_size=3, stride=1, relu=True, norm=True),
            BasicConv(channels, channels, kernel_size=3, stride=1, relu=True, norm=True),
            BasicConv(channels, channels, kernel_size=3, stride=1, relu=False, norm=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """解码器前向 — 三层卷积级联映射.

        参数:
          x : [B, C, H, W] 输入特征 (E^m 或 F_fus)
        返回:
          [B, C, H, W] 解码后特征 (F_sr^m 或 F_cr^m)
        """
        return self.decode(x)


class XRABlock(nn.Module):
    """跨模态特征空间重构对齐模块 — 对应专利权 4.

    XRA = XReconAlign (自重建 Self-Reconstruction + 跨重建 Cross-Reconstruction).
    输入为经 CTM 精炼后的双模态特征图 F_{3,ref}^V, F_{3,ref}^IR;
    输出为自重建损失 ℒ_sr, 跨重建损失 ℒ_cr 及其加权总损失 ℒ_xra.

    组成:
      ffm     : FuseBlock — 融合算子 F, 计算 F_fus = F(F_{3,ref}^V, F_{3,ref}^IR)
      fdm_v   : DecoupleBlock — 模态特定解耦器 D_v,  得到 E^V
      fdm_r   : DecoupleBlock — 模态特定解耦器 D_IR, 得到 E^IR
      decoder : XRADecoder — 跨模态共享解码器 R, 同时用于自/跨重建
      norm    : ChannelNorm — 通道标准化 CN(·), 用于损失计算前归一化

    损失定义 (权 4):
      ℒ_sr  = (1/2) · Σ_{m∈{V,IR}} ‖CN(F_{3,ref}^m) − CN(F_sr^m)‖_1
      ℒ_cr  = (1/2) · Σ_{m∈{V,IR}} ‖CN(F_{3,ref}^m) − CN(F_cr^m)‖_1
              + β · Σ_{m∈{V,IR}} Δcos(F_{3,ref}^m, F_cr^m)
      ℒ_xra = λ_sr · ℒ_sr + λ_cr · ℒ_cr

    其中 Δcos(A,B) = 1 − cos(vec(A), vec(B)), β 为余弦差距加权系数.
    """

    def __init__(self, channels: int, lambda_sr: float, lambda_cr: float, beta: float):
        """初始化 XRA 模块.

        参数:
          channels  : 输入特征图通道数 (一般为 1024 即 stage-3 通道数)
          lambda_sr : 自重建损失权重 λ_sr (权 4)
          lambda_cr : 跨重建损失权重 λ_cr (权 4)
          beta      : 余弦差距加权系数 β (权 4)
        """
        super().__init__()
        # ==== 超参数配置 - 专利权 4 ====
        self.channels = channels       # 特征通道数 C, 与 stage-3 输出对齐
        self.lambda_sr = lambda_sr     # 专利 λ_sr — 自重建损失权重
        self.lambda_cr = lambda_cr     # 专利 λ_cr — 跨重建损失权重
        self.beta = beta               # 专利 β    — 余弦差距加权系数

        # ==== 子模块构造 - 严格对应专利 v17 权 4 实施方式 ====
        self.norm = ChannelNorm()                                            # 通道标准化 CN(·)
        self.ffm = FuseBlock(in_channels=channels, out_channels=channels)    # 融合算子 F
        # single-scale decoupler
        # 模态特定解耦器 D_v / D_IR, 实施方式 v17: D_m(X) = X − SA(X)
        self.fdm_v = DecoupleBlock([channels])                               # D_v 可见光解耦
        self.fdm_r = DecoupleBlock([channels])                               # D_IR 红外解耦
        self.decoder = XRADecoder(channels)                                  # 共享解码器 R

    def cosine_gap(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """余弦差距 Δcos(A, B) = 1 − cos(vec(A), vec(B)) — 专利权 4.

        将张量展平后计算余弦相似度, 再取 1 与之差得到差距.
        在跨重建损失 ℒ_cr 中作为模态间方向一致性的额外约束.
        """
        return 1.0 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1).mean()

    def forward(self, f_vis: torch.Tensor, f_ir: torch.Tensor) -> Dict[str, torch.Tensor]:
        # === 第 1 步: 跨模态融合 — 权 4 中的 F_fus = F(F_{3,ref}^V, F_{3,ref}^IR) ===
        f_fus = self.ffm(f_vis, f_ir)

        # === 第 2 步: 模态特定解耦 — 权 4 中的 E^m = D_m(F_{3,ref}^m) ===
        # DecoupleBlock 内部用空间注意力 SA 抽取模态特异性, 然后从原特征中减去
        f_vis_enc = self.fdm_v([f_vis], [f_vis])[0]
        f_ir_enc = self.fdm_r([f_ir], [f_ir])[0]

        # === 第 3 步: 自/跨重建 — 权 4 中的 F_sr^m = R(E^m), F_cr^m = R(F_fus) ===
        # 自重建走解耦器输出, 验证 D_m 是否充分提取模态信息;
        # 跨重建走融合输出, 验证 F_fus 是否携带可还原任一模态的共同信息;
        # 二者共享同一个解码器 R, 这是 XRA 的关键设计.
        f_vis_sr = self.decoder(f_vis_enc)
        f_ir_sr = self.decoder(f_ir_enc)
        # 共享解码器 R 对融合特征 F_fus 仅前向一次, V/IR 跨重建均使用同一输出 (P1-3)
        f_cr = self.decoder(f_fus)
        f_vis_cr = f_cr
        f_ir_cr = f_cr

        # === 第 4 步: 通道标准化 — 权 4 中的 CN(·), 抑制模态尺度差异 ===
        n_vis, n_ir = self.norm(f_vis), self.norm(f_ir)
        n_vis_sr, n_ir_sr = self.norm(f_vis_sr), self.norm(f_ir_sr)
        # 共享 CR 输出仅做一次通道标准化
        n_cr = self.norm(f_cr)
        n_vis_cr, n_ir_cr = n_cr, n_cr

        # === 第 5 步: 自重建损失 ℒ_sr — 权 4 ===
        # ℒ_sr = (1/2) · Σ_{m∈{V,IR}} ‖CN(F_{3,ref}^m) − CN(F_sr^m)‖_1
        loss_sr_vis = F.l1_loss(n_vis, n_vis_sr)
        loss_sr_ir = F.l1_loss(n_ir, n_ir_sr)
        loss_sr = 0.5 * (loss_sr_vis + loss_sr_ir)

        # === 第 6 步: 跨重建损失 ℒ_cr — 权 4 ===
        # ℒ_cr = (1/2) · Σ_{m∈{V,IR}} ‖CN(F_{3,ref}^m) − CN(F_cr^m)‖_1
        #        + β · Σ_{m∈{V,IR}} Δcos(F_{3,ref}^m, F_cr^m)
        # 注: 余弦差距在 CN 通道标准化空间内计算, 与 L1 项保持同一表征空间 (P1-2)
        loss_cr_vis = F.l1_loss(n_vis, n_vis_cr)
        loss_cr_ir = F.l1_loss(n_ir, n_ir_cr)
        cos_gap = self.cosine_gap(n_vis, n_vis_cr) + self.cosine_gap(n_ir, n_ir_cr)
        loss_cr = 0.5 * (loss_cr_vis + loss_cr_ir) + self.beta * cos_gap

        # === 第 7 步: XRA 总损失 — 权 4 ===
        # ℒ_xra = λ_sr · ℒ_sr + λ_cr · ℒ_cr
        # (本仓库内部以 loss_cra 命名, 与专利 ℒ_xra 等价)
        loss_cra = self.lambda_sr * loss_sr + self.lambda_cr * loss_cr

        return {
            'loss_sr': loss_sr,    # 专利 ℒ_sr
            'loss_cr': loss_cr,    # 专利 ℒ_cr
            'loss_cra': loss_cra,  # 专利 ℒ_xra (此处别名 cra = cross-recon-align)
        }

# ============================================================================
# 邻域扩展模块 ShiftExpand — 对应专利权 6 / 权 7
# ============================================================================


class ShiftExpand(nn.Module):
    """邻域扩展模块 ShiftExpand — 对应专利权 6 与权 7.

    以最终融合嵌入 e_fused 为中心 e^(0), 在嵌入空间生成 K 个邻域样本 e^(k):
        e^(k) = e + μ_k(e) · s_k · v_k,   k = 1, 2, …, K
    其中:
      v_k ∈ ℝ^D   - 全局可学习的位移方向 (对应代码 shift_mod.shift[0])
      s_k ∈ ℝ     - 全局可学习的尺度系数 (对应代码 shift_mod.shift_scale[0])
      μ_k(e)      - 样本相关门控 σ(h_k(e)) (对应代码 mu_mlps[k])

    同时实现权 7 中的中心对齐损失 ℒ_shift:
        ℒ_shift = (γ / (2BK)) · Σ_n Σ_k ‖e_n^(k) − c_{y_n}‖_2^2
    其中 c_y 为运行类中心 (registered buffer self.centers), 通过动量 η 更新:
        c_y ← η · c_y + (1 − η) · e_y_mean

    参数:
      dim             - 嵌入维度 D
      k_shifts        - 邻域样本数 K (专利中默认 K = 2 在 CMShipReID 实验)
      gamma_align     - 中心对齐损失权重 γ
      num_classes     - 类别总数 (用于 self.centers 大小)
      center_momentum - 类中心动量系数 η
    """

    def __init__(self, dim: int, k_shifts: int = 2, gamma_align: float = 0.3,
                 num_classes: Optional[int] = None, center_momentum: float = 0.9):
        """初始化 ShiftExpand.

        参数:
          dim             : 嵌入维度 D (= pool_dim, ResNet-50 stage-4 通道数 2048)
          k_shifts        : 邻域样本数 K (专利权 6 默认 K=2)
          gamma_align     : 中心对齐损失权重 γ (专利权 7)
          num_classes     : 类别总数, 用于运行类中心 buffer 尺寸 (None 时退化为 batch 内伪中心)
          center_momentum : 类中心动量系数 η (专利权 7, 默认 0.9)
        """
        super().__init__()
        # ==== 超参数配置 - 专利权 6 / 权 7 ====
        self.dim = dim                            # 嵌入维度 D
        self.k_shifts = k_shifts                  # 邻域样本数 K
        self.gamma_align = gamma_align            # 中心对齐损失权重 γ
        self.num_classes = num_classes            # 类别总数 (供 self.centers 使用)
        self.center_momentum = center_momentum    # 类中心动量 η
        # K 个 ShiftInject 模块, 每个保存一组 (v_k, s_k); 专利权 6 的位移方向/尺度
        self.shifts = nn.ModuleList(
            [ShiftInject(num_layers=1, hidden_dim=dim,
                         strategy=ShiftStrategy.VECTOR_SHIFT | ShiftStrategy.LEARNABLE_SHIFT_SCALE,
                         shift_scale_init_value=1.0) for _ in range(k_shifts)]
        )
        # K 个轻量线性头 h_k(·): Linear(D→D/2) → ReLU → Linear(D/2→1); 专利权 6
        self.mu_mlps = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(inplace=True),
                                                    nn.Linear(dim // 2, 1)) for _ in range(k_shifts)])
        # 运行类中心 c_y - 专利权 7, 形状 [num_classes, D]
        if num_classes is not None:
            self.register_buffer('centers', torch.zeros(num_classes, dim))
            self.register_buffer('center_counts', torch.zeros(num_classes))
        else:
            self.centers = None
            self.center_counts = None

    def forward(self, emb: torch.Tensor, labels: Optional[torch.Tensor] = None,
                center_src: Optional[torch.Tensor] = None):
        """前向 — 生成 (K+1) 个邻域样本并计算中心对齐损失.

        参数:
          emb        : [B, D]  最终融合嵌入 e_fused (作为邻域中心 e^(0))
          labels     : [B]     样本身份标签 y, 用于运行类中心查找与更新
          center_src : [B, D]  (可选) 用于更新 c_y 的源向量;
                                若提供, 类中心按其均值动量更新 (专利权 7: e_y 为 e_id 均值);
                                若 None, 退化为用 emb 自身 (向后兼容旧调用).

        返回:
          emb_exp    : [(K+1)·B, D]  扩展嵌入 (按分支顺序拼接, 第 0 段为 e^(0))
          loss_align : 标量, 中心对齐损失 ℒ_shift (训练时启用, 推理时为 0)
        """
        B, D = emb.shape
        expanded = [emb]      # 第 0 个分支即原嵌入 e^(0) = e_fused
        mu_list = []
        # === 生成 K 个邻域样本 e^(k) — 专利权 6 中的核心公式 ===
        for shift_mod, mlp in zip(self.shifts, self.mu_mlps):
            mu = torch.sigmoid(mlp(emb)).squeeze(-1)  # μ_k(e) = σ(h_k(e)),  [B]
            mu_list.append(mu)
            shift_vec = shift_mod.shift[0]            # v_k ∈ ℝ^D, 全局可学习位移方向
            scale = shift_mod.shift_scale[0]          # s_k ∈ ℝ,  全局可学习尺度
            # e^(k) = e + μ_k(e) · s_k · v_k
            expanded.append(torch.nan_to_num(emb + mu.unsqueeze(1) * (scale * shift_vec)))
        emb_exp = torch.cat(expanded, dim=0)          # 形状 [(K+1)·B, D]
        emb_exp = torch.nan_to_num(emb_exp)

        # === 中心对齐损失 ℒ_shift — 专利权 7 ===
        loss_align = emb.new_zeros(())
        if labels is not None and self.gamma_align > 0:
            # 专利权 7: e_y = 本批次内同 ID 样本 e_id 的均值 (而非 e^(0)/e_fused 自身).
            # 本模块按权 6 公式重构 e_id = ½·(e^(0) + e_exp), 其中 e_exp = (1/K)·Σ e^(k),
            # 再以该 e_id 作为类中心动量更新源, 严格符合专利 v18 描述.
            # 若调用方显式传入 center_src, 优先采用 (留作未来扩展, 当前主路径不传).
            if center_src is not None:
                center_input = center_src
            elif len(expanded) > 1:
                # 按权 6 公式即时构造 e_id
                exp_mean = sum(expanded[1:]) / float(len(expanded) - 1)  # e_exp = mean(e^(1..K))
                center_input = 0.5 * (emb + exp_mean)                    # e_id = ½·(e^(0) + e_exp)
            else:
                # 退化: 未启用扩展时 e_id = e^(0) = emb
                center_input = emb
            if self.centers is not None and self.center_counts is not None:
                # 动量更新运行类中心: c_y ← η · c_y + (1 − η) · e_y_mean
                # 专利权 7 中以 η 控制中心更新速度, 首次更新时 η=0 直接赋值
                with torch.no_grad():
                    for lbl in labels.unique():
                        if lbl < 0 or lbl >= self.centers.size(0):
                            continue
                        mask = labels == lbl
                        if mask.any():
                            # 用 e_id (或 emb 兜底) 在本批次同 ID 上取均值 → e_y
                            cls_mean = center_input[mask].mean(dim=0)
                            cnt = self.center_counts[lbl].item()
                            m = self.center_momentum if cnt > 0 else 0.0
                            self.centers[lbl] = m * self.centers[lbl] + (1 - m) * cls_mean
                            self.center_counts[lbl] = cnt + 1
                # 查表得到每个样本对应类别的中心 c_{y_n}
                ctx = self.centers[labels].detach()
            else:
                # 退化情形: 无 num_classes 时用 batch 内同 ID 的均值作为伪中心
                ctx = torch.zeros_like(emb)
                for lbl in labels.unique():
                    mask = labels == lbl
                    if mask.any():
                        ctx[mask] = center_input[mask].mean(dim=0, keepdim=True)
            # 计算 ‖e_n^(k) − c_{y_n}‖_2^2 并对 K 个分支求均值, 再加权 γ
            align_terms = []
            for exp in expanded[1:]:
                align_terms.append((exp - ctx).pow(2).sum(dim=1))
            if align_terms:
                loss_align = self.gamma_align * torch.cat(align_terms).mean()

        return emb_exp, loss_align

# ============================================================================
# 跨令牌混合器 CrossTokenMixer (CTM) — 对应专利权 1 / 权 3
# ============================================================================


class CrossTokenMixer(nn.Module):
    """跨令牌混合器 CTM — 对应专利权 3.

    在 token 空间执行双向跨注意力, 生成可见光、红外两个方向的跨模态注意力图
    A^{V←IR}, A^{IR←V}, 同时受局部性掩码 M 约束以局部化跨模态交互.

    流程 (权 3):
      1. 将 stage-3 特征图 F_3^V, F_3^IR 在空间维展平为令牌序列
         T^V = flat(F_3^V), T^IR = flat(F_3^IR) ∈ ℝ^{B×S×C}
      2. 引入可学习的 Q/K/V 投影矩阵, 计算
         A^{V←IR} = softmax(Q^V · (K^IR)^⊤ / √d)
         A^{IR←V} = softmax(Q^IR · (K^V)^⊤ / √d)
      3. 残差更新令牌:
         T^V_out = T^V + λ_attn · A^{V←IR} · V^IR
         T^IR_out = T^IR + λ_attn · A^{IR←V} · V^V
      4. 局部性掩码 M_{p,q} = 𝟙{|Δx| ≤ r_loc ∧ |Δy| ≤ r_loc} 约束注意力空间局部性
      5. 局部性正则损失:
         ℒ_loc = λ_loc · Σ_{A ∈ {A^{V←IR}, A^{IR←V}}} ‖A ⊙ (1 − M)‖_1
      6. 混合特征图:
         F_{3,mix}^m = F_3^m + α · (F̃_3^m − F_3^m)
         其中 α 为残差稳定系数, F̃_3^m 为 token 空间反映射回的特征图

    与跨令牌查询 CTQ (CrossQuery) 配合使用, CTQ 用于进一步序贯精炼到
    精炼特征图 F_{3,ref}^m, 作为 XRA 模块的输入.
    """

    def __init__(self, channels: int, attn_dim: Optional[int] = None, lambda_attn: float = 1.0,
                 lambda_corr: float = 0.0, corr_radius: int = 3,
                 use_ctq: bool = False, alpha_mix: float = 0.5):
        """初始化跨令牌混合器 CTM.

        参数:
          channels    : 输入特征图通道数 C (= stage-3 通道数, 一般 1024)
          attn_dim    : Q/K/V 投影后的维度 d (默认 = channels)
          lambda_attn : 注意力残差系数 λ_attn (权 3 中令牌更新公式)
          lambda_corr : 局部性正则损失权重 λ_loc (权 3, =0 时禁用 ℒ_loc)
          corr_radius : 局部半径 r_loc (权 3, 默认 3 表示 7x7 邻域)
          use_ctq     : 是否启用跨令牌查询 CTQ (权 3 序贯精炼)
          alpha_mix   : 混合特征图残差稳定系数 α (权 3, 默认 0.5)
        """
        super().__init__()
        # ==== 超参数配置 - 专利权 3 ====
        self.channels = channels                          # 输入通道数 C
        self.attn_dim = attn_dim or channels              # Q/K/V 投影维度 d
        self.lambda_attn = lambda_attn                    # 注意力残差系数 λ_attn
        self.lambda_corr = lambda_corr                    # 局部性正则权重 λ_loc
        self.corr_radius = corr_radius                    # 局部半径 r_loc
        self.use_ctq = use_ctq                            # 是否启用 CTQ
        self.alpha_mix = alpha_mix                        # 残差稳定系数 α (混合公式)
        # Lazy init CTQ (depends on spatial size)
        # 延迟初始化 CTQ — 因为 CrossQuery 需要在 forward 时获知空间尺寸 (H, W)
        self.ctq_fwd_v = None                             # 可见光方向 CTQ 模块
        self.ctq_fwd_r = None                             # 红外方向 CTQ 模块
        self._ctq_shape = None                            # 缓存当前 CTQ 对应的 (H, W)

        # 可见光模态 Q/K/V 投影矩阵 - 专利权 3 中的 W_Q^V, W_K^V, W_V^V
        self.q_v = nn.Linear(channels, self.attn_dim, bias=True)
        self.k_v = nn.Linear(channels, self.attn_dim, bias=True)
        self.v_v = nn.Linear(channels, self.attn_dim, bias=True)
        # 红外模态 Q/K/V 投影矩阵 - 专利权 3 中的 W_Q^IR, W_K^IR, W_V^IR
        self.q_r = nn.Linear(channels, self.attn_dim, bias=True)
        self.k_r = nn.Linear(channels, self.attn_dim, bias=True)
        self.v_r = nn.Linear(channels, self.attn_dim, bias=True)
        # 输出投影 (token → 特征通道空间)
        self.out_v = nn.Linear(self.attn_dim, channels, bias=True)
        self.out_r = nn.Linear(self.attn_dim, channels, bias=True)

    def _compute_local_mask(self, H: int, W: int, device):
        """构建局部性掩码 M - 专利权 3 中的 M_{p,q} = 𝟙{|Δx| ≤ r_loc ∧ |Δy| ≤ r_loc}.

        将 H×W 网格上每对位置 (p, q) 的坐标差 (Δx, Δy) 与预设局部半径 r_loc 比较,
        距离不超过 r_loc 的位置对掩码为 1 (允许注意力交互), 否则为 0.

        返回:
          M ∈ {0, 1}^{S×S}, S = H·W; 若 λ_loc ≤ 0 则返回 None (不启用局部性损失).
        """
        if self.lambda_corr <= 0:
            return None
        idxs = torch.arange(H * W, device=device)
        ys = idxs // W
        xs = idxs % W
        dist_ok = (ys[:, None] - ys[None, :]).abs() <= self.corr_radius
        dist_ok = dist_ok & ((xs[:, None] - xs[None, :]).abs() <= self.corr_radius)
        return dist_ok.float()

    def forward(self, f_vis: torch.Tensor, f_ir: torch.Tensor):
        """跨令牌混合器前向 - 专利权 3 的双向跨注意力机制.

        输入:
          f_vis : [B, C, H, W]  经 MFA 对齐后的 stage-3 可见光特征图 F_3^V
          f_ir  : [B, C, H, W]  经 MFA 对齐后的 stage-3 红外特征图 F_3^IR

        输出:
          f_vis_mix : [B, C, H, W]  混合特征图 F_{3,mix}^V (或经 CTQ 后的 F_{3,ref}^V)
          f_ir_mix  : [B, C, H, W]  混合特征图 F_{3,mix}^IR
          loss_corr : 标量, 局部性正则损失 ℒ_loc (推理时为 None)
        """
        B, C, H, W = f_vis.shape
        # === 第 1 步: 展平为令牌序列 — 专利权 3 ===
        # T^V = flat(F_3^V), T^IR = flat(F_3^IR) ∈ ℝ^{B × S × C}, S = H·W
        Tv = f_vis.flatten(2).transpose(1, 2)  # [B, S, C]
        Tr = f_ir.flatten(2).transpose(1, 2)

        # === 第 2 步: Q/K/V 投影 — 权 3 中的 Q^m, K^m, V^m ===
        qv = self.q_v(Tv)
        kv = self.k_v(Tv)
        vv = self.v_v(Tv)

        qr = self.q_r(Tr)
        kr = self.k_r(Tr)
        vr = self.v_r(Tr)

        # === 第 3 步: 双向跨注意力图 A^{V←IR}, A^{IR←V} — 专利权 3 ===
        # A^{V←IR} = softmax(Q^V · (K^IR)^⊤ / √d)
        # A^{IR←V} = softmax(Q^IR · (K^V)^⊤ / √d)
        scale = 1.0 / math.sqrt(self.attn_dim)
        Avr = torch.softmax(torch.bmm(qv, kr.transpose(1, 2)) * scale, dim=-1)  # [B, S, S]
        Arv = torch.softmax(torch.bmm(qr, kv.transpose(1, 2)) * scale, dim=-1)

        # === 第 4 步: 令牌更新 — 权 3 的残差形式 ===
        # T^V_out = T^V + λ_attn · A^{V←IR} · V^IR
        # T^IR_out = T^IR + λ_attn · A^{IR←V} · V^V
        Tv_out = Tv + self.lambda_attn * torch.bmm(Avr, vr)
        Tr_out = Tr + self.lambda_attn * torch.bmm(Arv, vv)

        Tv_out = self.out_v(Tv_out)
        Tr_out = self.out_r(Tr_out)

        # 将令牌反映射回 H×W 特征图 (上采样/重塑算子 Up(·))
        # 此处的 tilde 即专利 v17 中的 F̃_3^V / F̃_3^IR (经 CTM 双向跨注意力得到的暂态精炼特征图)
        tilde_vis = Tv_out.transpose(1, 2).view(B, C, H, W)
        tilde_ir = Tr_out.transpose(1, 2).view(B, C, H, W)

        # === 第 6 步: 局部性正则损失 ℒ_loc — 专利权 3 ===
        # ℒ_loc = λ_loc · Σ_{A∈{A^{V←IR}, A^{IR←V}}} ‖A ⊙ (1 − M)‖_1
        # 物理意义: 对超出局部半径 r_loc 的注意力权重施加 L1 惩罚, 强制注意力
        # 聚焦于局部邻域, 避免长距离无关连接稀释判别性区域特征.
        # 实现: 用 inv_mask = 1 - M 选出邻域外区域, 对注意力做 Hadamard 乘积后取 |·| 均值.
        loss_corr = None
        if self.lambda_corr > 0:
            mask = self._compute_local_mask(H, W, f_vis.device)
            inv_mask = 1.0 - mask
            loss_corr = self.lambda_corr * ((Avr * inv_mask).abs().mean()
                                          + (Arv * inv_mask).abs().mean())

        # === 第 7 步: 混合特征图 — 权 3 中的 F_{3,mix}^m = F_3^m + α·(F̃_3^m − F_3^m) ===
        # α 为残差稳定系数, 用于控制混合特征对原特征的偏离程度.
        # 锚点为 F_3^m (原始特征), 沿 (F̃_3^m − F_3^m) 方向以 α 步长插值;
        # 当 α ∈ [0, 1] 时为凸插值, 与专利 v17 公式严格一致.
        f_vis_mix = f_vis + self.alpha_mix * (tilde_vis - f_vis)
        f_ir_mix = f_ir + self.alpha_mix * (tilde_ir - f_ir)

        # === 第 8 步: 跨令牌查询 CTQ 序贯精炼 — 权 3 ===
        # 输入为 F_{3,mix} (已混合的暂态特征图), 输出为 F_{3,ref} (精炼特征图).
        # 顺序: CTM 双向跨注意力 → Mix 残差 → CTQ 序贯回写 (符合专利描述);
        # 序贯指: 先用 IR 精炼 V (得到新 V), 再用新 V 精炼 IR.
        # 注: 历史版本将 CTQ 放在 Mix 之前 (在 tilde 上), 已按专利 v17 重排.
        if self.use_ctq:
            if self._ctq_shape != (H, W):
                self.ctq_fwd_v = CrossQuery(self.channels, high=H, width=W).to(f_vis.device)
                self.ctq_fwd_r = CrossQuery(self.channels, high=H, width=W).to(f_vis.device)
                self._ctq_shape = (H, W)
            else:
                # ensure modules on correct device
                if self.ctq_fwd_v is not None and self.ctq_fwd_v.training != self.training:
                    self.ctq_fwd_v.train(self.training)
                if self.ctq_fwd_r is not None and self.ctq_fwd_r.training != self.training:
                    self.ctq_fwd_r.train(self.training)
                if self.ctq_fwd_v is not None and next(self.ctq_fwd_v.parameters()).device != f_vis.device:
                    self.ctq_fwd_v.to(f_vis.device)
                if self.ctq_fwd_r is not None and next(self.ctq_fwd_r.parameters()).device != f_vis.device:
                    self.ctq_fwd_r.to(f_vis.device)
            # CTQ 作用于 F_{3,mix}, 输出 F_{3,ref} (与专利 v17 一致)
            f_vis_ref = self.ctq_fwd_v(f_ir_mix, f_vis_mix)
            f_ir_ref = self.ctq_fwd_r(f_vis_ref, f_ir_mix)
            f_vis_ref = torch.nan_to_num(f_vis_ref)
            f_ir_ref = torch.nan_to_num(f_ir_ref)
        else:
            # 未启用 CTQ 时, F_{3,ref} 退化为 F_{3,mix}
            f_vis_ref = f_vis_mix
            f_ir_ref = f_ir_mix

        # 输出 F_{3,ref}^V, F_{3,ref}^IR 供下游 XRA 模块使用 (作为权 4 中的输入)
        return f_vis_ref, f_ir_ref, loss_corr



class visible_module(nn.Module):
    """可见光模态特定初始编码层 Stem^V — 对应专利权 1 / 权 3.

    构成双流骨干网络的可见光分支前端 (conv1 + bn1 + relu + maxpool),
    将输入图像 x^V 映射为低层特征 X_0^V = Stem^V(x^V), 供后续共享 ResNet-50
    主体 (base_resnet) 进一步抽取多阶段特征.
    """
    def __init__(self, arch='resnet50'):
        """初始化可见光模态特定 stem.

        参数:
          arch : 骨干网络架构名称, 当前仅支持 'resnet50'
        说明:
          last_conv_stride=1 是 ReID 任务的标准设置, 保留更大的 stage-4 空间分辨率,
          有利于细粒度特征提取.
        """
        super(visible_module, self).__init__()
        # 加载 ImageNet 预训练 ResNet-50 (实际仅用其 conv1/bn1/relu/maxpool 部分)
        model_v = resnet50(pretrained=True,
                           last_conv_stride=1, last_conv_dilation=1)
        self.visible = model_v  # 整个 ResNet-50 对象, 但仅 stem 部分参与可见光分支前向

    def forward(self, x):
        """可见光 stem 前向 — X_0^V = Stem^V(x^V).

        参数:
          x : [B, 3, H, W] 输入可见光图像批 (一般 H=288, W=144)
        返回:
          x : [B, 64, H/4, W/4] stem 输出特征 (经 conv1+bn1+relu+maxpool 下采样 4 倍)
        """
        # 模态特定初始编码层 stem - 专利权 3
        x = self.visible.conv1(x)    # 7x7 卷积, stride=2 → [B, 64, H/2, W/2]
        x = self.visible.bn1(x)      # BatchNorm
        x = self.visible.relu(x)     # ReLU 激活
        x = self.visible.maxpool(x)  # 3x3 MaxPool, stride=2 → [B, 64, H/4, W/4]
        return x


class thermal_module(nn.Module):
    """红外模态特定初始编码层 Stem^IR — 对应专利权 1 / 权 3.

    构成双流骨干网络的红外分支前端 (conv1 + bn1 + relu + maxpool),
    将输入图像 x^IR 映射为低层特征 X_0^IR = Stem^IR(x^IR).
    虽然结构与 visible_module 相同, 但参数独立, 体现"模态特定"设计.
    """
    def __init__(self, arch='resnet50'):
        """初始化红外模态特定 stem.

        参数:
          arch : 骨干网络架构名称
        说明:
          独立于可见光分支, 拥有自己的 conv1/bn1 参数, 用以学习红外模态的特异性低层表征.
        """
        super(thermal_module, self).__init__()
        # 加载 ImageNet 预训练 ResNet-50 (仅使用 stem 部分参与红外分支)
        model_t = resnet50(pretrained=True,
                           last_conv_stride=1, last_conv_dilation=1)
        self.thermal = model_t  # 整个 ResNet-50 对象, 但仅 stem 部分参与红外分支前向

    def forward(self, x):
        """红外 stem 前向 — X_0^IR = Stem^IR(x^IR).

        参数:
          x : [B, 3, H, W] 输入红外图像批 (一般 H=288, W=144)
        返回:
          x : [B, 64, H/4, W/4] stem 输出特征
        """
        # 模态特定初始编码层 stem - 专利权 3
        x = self.thermal.conv1(x)     # 7x7 卷积, stride=2 → [B, 64, H/2, W/2]
        x = self.thermal.bn1(x)       # BatchNorm
        x = self.thermal.relu(x)      # ReLU 激活
        x = self.thermal.maxpool(x)   # 3x3 MaxPool, stride=2 → [B, 64, H/4, W/4]
        return x


class base_resnet(nn.Module):
    """二者共享的 ResNet-50 骨干 — 对应专利权 1 / 权 3.

    实现"模态特定初始编码层 + 共享 ResNet-50 骨干"的双流骨干结构:
    可见光与红外两路在分别经 Stem 后拼接, 共同输入此共享骨干.
    layer1–layer4 分别输出 stage-1 至 stage-4 的多阶段特征图 X_1, X_2, X_3, X_4,
    其中 stage-3 输出供 CTM/CTQ/XRA 模块使用, stage-4 输出供嵌入头.
    """
    def __init__(self, arch='resnet50'):
        """初始化共享 ResNet-50 骨干.

        参数:
          arch : 骨干架构名称
        说明:
          last_conv_stride=1 用于 ReID 保留较大空间分辨率 (适用于细粒度行人/舰船识别).
        """
        super(base_resnet, self).__init__()
        # 加载 ImageNet 预训练 ResNet-50, 复用其 layer1-layer4 部分
        model_base = resnet50(pretrained=True,
                              last_conv_stride=1, last_conv_dilation=1)
        # 全局平均池化算子 GAP(·) - 用于权 5 中的 e_base = GAP(X_4)
        # 替换原 AvgPool2d(7) 为 AdaptiveAvgPool2d 以适配任意输入尺寸
        model_base.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.base = model_base

    def forward(self, x):
        """共享骨干前向 (参考用, embed_net 中不直接调用).

        参数:
          x : [B, 64, H/4, W/4] stem 输出
        返回:
          x : [B, 2048, H/16, W/16] stage-4 输出 (last_conv_stride=1 时 H/16)
        说明:
          多阶段特征提取: stage-1 → stage-4.
          embed_net.forward 中, layer1-3 之后会分别插入 MFA 模块,
          故此处的 forward 仅用于参考完整骨干流程.
        """
        x = self.base.layer1(x)   # stage-1: [B, 256, H/4, W/4]
        x = self.base.layer2(x)   # stage-2: [B, 512, H/8, W/8]
        x = self.base.layer3(x)   # stage-3: [B, 1024, H/16, W/16]
        x = self.base.layer4(x)   # stage-4: [B, 2048, H/16, W/16] (因 last_conv_stride=1)
        return x

class CNL(nn.Module):
    """跨阶段非局部块 (Cross Non-Local) — 对应 MFA 模块的高层↔低层跨阶段对齐部分.

    将当前阶段高层特征 x_h 与上一阶段低层特征 x_l 进行非局部对齐:
    用 x_h 经 θ 投影作为 Query, x_l 经 φ 投影作为 Key, x_l 经 g 投影作为 Value,
    通过注意力 Σ_{q→l} softmax(θ(x_h)·φ(x_l)^⊤) · g(x_l) 实现跨阶段信息传递.

    flag=0: 直接对齐, flag=1: 在 Key/Value 上做 stride=2 下采样以匹配高层尺寸.

    与 PNL 共同构成 MFA_block (专利权 1 中的多特征对齐模块).
    """
    def __init__(self, high_dim, low_dim, flag=0):
        """初始化 CNL.

        参数:
          high_dim : 高层特征通道数 (当前阶段输出, 如 stage-1 的 256)
          low_dim  : 低层特征通道数 (上一阶段输出, 如 stem 的 64)
          flag     : 0 表示低/高层空间分辨率相同, 1 表示低层分辨率是高层的 2 倍 (需 stride=2 下采样)
        """
        super(CNL, self).__init__()
        self.high_dim = high_dim
        self.low_dim = low_dim

        # ==== 非局部注意力投影矩阵 (1x1 卷积实现) ====
        # g: Value 投影 (从 x_l 映射到 low_dim)
        self.g = nn.Conv2d(self.low_dim, self.low_dim, kernel_size=1, stride=1, padding=0)
        # theta: Query 投影 (从 x_h 映射到 low_dim, 实现跨通道兼容)
        self.theta = nn.Conv2d(self.high_dim, self.low_dim, kernel_size=1, stride=1, padding=0)
        if flag == 0:
            # 同分辨率分支: Key 与 W 都用 stride=1
            self.phi = nn.Conv2d(self.low_dim, self.low_dim, kernel_size=1, stride=1, padding=0)
            self.W = nn.Sequential(nn.Conv2d(self.low_dim, self.high_dim, kernel_size=1, stride=1, padding=0), nn.BatchNorm2d(high_dim),)
        else:
            # 跨分辨率分支: phi/W 用 stride=2 下采样以匹配 x_h 的空间尺寸
            self.phi = nn.Conv2d(self.low_dim, self.low_dim, kernel_size=1, stride=2, padding=0)
            self.W = nn.Sequential(nn.Conv2d(self.low_dim, self.high_dim, kernel_size=1, stride=2, padding=0), nn.BatchNorm2d(self.high_dim), )
        # 初始化 BN 的 γ/β 为 0, 使非局部残差分支初始时为零 (恒等映射), 训练更稳定
        nn.init.constant_(self.W[1].weight, 0.0)
        nn.init.constant_(self.W[1].bias, 0.0)

    def forward(self, x_h, x_l):
        """CNL 前向 — 跨阶段非局部注意力 (MFA 模块内部使用).

        参数:
          x_h : [B, high_dim, H_h, W_h] 当前阶段高层特征
          x_l : [B, low_dim,  H_l, W_l] 上一阶段低层特征
        返回:
          z   : [B, high_dim, H_h, W_h] 跨阶段对齐后的高层特征
        """
        B = x_h.size(0)
        # Value: g(x_l) 展平为 [B, low_dim, H_l*W_l]
        g_x = self.g(x_l).view(B, self.low_dim, -1)

        # Query: theta(x_h) 展平为 [B, low_dim, H_h*W_h]
        theta_x = self.theta(x_h).view(B, self.low_dim, -1)
        # Key: phi(x_l) 展平为 [B, low_dim, H_l*W_l], 转置后变为 [B, H_l*W_l, low_dim]
        phi_x = self.phi(x_l).view(B, self.low_dim, -1).permute(0, 2, 1)

        # 注意力能量矩阵 = Query^⊤ · Key, 形状 [B, low_dim, low_dim] (CNL 版本沿通道维 Gram)
        energy = torch.matmul(theta_x, phi_x)
        attention = energy / energy.size(-1)  # 简化归一化 (按列数缩放, 非 softmax)

        # 加权 Value: attention · g_x, 形状 [B, low_dim, H_l*W_l]
        y = torch.matmul(attention, g_x)
        # reshape 回低层空间尺寸 [B, low_dim, H_l, W_l]
        y = y.view(B, self.low_dim, *x_l.size()[2:])
        # 1x1 卷积 + BN 投影到高层通道空间 [B, high_dim, H_h, W_h] (含下采样若 flag=1)
        W_y = self.W(y)
        # 残差连接: 非局部分支 + 原高层特征
        z = W_y + x_h

        return z

class PNL(nn.Module):
    """金字塔非局部块 (Pyramid Non-Local) — MFA 模块的高层内自对齐部分.

    在 CNL 输出基础上进一步细化高层特征: 用低层 x_l 作为辅助上下文,
    采用通道压缩 (reduc_ratio=2) 的非局部注意力对高层特征做自对齐, 增强 stage 内
    跨模态空间一致性.

    与 CNL 共同构成 MFA_block (专利权 1 中的多特征对齐模块).
    """
    def __init__(self, high_dim, low_dim, reduc_ratio=2):
        """初始化 PNL.

        参数:
          high_dim    : 高层特征通道数
          low_dim     : 低层特征通道数
          reduc_ratio : 通道压缩比 (默认 2, 降低非局部注意力计算量)
        """
        super(PNL, self).__init__()
        self.high_dim = high_dim
        self.low_dim = low_dim
        self.reduc_ratio = reduc_ratio

        # ==== 非局部注意力投影矩阵 (通道压缩为 low_dim/reduc_ratio 以节省算力) ====
        self.g = nn.Conv2d(self.low_dim, self.low_dim//self.reduc_ratio, kernel_size=1, stride=1, padding=0)
        self.theta = nn.Conv2d(self.high_dim, self.low_dim//self.reduc_ratio, kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(self.low_dim, self.low_dim//self.reduc_ratio, kernel_size=1, stride=1, padding=0)

        # 投影回 high_dim 并接 BN
        self.W = nn.Sequential(nn.Conv2d(self.low_dim//self.reduc_ratio, self.high_dim, kernel_size=1, stride=1, padding=0), nn.BatchNorm2d(high_dim),)
        # 残差分支零初始化, 训练初期为恒等映射
        nn.init.constant_(self.W[1].weight, 0.0)
        nn.init.constant_(self.W[1].bias, 0.0)

    def forward(self, x_h, x_l):
        """PNL 前向 — 高层内部非局部对齐 (MFA 模块内部使用).

        参数:
          x_h : [B, high_dim, H_h, W_h] CNL 输出后的高层特征
          x_l : [B, low_dim,  H_l, W_l] 上一阶段低层特征 (作为辅助上下文)
        返回:
          z   : [B, high_dim, H_h, W_h] 进一步对齐后的高层特征
        """
        B = x_h.size(0)
        # Value: g(x_l) → 展平 → 转置, 形状 [B, H_l*W_l, low_dim/r]
        g_x = self.g(x_l).view(B, self.low_dim, -1)
        g_x = g_x.permute(0, 2, 1)

        # Query: theta(x_h) → 展平 → 转置, 形状 [B, H_h*W_h, low_dim/r]
        theta_x = self.theta(x_h).view(B, self.low_dim, -1)
        theta_x = theta_x.permute(0, 2, 1)

        # Key: phi(x_l) 展平, 形状 [B, low_dim/r, H_l*W_l]
        phi_x = self.phi(x_l).view(B, self.low_dim, -1)

        # 注意力能量: Query · Key, 形状 [B, H_h*W_h, H_l*W_l] (空间维 Gram)
        energy = torch.matmul(theta_x, phi_x)
        attention = energy / energy.size(-1)  # 简化归一化

        # 加权 Value: attention · g_x, 形状 [B, H_h*W_h, low_dim/r]
        y = torch.matmul(attention, g_x)
        # 转置回 [B, low_dim/r, H_h*W_h] 再 reshape 回 4D 特征图
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(B, self.low_dim//self.reduc_ratio, *x_h.size()[2:])
        # 1x1 投影回 high_dim
        W_y = self.W(y)
        # 残差融合: z = W_y + x_h
        z = W_y + x_h
        return z


class MFA_block(nn.Module):
    """多特征对齐模块 MFA — 对应专利权 1.

    专利权 1 描述: 「在 stage-1、stage-2、stage-3 后依次施加 MFA, 使两路特征
    在多个语义层次上的模态差异被逐步缩小」.

    本块串联 CNL (跨阶段非局部块) 与 PNL (金字塔非局部块):
      z = PNL( CNL(x_high, x_low), x_low )
    即先利用低层特征 x_low 对当前阶段高层特征 x_high 做跨阶段对齐, 再做
    高层内自对齐.

    在 embed_net 中以 self.MFA1 / MFA2 / MFA3 三个实例分别接在
    base_resnet.layer1 / layer2 / layer3 之后 (对应 stage-1/2/3).
    """
    def __init__(self, high_dim, low_dim, flag):
        """初始化 MFA 模块.

        参数:
          high_dim : 当前阶段 (高层) 输出通道数
          low_dim  : 上一阶段 (低层) 输出通道数
          flag     : 跨阶段分辨率匹配标志 (0=同尺度, 1=低层比高层大 2 倍, 需下采样)
        """
        super(MFA_block, self).__init__()
        self.CNL = CNL(high_dim, low_dim, flag)   # 跨阶段非局部块
        self.PNL = PNL(high_dim, low_dim)          # 高层内自对齐块

    def forward(self, x, x0):
        """MFA 前向 — 串联 CNL + PNL.

        参数:
          x  : [B, high_dim, H_h, W_h] 当前阶段输出 (高层)
          x0 : [B, low_dim,  H_l, W_l] 上一阶段输出 (低层)
        返回:
          z  : [B, high_dim, H_h, W_h] 多特征对齐后的高层特征
        """
        # 第 1 步: CNL — 用低层 x0 跨阶段对齐高层 x, 得到中间表征 z
        z = self.CNL(x, x0)
        # 第 2 步: PNL — 进一步用低层 x0 做高层内自对齐
        z = self.PNL(z, x0)
        return z


# ============================================================================
# 顶层网络 embed_net — 对应专利权 1 的完整 S1-S6 流程
# ============================================================================


class embed_net(nn.Module):
    """SACTR 顶层网络 — 对应专利权 1 所述的完整可见光-红外舰船重识别方法.

    实现专利权 1 的 6 个核心步骤 S1-S6:
      S1. 双流骨干网络 + MFA 多阶段特征提取
      S2. 跨令牌混合器 CTM + 跨令牌查询 CTQ + 共享解码器自/跨重建 XRA
      S3. 中层线索注入嵌入头 + 自适应融合
      S4. 邻域扩展 ShiftExpand 生成 K 个邻域样本
      S5. 训练用身份嵌入 e_id 与基础嵌入 e_base
      S6. 基于 Grassmann 流形的身份子空间总损失 (子空间损失计算在 loss.py 中)

    主要参数 (与专利对应):
      class_num     - 训练身份类别总数, 用于 ShiftExpand 的运行类中心
      xra_cfg       - 权 4 自/跨重建配置: lambda_sr, lambda_cr, beta
      ctm_cfg       - 权 3 CTM 配置: lambda_attn, lambda_corr (即 λ_loc),
                      corr_radius (即 r_loc), use_ctq, alpha_mix (即 α)
      shift_cfg     - 权 6/7 ShiftExpand 配置: k_shifts (即 K), gamma_align
                      (即 γ), center_momentum (即 η)
      dex_cfg       - 工程辅助头 DualExpert 配置 (不在权利要求保护范围内)
    """

    def __init__(self,  class_num, dataset, arch='resnet50', xra_cfg: Optional[dict] = None,
                 ctm_cfg: Optional[dict] = None, shift_cfg: Optional[dict] = None, dex_cfg: Optional[dict] = None):
        super(embed_net, self).__init__()

        # === 双流骨干网络 - 专利权 1 / 权 3 ===
        # 模态特定初始编码层 Stem^V + Stem^IR
        self.thermal_module = thermal_module(arch=arch)
        self.visible_module = visible_module(arch=arch)
        # 二者共享的 ResNet-50 骨干 (layer1-layer4)
        self.base_resnet = base_resnet(arch=arch)

        self.dataset = dataset
        pool_dim = 2048    # 最终融合嵌入维度 D = 2048 (ResNet-50 stage-4 通道数)
        # === MFA 多特征对齐 - 专利权 1 ===
        # 分别接在 stage-1/2/3 之后, 高/低层通道数对应 ResNet-50 各 stage
        self.MFA1 = MFA_block(256, 64, 0)    # stage-1 (256 ch) ← stem (64 ch)
        self.MFA2 = MFA_block(512, 256, 1)   # stage-2 (512 ch) ← stage-1 (256 ch)
        self.MFA3 = MFA_block(1024, 512, 1)  # stage-3 (1024 ch) ← stage-2 (512 ch)

        # === BNNeck z = BNNeck(e_id) - 专利权 5 ===
        # 训练用身份嵌入 e_id 经 BNNeck 后接线性分类器, 用于 ID 分类损失 ℒ_id
        self.bottleneck = nn.BatchNorm1d(pool_dim)
        self.bottleneck.bias.requires_grad_(False)  # 专利约定 bias 不参与平移
        self.bottleneck.apply(weights_init_kaiming)
        # ID 分类器 ℓ = W_cls · z - 专利权 5
        self.classifier = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier.apply(weights_init_classifier)
        # 工程性辅助头 (DualExpertKD) — 未在权利要求保护范围内
        self.dual_expert = DualExpertHead(pool_dim, class_num)
        self.dual_expert.apply(weights_init_classifier)

        # Norm_ℓ2(·) ℓ2 范数归一化 - 用于权 5/10 的 f_base/f_bn/f_exp
        self.l2norm = Normalize(2)
        # GAP(·) 全局平均池化 - 用于权 5 的 e_base = GAP(X_4)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # === XRA 自/跨重建对齐模块配置 - 专利权 4 ===
        cra_channels = 1024  # stage-3 输出通道数 (= ResNet-50 layer3 输出)
        xra_cfg = xra_cfg or {}
        lambda_sr = xra_cfg.get('lambda_sr', 0.0)  # 自重建损失权重 λ_sr
        lambda_cr = xra_cfg.get('lambda_cr', 0.0)  # 跨重建损失权重 λ_cr
        beta = xra_cfg.get('beta', 0.5)            # 余弦差距加权系数 β
        self.enable_cra = (lambda_sr > 0.0 or lambda_cr > 0.0)
        self.xra_block: Optional[XRABlock] = None
        if self.enable_cra:
            self.xra_block = XRABlock(cra_channels, lambda_sr=lambda_sr, lambda_cr=lambda_cr, beta=beta)

        # === CTM 跨令牌混合器配置 - 专利权 3 ===
        ctm_cfg = ctm_cfg or {}
        lambda_attn = ctm_cfg.get('lambda_attn', 1.0)    # 注意力残差系数 λ_attn
        lambda_corr = ctm_cfg.get('lambda_corr', 0.0)    # 局部性正则损失权重 λ_loc
        corr_radius = ctm_cfg.get('corr_radius', 3)      # 局部半径 r_loc
        attn_dim = ctm_cfg.get('attn_dim', None)         # 投影维度 d
        use_ctq = ctm_cfg.get('use_ctq', False)          # 是否启用跨令牌查询 CTQ
        alpha_mix = ctm_cfg.get('alpha_mix', 0.5)        # 残差稳定系数 α
        # 本仓库历史变量名 dcti = Dynamic Cross-Token Interaction, 等价于专利 CTM
        self.enable_dcti = (lambda_attn != 0.0) or (lambda_corr > 0.0)
        self.ctm_block: Optional[CrossTokenMixer] = None
        if self.enable_dcti:
            self.ctm_block = CrossTokenMixer(cra_channels, attn_dim=attn_dim,
                                             lambda_attn=lambda_attn, lambda_corr=lambda_corr,
                                             corr_radius=corr_radius, use_ctq=use_ctq, alpha_mix=alpha_mix)

        # === ShiftExpand 邻域扩展模块配置 - 专利权 6 / 权 7 ===
        shift_cfg = shift_cfg or {}
        self.enable_shift = shift_cfg.get('enable', True)
        self.shift_k = shift_cfg.get('k_shifts', 2 if self.enable_shift else 0)  # 邻域样本数 K
        self.shift_gamma = shift_cfg.get('gamma_align', 0.3)        # 中心对齐损失权重 γ
        self.shift_center_m = shift_cfg.get('center_momentum', 0.9) # 类中心动量 η
        self.shift_block: Optional[ShiftExpand] = None
        if self.enable_shift:
            self.shift_block = ShiftExpand(pool_dim, k_shifts=self.shift_k, gamma_align=self.shift_gamma,
                                           num_classes=class_num, center_momentum=self.shift_center_m)

        # === 中层线索注入嵌入头 - 专利权 5 ===
        # 将 CTM 输出的 stage-3 精炼特征图经 stop-gradient 后, 通过 W_p 投影 + BN + ℓ2
        # 得到中层注入嵌入 e_ctm, 再与 e_base 自适应融合得到 e_fused.
        self.dcti_proj = nn.Linear(cra_channels, pool_dim, bias=False)  # 线性投影 W_p
        self.dcti_proj.apply(weights_init_classifier)
        self.dcti_bn = nn.BatchNorm1d(pool_dim)                         # BN(·)
        self.dcti_bn.apply(weights_init_kaiming)
        self.dcti_delta = ctm_cfg.get('delta_embed', 0.15)              # 中层注入强度 δ
        
    def forward(self, x1, x2, modal=0, labels_base: Optional[torch.Tensor] = None):
        """整体前向 — 实现专利权 1 描述的 S1–S6 流程.

        参数:
          x1, x2 : 可见光 / 红外输入图像 batch
          modal  : 0=双模态训练, 1=仅可见光推理, 2=仅红外推理
          labels_base : 可选身份标签, 训练时供 ShiftExpand 计算中心对齐损失

        返回 (训练):
          fused_base, x_pool_exp, ID 分类 logits, 正交损失, XRA 损失字典,
          专家头 logits, 中层注入嵌入投影, 辅助 ID logits
        返回 (推理):
          (f_base, f_bn, f_exp) 的 ℓ2 归一化版, 供权 10 加性集成相似度使用
        """
        xra_losses = None
        dcti_loss = None
        vis_bs = None
        xra_anchor = None
        xra_anchor_mix = None
        # === S1. 模态特定初始编码 - 专利权 1 / 权 3 ===
        if modal == 0:
            vis_bs = x1.size(0)
            x1 = self.visible_module(x1)  # X_0^V = Stem^V(x^V)
            x2 = self.thermal_module(x2)  # X_0^IR = Stem^IR(x^IR)
            # 在 batch 维拼接 X_0 = [X_0^V; X_0^IR], 输入共享 ResNet-50
            x = torch.cat((x1, x2), 0)
        elif modal == 1:
            x = self.visible_module(x1)
        elif modal == 2:
            x = self.thermal_module(x2)

        # === S1. 多阶段特征提取 + MFA 多特征对齐 - 专利权 1 ===
        # 在 stage-1/2/3 后依次施加 MFA, 逐步缩小模态差异
        x_ = x
        x = self.base_resnet.base.layer1(x_)    # stage-1 特征 X_1
        x_ = self.MFA1(x, x_)                   # MFA1: X_1 ← MFA(X_1, X_0)
        x = self.base_resnet.base.layer2(x_)    # stage-2 特征 X_2
        x_ = self.MFA2(x, x_)                   # MFA2: X_2 ← MFA(X_2, X_1)
        x = self.base_resnet.base.layer3(x_)    # stage-3 特征 X_3
        x_ = self.MFA3(x, x_)                   # MFA3: X_3 ← MFA(X_3, X_2)
        xra_anchor = x_                          # 经 MFA 对齐后的 F_3 (供 CTM/XRA 使用)

        # === S2. 跨令牌混合器 CTM (含 CTQ) - 专利权 3 ===
        # 输入对齐后的 F_3^V, F_3^IR, 输出混合特征图 F_{3,mix} (或经 CTQ 后的 F_{3,ref})
        # 同时返回局部性正则损失 ℒ_loc
        if self.enable_dcti and modal == 0:
            f_vis = xra_anchor[:vis_bs]
            f_ir = xra_anchor[vis_bs:]
            f_vis_mix, f_ir_mix, dcti_loss = self.ctm_block(f_vis, f_ir)
            xra_anchor_mix = torch.cat([f_vis_mix, f_ir_mix], dim=0)
        # 进入 stage-4 继续提取最终 X_4 (= ResNet-50 layer4 输出)
        x = self.base_resnet.base.layer4(x_)

        # === S2 续: XRA 自/跨重建对齐 - 专利权 4 ===
        # 在 CTM 输出的精炼特征图 F_{3,ref} 上执行自重建 + 跨重建对齐, 产生 ℒ_xra
        if self.training and self.enable_cra and modal == 0 and xra_anchor is not None:
            anchor_for_cra = xra_anchor_mix if xra_anchor_mix is not None else xra_anchor
            f_vis = anchor_for_cra[:vis_bs]
            f_ir = anchor_for_cra[vis_bs:]
            xra_losses = self.xra_block(f_vis, f_ir)

        # === S3. 基础嵌入 e_base = GAP(X_4) - 专利权 5 ===
        xp = self.avgpool(x)
        x_pool_base = xp.view(xp.size(0), xp.size(1))   # e_base
        fused_base = x_pool_base

        # === S3 续: 中层线索注入嵌入 e_ctm + 自适应融合 e_fused = e_base + δ·e_ctm - 权 5 ===
        # stop-gradient sg(·) = .detach() 阻断梯度向 stage-3 回传, 保护中层特征独立学习
        dcti_feat_proj = None
        if xra_anchor_mix is not None:
            # 使用 CTM 输出的精炼特征图 F_3 = [F_{3,ref}^V; F_{3,ref}^IR]
            dcti_pool = self.avgpool(xra_anchor_mix.detach()).view(xra_anchor_mix.size(0), xra_anchor_mix.size(1))
            dcti_feat_proj = self.dcti_proj(dcti_pool)            # W_p · GAP(sg(F_3))
            dcti_feat_proj = self.dcti_bn(dcti_feat_proj)         # BN(·)
            dcti_feat_proj = F.normalize(dcti_feat_proj, dim=1)   # Norm_ℓ2(·) = e_ctm
            fused_base = fused_base + self.dcti_delta * dcti_feat_proj   # e_fused = e_base + δ·e_ctm
        elif xra_anchor is not None:
            # 兜底分支: 无 CTM 时回退到直接使用 MFA 输出
            # ----------------------------------------------------------------
            # [warning] 单模态推理 (modal != 0) 时, xra_anchor_mix 为 None,
            # 此分支会用 raw MFA 输出 (未经 CTM 精炼) 计算 e_ctm. 训练阶段始终
            # 走上面的 CTM 精炼路径, 因此训练 vs 推理 之间存在 e_ctm 分布失配:
            #   - 训练: e_ctm 来自 CTM(F_3) -> 已被跨模态对齐
            #   - 推理 (单模态): e_ctm 来自 raw MFA(F_3) -> 未对齐
            # 当前保留该 fallback 以兼容现有训练 checkpoint, 仅作分布差异警告.
            # ----------------------------------------------------------------
            dcti_pool = self.avgpool(xra_anchor.detach()).view(xra_anchor.size(0), xra_anchor.size(1))
            dcti_feat_proj = self.dcti_proj(dcti_pool)
            dcti_feat_proj = self.dcti_bn(dcti_feat_proj)
            dcti_feat_proj = F.normalize(dcti_feat_proj, dim=1)
            fused_base = fused_base + self.dcti_delta * dcti_feat_proj
        fused_base = torch.nan_to_num(fused_base)

        # 缓存按模态分开的 e_fused, 用于工程性辅助头 DualExpertKD (非权利要求)
        hecr_vis = None
        hecr_ir = None
        if modal == 0 and vis_bs is not None:
            hecr_vis = torch.nan_to_num(fused_base[:vis_bs])
            hecr_ir = torch.nan_to_num(fused_base[vis_bs:])

        # === S4. 邻域扩展 ShiftExpand - 专利权 1 / 权 6 ===
        # 以 e_fused 为中心 e^(0), 生成 K 个邻域样本 e^(1), …, e^(K) 并同时计算
        # 中心对齐损失 ℒ_shift (权 7)
        labels_for_csee = labels_base if (labels_base is not None and labels_base.numel() == fused_base.size(0)) else None
        if self.enable_shift and self.shift_block is not None:
            x_pool_exp, loss_align = self.shift_block(fused_base, labels_for_csee)
        else:
            x_pool_exp = fused_base
            loss_align = fused_base.new_zeros(())

        # === S5. 邻域均值 e_exp 与训练用身份嵌入 e_id - 专利权 6 ===
        # 将 (K+1)*2B 输出按分支分块, 第 0 段为 e^(0), 其余为 e^(1)…e^(K)
        ft_exp_parts = torch.chunk(x_pool_exp, self.shift_k + 1, 0)
        # e_exp = (1/K) · Σ_k e^(k)
        feat_exp_mean = sum(ft_exp_parts[1:]) / self.shift_k if self.shift_k > 0 else fused_base
        # e_id = ½·(e^(0) + e_exp) — 训练用身份嵌入
        feat_for_id = 0.5 * (fused_base + feat_exp_mean)
        # z = BNNeck(e_id), 用于权 5 中 ℒ_id 的输入
        feat_bn_base = self.bottleneck(feat_for_id)

        # === 辅助 ID 损失 ℒ_id-aux 的 logits 计算 - 专利权 9 ===
        # 在某一被随机采样的扩展分支 e^(k) 上额外计算辅助 ID 损失
        aux_logits = None
        if self.training and len(ft_exp_parts) > 1:
            exp_stack = torch.stack(ft_exp_parts[1:], dim=0)  # [K, 2B, C]
            idx = torch.randint(0, exp_stack.size(0), (fused_base.size(0),), device=fused_base.device)
            gathered = exp_stack[idx, torch.arange(fused_base.size(0), device=fused_base.device)]
            aux_logits = self.classifier(self.bottleneck(gathered))

        if self.training:
            # === 位移方向正交损失 ℒ_ort - 专利权 7 ===
            # 专利严格定义: E_n ∈ ℝ^{K×D} 为「邻域位移矩阵」 = [e_n^(1) − e_n^(0), …, e_n^(K) − e_n^(0)]
            # (与权 8 中的 Δ_n 同口径). 即用各扩展分支与基准 e^(0) 的差堆叠,
            # 而非用原始 e^(k) 堆叠 (后者含 e^(0) 公共偏移, 偏离"正交位移方向"的语义).
            # 然后:
            #   G_n = E_n · E_n^⊤
            #   ℒ_ort = (1/(2B·max(K−1,1))) · Σ_n Σ_{p<q} (G_n)_{p,q}
            # 目的: 强制 K 个邻域位移方向 v_k 在样本空间内两两正交, 避免邻域退化.
            xp_exp = x_pool_exp  # 形状 [(K+1)·2B, D] 或 [2B, D] (禁用扩展时)
            xps = xp_exp.unsqueeze(1)
            parts = torch.chunk(xps, self.shift_k + 1, 0)
            loss_ort = xp_exp.new_zeros(())
            if len(parts) > 1:
                # parts[0] 为基准 e^(0) (shape [2B, 1, D]); parts[1:] 为 K 个扩展分支
                # 沿 dim=1 拼接得到 e_stack ∈ ℝ^{2B × K × D}
                exp_stack = torch.cat(parts[1:], 1)  # [2B, K, D] (e^(1)..e^(K))
                # 计算位移矩阵 Δ_n = e^(k) - e^(0) (k=1..K), 形状仍 [2B, K, D]
                # 这与权 8 邻域位移矩阵定义一致, 实现位移方向正交而非原始嵌入正交
                base = parts[0]                       # [2B, 1, D] - e^(0) 基准
                delta_stack = exp_stack - base        # [2B, K, D] - 位移矩阵
                # G_n = Δ_n · Δ_n^⊤, 形状 [2B, K, K]
                gram = torch.bmm(delta_stack, delta_stack.transpose(1, 2))
                upper = torch.triu(gram, diagonal=1)  # 上三角非对角, [2B, K, K]
                denom = delta_stack.size(0) * max(delta_stack.size(1) - 1, 1)
                loss_ort = upper.sum() / denom

            # === 汇总各损失项, 供 train.py 加权得到总损失 ℒ_total - 权 9 ===
            if xra_losses is None:
                zero = x_pool_base.new_zeros(())
                xra_losses = {'loss_sr': zero, 'loss_cr': zero, 'loss_cra': zero}
            if dcti_loss is None:
                dcti_loss = x_pool_base.new_zeros(())
            xra_losses['loss_dcti_corr'] = dcti_loss   # 专利 ℒ_loc (局部性正则)
            xra_losses['loss_align'] = loss_align     # 专利 ℒ_shift (中心对齐)

            # 工程性辅助头 DualExpertKD (非权利要求保护范围)
            expert_logits = None
            if hecr_vis is not None and hecr_ir is not None:
                hecr_vis_n = F.normalize(hecr_vis, dim=1).detach()
                hecr_ir_n = F.normalize(hecr_ir, dim=1).detach()
                logits_v, logits_r, logits_c = self.dual_expert(hecr_vis_n, hecr_ir_n)
                expert_logits = (logits_v, logits_r, logits_c)

            # 训练阶段返回: 基础嵌入, 扩展嵌入, ID 分类 logits, 正交损失,
            # XRA+局部+对齐损失字典, 专家 logits, 中层注入投影, 辅助 ID logits
            return fused_base, x_pool_exp, self.classifier(feat_bn_base), loss_ort, xra_losses, expert_logits, dcti_feat_proj, aux_logits
        else:
            # === 推理阶段: 生成三视图 f_base / f_bn / f_exp - 专利权 10 ===
            # 注意: x_pool_exp / feat_exp_mean 已在主控流 (line 1184/1193) 计算,
            # 此处直接复用, 避免对 shift_block 的重复前向调用 (修复 HIGH-1).
            pass
        feat_for_id = 0.5 * (fused_base + feat_exp_mean)
        feat_eval = self.bottleneck(feat_for_id)
        # 返回 (f_base, f_bn, f_exp) 三个 ℓ2 归一化嵌入, 供权 10 加性集成相似度使用:
        # s(c, g) = ⟨f_base(c), f_base(g)⟩ + ⟨f_bn(c), f_bn(g)⟩ + ⟨f_exp(c), f_exp(g)⟩
        return self.l2norm(fused_base), self.l2norm(feat_eval), self.l2norm(x_pool_exp)
