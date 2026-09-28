"""
============================================================================
文件: sactr_blocks.py
对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
内容: SACTR (Subspace-Aware Cross-Token Refinement) 各核心子模块的实现:

  权 3 相关:
    - BasicConv      : 通用 Conv+BN+ReLU 卷积块
    - CrossAttention : 跨注意力算子 Ψ(·, ·) 的底层实现
    - CrossQuery     : 跨令牌查询 CTQ — 专利权 3
    - CrossTaskModule: 自注意力 + MLP 形式的混合算子 (CTM 备选实现)
    - SelfAttention  : 多头自注意力底层算子

  权 4 相关:
    - FuseBlock      : 融合算子 F — 专利权 4 (用于跨重建)
    - DecoupleBlock  : 模态特定解耦器 D_v / D_IR — 专利权 4
    - SALayer        : DecoupleBlock 内部使用的空间注意力

  权 6 相关:
    - ShiftStrategy  : 位移策略枚举 (VECTOR_SHIFT / LEARNABLE_SHIFT_SCALE)
    - ShiftInject    : 单元位移模块, 保存 (v_k, s_k) — 专利权 6

  工程辅助 (不在权利要求保护范围内):
    - DualExpertHead       : 三分类器头 (VIS expert / IR expert / shared)
    - dual_expert_losses   : 辅助蒸馏型损失

详细的代码-专利对应表参见同目录 "专利-代码对应表.md".
============================================================================
"""

# ---------------------------------------------------------------------------
# 模块导入: 数学函数 / 数值计算 / PyTorch 框架
# ---------------------------------------------------------------------------
import math                              # 数学函数 (用于 trunc_normal_ 的 erf/sqrt 等)
import numpy as np                       # 数值库 (主要用于 √d_h 缩放因子计算)
import torch                             # PyTorch 张量
import torch.nn as nn                    # 神经网络模块基类与常用层
import torch.nn.functional as F          # 函数式接口 (interpolate / softmax / normalize 等)
from torch.nn import init                # 参数初始化工具 (kaiming_normal_ / constant_ 等)

# ---------------------------------------------------------------------------
# Fusion/decoupling blocks（renamed for SACTR）
# 本节: 权 4 相关的卷积通用基础块与融合/解耦构件
# ---------------------------------------------------------------------------


class BasicConv(nn.Module):
    """通用卷积块: Conv2d (或 ConvTranspose2d) + 可选 BN + 可选 ReLU.

    作为 FuseBlock、XRADecoder 等模块的基础构件, 不直接对应专利特定符号,
    但被用于实现专利权 4 中的融合算子 F 与共享解码器 R.

    输入:
        x : torch.Tensor, 形状 [B, C_in, H, W] 的特征图.
    输出:
        torch.Tensor, 形状 [B, C_out, H', W']; 当 stride=1, kernel_size 为奇数时
        H'=H, W'=W (padding = k//2); 转置卷积模式则相反.

    对应专利:
        - 不直接对应任何权利要求符号, 属于通用构件;
        - 在 FuseBlock 中堆叠多次以构成权 4 的融合算子 F.
    """

    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        """构造通用卷积块.

        参数:
            in_channel  : 输入通道数 C_in.
            out_channel : 输出通道数 C_out.
            kernel_size : 卷积核尺寸 (整数, 同时作用于 H/W 维).
            stride      : 卷积步长.
            bias        : 是否启用偏置; 当 norm=True 时会被强制设为 False.
            norm        : 是否在卷积后接 BatchNorm2d.
            relu        : 是否在最后接 ReLU 激活.
            transpose   : True 则使用 ConvTranspose2d (用于上采样).
        """
        super().__init__()
        # 当存在 BN 时, 卷积本身偏置无意义, 强制禁用偏置以避免冗余参数
        if bias and norm:
            bias = False

        # padding = k//2 保证 stride=1 时的 "same" 空间尺寸
        padding = kernel_size // 2
        layers = []
        # 按 transpose 标志位选用反卷积或普通卷积
        if transpose:
            layers.append(
                nn.ConvTranspose2d(
                    in_channel,
                    out_channel,
                    kernel_size,
                    padding=padding,
                    stride=stride,
                    bias=bias,
                )
            )
        else:
            layers.append(
                nn.Conv2d(
                    in_channel,
                    out_channel,
                    kernel_size,
                    padding=padding,
                    stride=stride,
                    bias=bias,
                )
            )
        # 可选 BN: 用于稳定特征分布
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        # 可选 ReLU: 引入非线性
        if relu:
            layers.append(nn.ReLU(inplace=True))
        # 顺序组合为单个 Sequential, 便于一次性前向
        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播.

        参数:
            x : 输入特征 [B, C_in, H, W].
        返回:
            self.main(x) : [B, C_out, H', W'].
        """
        return self.main(x)


class FuseBlock(nn.Module):
    """跨模态融合算子 F (FFM, Feature Fusion Module) — 专利权 4.

    用于 XRA 模块的跨重建支路: F_fus = F(F_{3,ref}^V, F_{3,ref}^IR).

    设计要点:
      1. 两路浅层卷积分支并行处理拼接后的 [F^V; F^IR];
      2. 各自得到通道权重图 channel_weights_1/2;
      3. 对原始 F^V / F^IR 进行通道加权, 再做最终融合 conv_2 输出 F_fus.
    保留两种深浅卷积通路, 以便兼顾低频与高频信息.

    输入:
        en1 : F_{3,ref}^V, 形状 [B, C_in, H, W].
        en2 : F_{3,ref}^IR, 形状 [B, C_in, H, W].
    输出:
        fus : F_fus, 形状 [B, C_out, H, W], 用于共享解码器 R 的跨重建 F_cr^m = R(F_fus).

    与专利的对应关系:
        - 权 4 公式 F_fus = F(F_{3,ref}^V, F_{3,ref}^IR);
        - 通道加权机制可视为对模态通道贡献的可学习重标定.
    """

    def __init__(self, in_channels: int, out_channels: int):
        """构造融合块.

        参数:
            in_channels  : 各模态输入通道数 C (拼接后为 2C).
            out_channels : 融合输出通道数, 通常与 in_channels 相同.
        """
        super().__init__()
        # 深层卷积通路 (4 层 3x3): 捕获相对更高级别融合表示
        self.conv_1_1 = nn.Sequential(
            BasicConv(in_channels * 2, in_channels * 2, kernel_size=3, stride=1, relu=True),
            BasicConv(in_channels * 2, in_channels * 2, kernel_size=3, stride=1, relu=True),
            BasicConv(in_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=True),
        )
        # 浅层卷积通路 (3 层 3x3): 保留更多低频细节, 与深通路互补
        self.conv_1_2 = nn.Sequential(
            BasicConv(in_channels * 2, in_channels * 2, kernel_size=3, stride=1, relu=True),
            BasicConv(in_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=True),
        )
        # 1x1 卷积生成两路通道权重图, 用于对原始 en1 / en2 进行通道重标定
        self.channel_weights_1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.channel_weights_2 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        # 最终融合: 将加权后的两路特征拼接, 再用一个 3x3 卷积压缩到 out_channels
        self.conv_2 = nn.Sequential(
            BasicConv(in_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
        )

    def forward(self, en1: torch.Tensor, en2: torch.Tensor) -> torch.Tensor:
        """前向传播: 实现 F_fus = F(en1, en2).

        参数:
            en1 : F_{3,ref}^V,  形状 [B, C, H, W].
            en2 : F_{3,ref}^IR, 形状 [B, C, H, W].
        返回:
            fus : F_fus, 形状 [B, C_out, H, W].
        """
        # 沿通道维拼接两模态特征, 形状 [B, 2C, H, W]
        cat_1_1 = torch.cat([en1, en2], dim=1)
        cat_1_2 = torch.cat([en1, en2], dim=1)
        # 深/浅两通路并行提取融合中间特征, 输出 [B, C_out, H, W]
        shallow_conv_1_1 = self.conv_1_1(cat_1_1)
        shallow_conv_1_2 = self.conv_1_2(cat_1_2)

        # 两路 1x1 卷积分别产生通道权重图, 形状 [B, C_in, H, W]
        channel_weights_1 = self.channel_weights_1(shallow_conv_1_1)
        channel_weights_2 = self.channel_weights_2(shallow_conv_1_2)
        # 用通道权重对原始模态特征做逐元素乘法 (通道重标定)
        x_1 = en1 * channel_weights_1     # 加权后的可见光 [B, C, H, W]
        x_2 = en2 * channel_weights_2     # 加权后的红外 [B, C, H, W]
        # 拼接 + 卷积压缩, 得到最终融合特征 F_fus, 形状 [B, C_out, H, W]
        cat_2 = torch.cat([x_1, x_2], dim=1)
        fus = self.conv_2(cat_2)
        return fus


class SALayer(nn.Module):
    """空间注意力层 — DecoupleBlock 内部用于抽取模态特异性的辅助算子.

    通过 1x1 卷积压缩-恢复通道, 经 Sigmoid 得到逐通道空间注意力图,
    在 DecoupleBlock 中以 (融合特征 − SA(模态特征)) 形式实现模态解耦.

    输入:
        x : 形状 [B, C, H, W] 的特征图.
    输出:
        x * y : 与输入同形状, 已逐通道乘以注意力图 y.

    与专利的对应关系:
        - 权 4 实施方式补充段 (v17): D_m(X) = X − SA(X), 此处的 SA 即本类;
        - 不直接出现在权利要求符号中, 但实现了空间注意力的 σ(W2·PReLU(W1·X)) 结构.
    """

    def __init__(self, channel: int, reduction: int = 4, bias: bool = False):
        """构造空间注意力层.

        参数:
            channel   : 输入通道数 C.
            reduction : 通道压缩比, 中间层通道数为 C/reduction (默认 4).
            bias      : 1x1 卷积是否启用偏置.
        """
        super().__init__()
        # 通道-空间注意力的 squeeze-excitation 风格结构:
        #   Conv1x1 (C → C/r) → PReLU → Conv1x1 (C/r → C) → Sigmoid
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.PReLU(),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """计算 SA(x) = x * σ(W2·PReLU(W1·x)).

        参数:
            x : 输入特征 [B, C, H, W].
        返回:
            x * y : 注意力加权后的特征 [B, C, H, W].
        """
        y = self.conv_du(x)               # 注意力图 y ∈ [0,1], 形状 [B, C, H, W]
        return x * y                      # 逐元素加权, 抑制无关空间-通道响应


class DecoupleBlock(nn.Module):
    """模态特定解耦器 D_m (FDM, Feature Decoupling Module) — 专利权 4.

    用于 XRA 模块的自重建支路, 实现 E^m = D_m(F_{3,ref}^m), 其中 m ∈ {V, IR}.

    实施方式 (与专利 v17 实施方式补充段一致):
      D_m(X) = X − SA(X)
      其中 SA(·) 为对输入特征图施加的空间注意力算子, 通过减去空间注意力
      加权后的模态特异性分量得到模态码 E^m.

    单参数前向: 输入 modality_fea (列表 [F_{3,ref}^m]), 输出 [E^m] = [X − SA(X)].
    保留两参数前向作为向后兼容入口, 自动忽略 fus_fea 参数.

    输入:
        modality_fea     : List[Tensor], 每个元素形状 [B, C_k, H_k, W_k] (多尺度).
        _legacy_fus_fea  : 旧两参数调用形式中的第一个 fus_fea, 默认为 None.
    输出:
        outputs : List[Tensor], 每尺度对应 E^m_k = X_k − SA_k(X_k).

    与专利的对应关系:
        - 权 4 公式 E^m = D_m(F_{3,ref}^m);
        - v17 实施方式补充段明确 D_m(X) = X − SA(X).
    """

    def __init__(self, in_channels=None):
        """构造多尺度解耦器.

        参数:
            in_channels : 各尺度的通道数列表, 默认 [32, 64, 128] (对应 3 个尺度).
        """
        super().__init__()
        # 默认 3 尺度结构, 与 FPN-like 解码器层级匹配
        if in_channels is None:
            in_channels = [32, 64, 128]
        # 为每个尺度构造一个独立的 SALayer
        self.sa_layers = nn.ModuleList([SALayer(c, reduction=4, bias=False) for c in in_channels])

    def forward(self, modality_fea, _legacy_fus_fea=None):
        """前向传播: E^m = D_m(X) = X − SA(X), 多尺度逐尺度计算.

        参数:
            modality_fea     : 模态特征列表 [F_{3,ref}^m]; 当传入 _legacy_fus_fea 时, 此参数代表 fus_fea (向后兼容).
            _legacy_fus_fea  : 旧接口的第二参数, 默认为 None.
        返回:
            outputs : 与 modality_fea 同长度的列表, 每元素 = X − SA(X).
        """
        # ----------------------------------------------------------------
        # 专利 v17: E^m = D_m(F_{3,ref}^m) = X − SA(X), 单输入 (P1-5)
        # 若传入两参数 (向后兼容旧调用 fdm_v([f_vis], [f_vis])), 忽略第一个参数
        # 旧形式下 fus_fea 与 modality_fea 相同 (均为 f_vis), 数学等价
        # ----------------------------------------------------------------
        if _legacy_fus_fea is not None:
            # 旧两参数调用: forward(fus_fea, modality_fea); 自动适配
            modality_fea = _legacy_fus_fea
        outputs = []
        # 对每个尺度并行计算 X_k - SA_k(X_k), 得到模态码 E^m_k
        for sa, f_mod in zip(self.sa_layers, modality_fea):
            outputs.append(f_mod - sa(f_mod))   # 残差形式, 抑制空间-通道注意力分量
        return outputs


class SelfAttention(nn.Module):
    """多头自注意力底层算子.

    用于 CrossTaskModule (备选 CTM 实现) 与其他自注意力上下文.
    将输入 [B, N, C] 投影为 Q, K, V 后做 scaled dot-product attention.

    输入:
        x : 形状 [B, N, C], N 为 token 个数, C 必须被 h 整除.
    输出:
        out : 形状 [B, N, C], 自注意力聚合后的 token 表示.

    与专利的对应关系:
        - 自身不是权利要求中的特定算子;
        - 但作为 CrossTaskModule 的核心算子, 用于 CTM 备选实现的实验对照.
    """

    def __init__(self, in_channels: int, h: int):
        """构造多头自注意力.

        参数:
            in_channels : 输入特征维度 C.
            h           : 多头头数, 需满足 C % h == 0.
        """
        super().__init__()
        assert in_channels % h == 0       # 头数必须整除通道数, 否则 head_channels 非整数
        self.in_channels = in_channels
        self.head_channels = in_channels // h  # 每头通道数 d_h
        self.h = h
        # Q / K / V 三个线性投影 (与 out_proj 一起共 4 个线性层)
        self.que_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.key_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.val_proj = nn.Linear(in_channels, self.h * self.head_channels)
        # 输出投影 W_O
        self.out_proj = nn.Linear(self.h * self.head_channels, in_channels)
        # 参数初始化 (Kaiming / Linear-Normal 等), 保证训练稳定性
        self.init_weights()

    def init_weights(self):
        """模型参数初始化:
            - Conv2d  : kaiming_normal_ (fan_out 模式), 偏置置 0;
            - BN      : 权重 1 / 偏置 0;
            - Linear  : N(0, 0.001) 小方差正态, 偏置 0.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播: 标准 scaled dot-product 多头自注意力.

        参数:
            x : [B, N, C] 输入 token 序列.
        返回:
            out : [B, N, C] 注意力聚合输出.
        """
        B, N = x.shape[:2]
        # Q : [B, N, C] → [B, N, h, d_h] → [B, h, N, d_h]
        q = self.que_proj(x).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)
        # K : 同 Q 但最后两维转置 → [B, h, d_h, N], 便于 Q · K^T 直接 matmul
        k = self.key_proj(x).view(B, N, self.h, self.head_channels).permute(0, 2, 3, 1)
        # V : [B, h, N, d_h]
        v = self.val_proj(x).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)
        # 注意力矩阵: softmax(Q·K^T / √d_h), 形状 [B, h, N, N]
        att = torch.matmul(q, k) / np.sqrt(self.head_channels)
        att = torch.softmax(att, -1)
        # 聚合: att·V → [B, h, N, d_h] → 拼回 [B, N, h·d_h]
        out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(B, N, self.h * self.head_channels)
        out = self.out_proj(out)          # 通过 W_O 投影回 C 维
        return out


class CrossTaskModule(nn.Module):
    """跨任务模块 (备选 CTM 实现) — 实验比较用, 主路径已采用 model.py 中 CrossTokenMixer.

    将 fus 与 seg 两路特征在 token 空间拼接, 经多头自注意力交互后分离回两路,
    再各自经 MLP 残差更新. 与 model.py 中 CrossTokenMixer 的双向跨注意力实现
    属于 CTM 的两种等价表述, 默认仅启用前者.

    输入:
        fus : [B, C, H, W] 融合分支特征.
        seg : [B, C, H, W] 分割/参考分支特征.
    输出:
        (fus_res, seg_res) : 各自的残差更新, 形状 [B, C, high, width].

    与专利的对应关系:
        - 实验对照实现, 不在主路径; 不构成主权利要求保护范围, 仅供消融对比.
    """

    def __init__(self, in_channels: int, high: int = 32, width: int = 32):
        """构造 CrossTaskModule.

        参数:
            in_channels : 通道数 C.
            high        : 注意力计算时统一池化的目标高度.
            width       : 注意力计算时统一池化的目标宽度.
        """
        super().__init__()
        self.in_channels = in_channels
        # 多头自注意力头数固定为 8
        self.h = 8
        self.high = high
        self.width = width
        # 自适应平均池化, 统一到 (high, width) 以约束注意力计算复杂度
        self.avgpool = nn.AdaptiveAvgPool2d((self.high, self.width))
        # 输出层归一化
        self.ln_output = nn.LayerNorm(in_channels)
        # 两个独立 BN 分别稳定 fus / seg 输入分布
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.bn2 = nn.BatchNorm2d(self.in_channels)
        # 自注意力算子 (复用 SelfAttention)
        self.sa = SelfAttention(self.in_channels, self.h)
        # 两个独立 MLP 头, 用于 fus / seg 各自的残差更新 (1x1 conv → ReLU → 1x1 conv)
        self.mlp1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
        )

    def forward(self, fus: torch.Tensor, seg: torch.Tensor):
        """前向传播: 拼接 token → 自注意力 → 拆分回两路 → MLP 残差.

        参数:
            fus : [B, C, H, W].
            seg : [B, C, H, W].
        返回:
            fus_res, seg_res : [B, C, high, width] 各自的 MLP 输出 (作为残差项).
        """
        B, C, H, W = fus.shape
        # 1. 自适应平均池化到 (high, width), 控制 token 总数 = 2·high·width
        fus_fea = self.avgpool(fus)
        seg_fea = self.avgpool(seg)
        # 2. 独立 BN 稳定输入分布
        fus_fea = self.bn1(fus_fea)
        seg_fea = self.bn2(seg_fea)
        # 3. 展平为 token 序列 [B, C, high·width]
        fus_flat = fus_fea.view(B, C, -1)
        seg_flat = seg_fea.view(B, C, -1)
        # 4. 在 token 维拼接, 并转置成 [B, 2·high·width, C]
        mt_flat = torch.cat((fus_flat, seg_flat), dim=2).permute(0, 2, 1)
        # 5. 自注意力交互, 然后 LN
        mt_flat = self.sa(mt_flat)
        mt_flat = self.ln_output(mt_flat)
        # 6. 拆分还原: [B, 2, high, width, C] → [B, 2, C, high, width]
        mt_flat = mt_flat.view(B, 2, self.high, self.width, self.in_channels)
        mt = mt_flat.permute(0, 1, 4, 2, 3)
        # 7. 切分两路输出
        fus_out = mt[:, 0].contiguous().view(B, self.in_channels, self.high, self.width)
        seg_out = mt[:, 1].contiguous().view(B, self.in_channels, self.high, self.width)
        # 8. 各自经独立 MLP, 输出残差项
        fus_res = self.mlp1(fus_out)
        seg_res = self.mlp2(seg_out)
        return fus_res, seg_res


class CrossAttention(nn.Module):
    """跨注意力算子 Ψ(·, ·) — 专利权 3 中跨令牌查询 CTQ 的底层注意力实现 (P0-4).

    标准 token-token 跨注意力 (CrossQuery 内部使用):
      给定查询源 st 与上下文源 ctf,
        Q = st  · W_Q       (查询)
        K = ctf · W_K       (键)
        V = ctf · W_V       (值)
        Attention = softmax(Q · K^⊤ / √d_h)
        Output    = Attention · V · W_O

    其中 st (source-target) 作为查询源, ctf (context-fused) 作为键/值源,
    符合"基于注意力的令牌-令牌融合"的专利描述.

    输入:
        ctf : [B, N, C] 上下文源 token (提供 K/V).
        st  : [B, N, C] 查询源 token (提供 Q).
    输出:
        out : [B, N, C] 跨注意力聚合输出.

    与专利的对应关系:
        - 权 3 Ψ(·,·) 算子的底层注意力实现;
        - 改造 ID P0-4: Q from st, K/V from ctf, 标准跨注意力 (区别于早期错误实现).
    """

    def __init__(self, in_channels: int, h: int):
        """构造跨注意力.

        参数:
            in_channels : token 维度 C.
            h           : 多头头数, 需满足 C % h == 0.
        """
        super().__init__()
        assert in_channels % h == 0
        self.in_channels = in_channels
        self.head_channels = in_channels // h   # 每头维度 d_h
        self.h = h
        # 4 个独立线性投影: Q / K / V / O
        self.que_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.key_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.val_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.out_proj = nn.Linear(self.h * self.head_channels, in_channels)
        # 与 SelfAttention 共享同款初始化策略, 提升训练稳定性
        self.init_weights()

    def init_weights(self):
        """与 SelfAttention.init_weights 等价: Conv-Kaiming / BN-(1,0) / Linear-N(0,0.001)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, ctf: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        """前向: 实现 Ψ(ctf, st) = softmax(Q·K^⊤/√d_h)·V·W_O.

        参数:
            ctf : 上下文源 [B, N, C], 提供 K, V.
            st  : 查询源   [B, N, C], 提供 Q.
        返回:
            out : [B, N, C] 跨注意力聚合输出.
        """
        # ----------------------------------------------------------------
        # 专利权 3 Ψ(·,·) 标准跨注意力: st 作 Query 源, ctf 作 Key/Value 源
        # 该实施符合 v17 改造 ID P0-4
        # ----------------------------------------------------------------
        B, N = st.shape[:2]
        # Q from st, shape [B, h, N, d_h]
        q = self.que_proj(st).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)
        # K from ctf 转置便于 matmul, shape [B, h, d_h, N]
        k = self.key_proj(ctf).view(B, N, self.h, self.head_channels).permute(0, 2, 3, 1)
        # V from ctf, shape [B, h, N, d_h]
        v = self.val_proj(ctf).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)
        # Attention = softmax(Q · K^⊤ / √d_h), shape [B, h, N, N]
        att = torch.matmul(q, k) / np.sqrt(self.head_channels)
        att = torch.softmax(att, -1)
        # Output = att · V, shape [B, h, N, d_h] → [B, N, h·d_h]
        out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(B, N, self.h * self.head_channels)
        out = self.out_proj(out)          # 经 W_O 投影回 C 维
        return out


class CrossQuery(nn.Module):
    """跨令牌查询 CTQ (Cross-Token Query) — 对应专利权 3.

    CTM 输出混合特征图 F_{3,mix}^m 后, CTQ 在 token 层级执行序贯精炼:
        F_{3,ref}^V  = F_{3,mix}^V  + Up( Ψ( Tok(F_{3,ref}^IR), tmix^V ) )
        F_{3,ref}^IR = F_{3,mix}^IR + Up( Ψ( Tok(F_{3,ref}^V),  tmix^IR ) )

    其中:
      Ψ(·,·) 为跨注意力算子 (内部由 CrossAttention 实现);
      Tok(·)  为将特征图聚合为令牌的算子 (此处用 AdaptiveAvgPool2d 实现);
      Up(·)   为将令牌反映射到空间特征图的上采样/重塑算子 (用 bilinear interpolate).

    CTQ 与 CTM 配合, 完成 F_3 → F_{3,mix} → F_{3,ref} 的两步精炼, 输出权 4 所需的
    精炼特征图 F_{3,ref}^m.

    输入:
        ctf : [B, ?, ?, ?] 上下文模态精炼特征 (已展平为 token, 或已下采样的特征图).
        st  : [B, C, H, W] 待精炼的目标模态特征图.
    输出:
        query_res : [B, C, H, W] 精炼后的目标模态特征图.

    与专利的对应关系:
        - 权 3 中 CTQ 跨令牌查询算子;
        - 内部 Ψ 由 CrossAttention 实现, Up 由 F.interpolate(bilinear) 实现.
    """

    def __init__(self, in_channels: int, high: int = 32, width: int = 32):
        """构造 CTQ.

        参数:
            in_channels : token 维度 C.
            high        : Tok(·) 池化后特征图高度.
            width       : Tok(·) 池化后特征图宽度.
        """
        super().__init__()
        self.in_channels = in_channels
        self.h = 8                         # 多头注意力头数
        self.high = high
        self.width = width
        # Tok(·): 用 AdaptiveAvgPool2d 把任意尺寸特征图压缩到固定 token 网格
        self.avgpool = nn.AdaptiveAvgPool2d((self.high, self.width))
        # 注: 此处历史版本曾有 self.bn2 = nn.BatchNorm2d(in_channels), 但 forward 从未调用.
        # 已在文档化版本中删除以避免 state_dict 出现死参数 (load 旧 ckpt 时请使用 strict=False).
        # 跨注意力输出后的 LayerNorm
        self.ln_output = nn.LayerNorm(self.in_channels)
        # 跨注意力底层算子 Ψ
        self.cs = CrossAttention(self.in_channels, self.h)

    def forward(self, ctf: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        """前向: 实现 CTQ 一次精炼: st ← st + Up( Ψ( ctf, Tok(st) ) ).

        参数:
            ctf : 上下文源 [B, C, h_ctf, w_ctf] 或已经是 token 形式.
            st  : 待精炼的目标模态特征图 [B, C, H, W].
        返回:
            query_res : [B, C, H, W] 精炼后的目标模态特征图.
        """
        B, C, H, W = st.shape
        # ctf 已被外部下采样为合适尺寸, 这里不再 pool
        ctf_fea = ctf
        # 对 st 做 Tok(·): 池化到 (high, width)
        st_fea = self.avgpool(st)
        # 展平为 token 序列 [B, N, C], 其中 N = high·width
        ctf_flat = ctf_fea.view(B, C, -1).permute(0, 2, 1)
        st_flat = st_fea.view(B, C, -1).permute(0, 2, 1)
        # 跨注意力: Ψ(ctf, st), 输出 [B, N, C]
        query_out = self.cs(ctf_flat, st_flat)
        query_out = self.ln_output(query_out)
        # token → 特征图: 转回 [B, C, high, width]
        query_out = query_out.permute(0, 2, 1).contiguous().view(B, C, self.high, self.width)
        # Up(·): 双线性上采样回原始空间分辨率 [B, C, H, W]
        query_out = F.interpolate(query_out, size=(H, W), mode="bilinear")
        # 残差: F_{3,ref}^m = F_{3,mix}^m + Up(Ψ(...))
        query_res = st + query_out
        return query_res


# ---------------------------------------------------------------------------
# Shift modules (for ShiftExpand)
# 本节: 权 6 相关位移注入模块
# ---------------------------------------------------------------------------


class ShiftStrategy:
    """位移策略枚举 — 对应专利权 6.

    VECTOR_SHIFT (=1)            : 启用全局可学习位移方向 v_k
    LEARNABLE_SHIFT_SCALE (=2)   : 启用全局可学习尺度系数 s_k
    可按位或组合 (例如 VECTOR_SHIFT | LEARNABLE_SHIFT_SCALE = 3 同时启用两者).

    默认策略约定 (与 ShiftInject.__init__ 签名严格同步):
        ShiftInject(..., strategy=ShiftStrategy.VECTOR_SHIFT, ...)
      即默认仅启用 VECTOR_SHIFT (位移方向 v_k 可学习, 尺度系数 s_k 固定为 1.0,
      注册为 buffer 而非 Parameter).
      如需让 s_k 也可学习, 须显式传入:
          ShiftStrategy.VECTOR_SHIFT | ShiftStrategy.LEARNABLE_SHIFT_SCALE
      此默认值在 ShiftInject 与本类两处必须保持一致, 修改任一方时同步更新另一方.

    与专利的对应关系:
        - 控制 ShiftInject 内部 v_k / s_k 的可学习性.
    """
    VECTOR_SHIFT = 1                       # 位掩码 0b01: 启用位移向量 v_k (ShiftInject 默认值)
    LEARNABLE_SHIFT_SCALE = 2              # 位掩码 0b10: 启用可学习尺度 s_k (默认未启用)


class ShiftInject(nn.Module):
    """位移注入模块 — 对应专利权 6.

    保存一组 (位移方向 v_k, 尺度系数 s_k):
      v_k = self.shift[layer_idx]        : nn.Parameter, 形状 [D]
      s_k = self.shift_scale[layer_idx]  : nn.Parameter (or buffer), 标量
    在 ShiftExpand 中, 每个 k=1..K 对应一个 ShiftInject 实例,
    用于生成邻域样本 e^(k) = e + μ_k(e) · s_k · v_k.

    参数:
      num_layers              - 层数 (通常 = 1, 每个邻域样本一组参数)
      hidden_dim              - 嵌入维度 D
      strategy                - 是否启用位移 / 是否可学习尺度
      shift_scale_init_value  - 尺度初值 (默认 1.0)

    输入:
        x         : [B, D] 输入嵌入.
        layer_idx : 选择第几组 (v_k, s_k).
        apply_scale : True 时乘以 s_k, False 时使用 1.0 (调试用).
    输出:
        x + scale * shift : [B, D] 位移注入后的嵌入 (尚未与门控 μ_k 相乘, 由调用方处理).

    与专利的对应关系:
        - 权 6 公式 e^(k) = e + μ_k(e)·s_k·v_k 中 v_k / s_k 的承载体.
    """

    def __init__(self, num_layers: int, hidden_dim: int, strategy: int = ShiftStrategy.VECTOR_SHIFT,
                 shift_scale_init_value: float = 1.0):
        """构造位移注入.

        参数:
            num_layers              : 位移组数 (一般 = 1).
            hidden_dim              : 嵌入维度 D.
            strategy                : 位移策略位掩码 (见 ShiftStrategy).
                                      默认 = ShiftStrategy.VECTOR_SHIFT (与 ShiftStrategy
                                      类 docstring "默认策略约定" 段严格同步;
                                      修改默认值时必须同步两处).
            shift_scale_init_value  : 尺度初值 (默认 1.0).
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.strategy = strategy
        # 可学习位移方向 v_k: 小方差正态初始化 (std=0.01), 避免初期过强扰动
        self.shift = nn.Parameter(torch.empty(num_layers, hidden_dim).normal_(mean=0.0, std=0.01))
        # 尺度 s_k: 若策略启用 LEARNABLE_SHIFT_SCALE 则可学习, 否则注册为固定 1.0 buffer
        if strategy & ShiftStrategy.LEARNABLE_SHIFT_SCALE:
            self.shift_scale = nn.Parameter(torch.full([num_layers], shift_scale_init_value))
        else:
            self.register_buffer("shift_scale", torch.ones(num_layers))

    def forward(self, x: torch.Tensor, layer_idx: int, apply_scale: bool = True):
        """前向: x + scale · v_k.

        参数:
            x           : [B, D] 输入嵌入.
            layer_idx   : 位移组索引.
            apply_scale : True 表示乘以 s_k, False 表示 1.0.
        返回:
            x + scale * shift : [B, D] (门控 μ_k 由外部 ShiftExpand 计算并乘进来).
        """
        shift = self.shift[layer_idx]                                   # 形状 [D], 位移方向 v_k
        scale = self.shift_scale[layer_idx] if apply_scale else 1.0     # 标量 s_k 或 1.0
        return x + scale * shift                                        # 广播相加, 输出 [B, D]


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """截断正态分布初始化辅助函数 (generic).

    将 tensor 的元素采样自截断到 [a, b] 区间的正态分布 N(mean, std^2),
    使用反 CDF 方法 (inverse CDF / erfinv) 严格保持截断分布.

    参数:
        tensor : 待初始化的张量 (in-place 修改).
        mean   : 截断前正态分布的均值.
        std    : 截断前正态分布的标准差.
        a, b   : 截断区间下/上界.
    返回:
        tensor : 同一对象 (in-place 已修改).

    非权利要求范围: 通用初始化辅助.
    """
    # Truncated normal init helper（generic）
    def norm_cdf(x):
        """标准正态 CDF: Φ(x) = (1 + erf(x/√2)) / 2."""
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    # 警告: 截断区间距离均值超过 2σ 时, 反 CDF 采样质量下降
    if (mean < a - 2 * std) or (mean > b + 2 * std):
        import warnings
        warnings.warn("mean is more than 2 std from [a, b] in trunc_normal_.")

    with torch.no_grad():
        # 反 CDF 步骤:
        l = norm_cdf((a - mean) / std)       # 下界对应的 CDF 概率
        u = norm_cdf((b - mean) / std)       # 上界对应的 CDF 概率
        tensor.uniform_(l, u)                # 1) 先在 [l, u] 区间均匀采样
        tensor.mul_(2)                       # 2) 重映射到 [2l, 2u]
        tensor.sub_(1)                       # 3) 减 1 → [2l-1, 2u-1] ⊂ [-1, 1]
        tensor.erfinv_()                     # 4) erfinv(·) 得到标准正态等价值
        tensor.mul_(std * math.sqrt(2.0))    # 5) 缩放回目标 std
        tensor.add_(mean)                    # 6) 平移回目标 mean
        tensor.clamp_(min=a, max=b)          # 7) 数值安全 clamp 截断
        return tensor


# ---------------------------------------------------------------------------
# DualExpertKD heads and losses
# 本节: 工程辅助模块 — 不在权利要求保护范围内
# ---------------------------------------------------------------------------


class DualExpertHead(nn.Module):
    """双专家分类头 (工程辅助, 未在权利要求保护范围内).

    三个独立的线性分类器: VIS 专家头 / IR 专家头 / 共享头.
    通过 dual_expert_losses 计算专家头之间以及与共享头之间的蒸馏型一致性损失,
    用于辅助优化但不构成专利保护内容.

    输入:
        feat_v : [B, D] 可见光分支嵌入.
        feat_r : [B, D] 红外分支嵌入.
    输出:
        (logits_v, logits_r, logits_c):
            logits_v : [B, num_classes] VIS 专家头输出.
            logits_r : [B, num_classes] IR  专家头输出.
            logits_c : [2B, num_classes] 共享头对 [feat_v; feat_r] 拼接后输出.

    非权利要求范围: 蒸馏型工程辅助, 不构成专利保护.
    """

    def __init__(self, in_dim: int, num_classes: int):
        """构造三个独立线性分类头.

        参数:
            in_dim      : 输入嵌入维度 D.
            num_classes : 类别数.
        """
        super().__init__()
        # 三个独立的线性头: VIS 专家 / IR 专家 / 共享
        self.head_v = nn.Linear(in_dim, num_classes, bias=True)
        self.head_r = nn.Linear(in_dim, num_classes, bias=True)
        self.head_c = nn.Linear(in_dim, num_classes, bias=True)

    def forward(self, feat_v: torch.Tensor, feat_r: torch.Tensor):
        """前向: 分别计算专家头与共享头的 logits.

        参数:
            feat_v : [B, D] 可见光嵌入.
            feat_r : [B, D] 红外嵌入.
        返回:
            logits_v : [B, num_classes].
            logits_r : [B, num_classes].
            logits_c : [2B, num_classes] (前 B 行对应 feat_v, 后 B 行对应 feat_r).
        """
        logits_v = self.head_v(feat_v)       # VIS 专家
        logits_r = self.head_r(feat_r)       # IR  专家
        # 共享头一次性处理两模态拼接后的输入, 输出 [2B, num_classes]
        logits_c = self.head_c(torch.cat([feat_v, feat_r], dim=0))
        return logits_v, logits_r, logits_c


def dual_expert_losses(
    logits_v: torch.Tensor,
    logits_r: torch.Tensor,
    logits_c: torch.Tensor,
    labels_v: torch.Tensor,
    labels_r: torch.Tensor,
    lambda_cross: float = 0.0,
    lambda_kl: float = 0.0,
):
    """计算 DualExpertKD 辅助损失 (工程辅助, 不在权利要求保护范围内).

    包含 3 部分:
      1. 各分类头的 ID 损失 (CE)
      2. 跨预测损失 (VIS 头预测 IR 标签 + IR 头预测 VIS 标签)
      3. 专家头与共享头之间的 KL 一致性损失
    总损失: loss_id + λ_cross · loss_cross + λ_kl · loss_kl

    参数:
        logits_v     : [B, num_classes] VIS 专家头输出.
        logits_r     : [B, num_classes] IR  专家头输出.
        logits_c     : [2B, num_classes] 共享头输出 (前 B 对应 VIS 输入, 后 B 对应 IR 输入).
        labels_v     : [B] VIS 真实标签.
        labels_r     : [B] IR  真实标签.
        lambda_cross : 跨预测损失权重 (默认 0, 需显式开启).
        lambda_kl    : KL 一致性损失权重 (默认 0, 需显式开启).
    返回:
        loss      : 总损失标量.
        loss_dict : 各子项数值字典 (loss_id / loss_cross / loss_kl).

    非权利要求范围: 蒸馏型工程辅助, 不构成专利保护.
    """
    ce = nn.CrossEntropyLoss()
    # 将共享头输出按行切成 VIS 与 IR 两半 (前一半对应 VIS 输入, 后一半对应 IR 输入)
    logits_c_v, logits_c_r = logits_c.chunk(2, dim=0)

    # ---- (1) ID 损失: 4 项交叉熵之和 (两专家头 + 共享头对两模态各预测一次) ----
    loss_id = (
        ce(logits_v, labels_v) + ce(logits_r, labels_r) + ce(logits_c_v, labels_v) + ce(logits_c_r, labels_r)
    )

    # ---- (2) 跨预测损失: VIS 头预测 IR 标签 + IR 头预测 VIS 标签 ----
    #   强化跨模态身份语义一致性
    loss_cross = ce(logits_v, labels_r) + ce(logits_r, labels_v)

    # ---- (3) KL 一致性损失: 专家头(log-prob) 与共享头(prob) 之间的 KL 散度 ----
    pv = F.log_softmax(logits_v, dim=1)    # VIS 专家头 log-概率
    pr = F.log_softmax(logits_r, dim=1)    # IR  专家头 log-概率
    pc_v = F.softmax(logits_c_v, dim=1)    # 共享头对 VIS 输入的概率分布 (作为 "教师")
    pc_r = F.softmax(logits_c_r, dim=1)    # 共享头对 IR  输入的概率分布
    loss_kl = F.kl_div(pv, pc_v, reduction="batchmean") + F.kl_div(pr, pc_r, reduction="batchmean")

    # 加权求和得到最终损失
    loss = loss_id + lambda_cross * loss_cross + lambda_kl * loss_kl
    return loss, {"loss_id": loss_id.item(), "loss_cross": loss_cross.item(), "loss_kl": loss_kl.item()}
