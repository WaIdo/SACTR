# ============================================================================
# 文件: train.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: 训练入口 (端到端训练驱动脚本)
#
# 主要职责:
#   1) 解析命令行参数 (argparse) — 覆盖数据集 / 优化器 / 模型超参 / 损失加权;
#   2) 构造 CMShipReID 跨模态训练集 + 评测协议 (权 1 S1/S7);
#   3) 构造 SACTR 完整网络 (主干 + 子空间投影 + CTM + Shift + XRA + 分类器);
#   4) 装配并反传专利权 9 总损失;
#   5) 周期性评测 + 维护 best checkpoint (Rank-1 最高的模型).
#
# 训练形状约定 (后文 docstring/注释统一沿用):
#   B  = args.batch_size    (P, 每 batch 身份数 / 每模态)
#   K  = args.num_pos       (每身份每模态正样本数)
#   2B = 主分支跨模态样本数  (modal_a/modal_b 各 B*K 张, 拼接后为 "2B")
#   D  = pool_dim = 2048    (ResNet50 最后通道数, 也是 BNNeck 嵌入维)
#   M  = 1 + K_shifts       (主分支 + ShiftExpand 扩展分支总数, K_shifts=2)
#
# 关键损失装配对应专利权 9 总损失:
#   ℒ_total = ℒ_id + λ_aux·ℒ_id-aux + ℒ_tri + λ_1·ℒ_sub + λ_2·ℒ_ort
#           + ℒ_xra + ℒ_loc + ℒ_shift
# 各项变量名对照表:
#   loss_id   = ℒ_id        身份分类损失 (权 5/9)
#   args.lambda_id_aux * criterion_id(aux_logits, ...) = λ_aux·ℒ_id-aux (权 9)
#   loss_tri  = ℒ_tri       Triplet 损失 (权 9, OriTripletLoss)
#   loss_cpm  = λ_1·ℒ_sub   身份子空间总损失 (权 1/8, SubspacePairLoss, λ_1 = args.lambda_1)
#   loss_ort  = λ_2·ℒ_ort   位移方向正交损失 (权 7, λ_2 = args.lambda_2)
#   loss_xra  = ℒ_xra       自/跨重建总损失 (权 4)
#   loss_ctm  = ℒ_loc       局部性正则损失 (权 3, 历史变量名 ctm/dcti_corr)
#   loss_align = ℒ_shift     中心对齐损失 (权 7)
#   loss_dex   = (工程辅助)  DualExpertKD 蒸馏一致性, 不在权利要求保护范围
#
# 详细的代码-专利对应表参见同目录 "专利-代码对应表.md".
# ============================================================================

# ----------------------------------------------------------------------------
# 通用依赖导入
#   - argparse / os / sys / time : 命令行参数 / 系统接口 / 计时
#   - numpy / torch / torch.nn / torch.optim : 数值与深度学习核心
#   - cudnn : 启用 cudnn 自动 benchmark, 加速固定形状卷积
#   - torchvision.transforms : 训练 / 测试图像增广管线
# ----------------------------------------------------------------------------
from __future__ import print_function     # Python2 兼容 print() 语法 (历史保留)
import argparse                              # 命令行参数解析
import sys                                   # 系统接口 (重定向 stdout 到日志)
import os                                    # 路径与环境变量 (CUDA_VISIBLE_DEVICES)
import time                                  # 计时 (训练/评测耗时统计)
import numpy as np                           # 数值数组 (用于评测指标计算)
import torch                                 # PyTorch 主包
import torch.nn as nn                        # 神经网络模块 (nn.CrossEntropyLoss 等)
import torch.nn.functional as F              # 函数式接口 (F.kl_div / F.log_softmax / F.normalize 等)
import torch.optim as optim                  # 优化器 (SGD / Adam)
import torch.backends.cudnn as cudnn         # cuDNN 后端 (benchmark 模式)
from torch.autograd import Variable          # Variable (历史接口, 与 Tensor 等价)
import torch.utils.data as data              # DataLoader / Dataset 基类
import torchvision                            # torchvision 顶层 (用于增广 namespace)
import torchvision.transforms as transforms  # 图像增广管线 (Resize/RandomCrop/...)
import os                                    # (重复 import, 历史遗留)
import sys                                   # (重复 import, 历史遗留)
# ----------------------------------------------------------------------------
# 项目内部模块导入
#   - CMShipData / TestData : CMShipReID 训练 / 测试数据集封装 (权 1 S1 数据采集)
#   - embed_net             : 主干 + SACTR 完整网络 (权 1/2/3/4/5/6/7/8/9)
#   - OriTripletLoss        : Batch-hard Triplet 损失 (权 9, ℒ_tri)
#   - SubspacePairLoss      : Grassmann 流形 + SES 身份子空间总损失 (权 1 S6 / 权 8 / 权 9, ℒ_sub)
#   - RandomErasing         : 随机擦除增广 (工程辅助, 提升泛化)
#   - cmship_dataset.*      : CMShipReID 数据集索引 / 评测协议 (权 1 S1)
#   - dual_expert_losses    : DualExpertKD 蒸馏一致性 (工程辅助, 不在权利要求范围)
# ----------------------------------------------------------------------------
from data_loader import CMShipData, TestData
from model import embed_net
from utils import *
from eval_metrics import eval_regdb
from loss import OriTripletLoss, SubspacePairLoss
from tensorboardX import SummaryWriter
from random_erasing import RandomErasing
from cmship_dataset import (
    resolve_modality,
    resolve_image_root,
    read_id_file,
    parse_shot_list,
    parse_direction_tokens,
    format_direction,
    filter_ids_by_modality,
    process_query_cmship,
    process_gallery_cmship,
    build_cmship_shot_subsets,
)
from sactr_blocks import dual_expert_losses

# ============================================================================
# 命令行参数 (argparse) — 训练 / 评测的全部可调超参
#   - 数据集 / 优化器 / 学习率 / 主干 / 分辨率等通用项
#   - 与专利权 9 总损失公式中各 λ 加权系数一一对应:
#       lambda_1          → λ_1 (身份子空间总损失 ℒ_sub 权重, 权 8)
#       lambda_2          → λ_2 (位移方向正交损失 ℒ_ort 权重, 权 7)
#       lambda_xra_sr/cr  → ℒ_xra 内部自/跨重建子项权重 (权 4)
#       lambda_shift_align→ γ_shift (ℒ_shift 中心对齐权重, 权 7)
#       ctm_lambda        → CrossTokenMixer 残差强度 (权 3)
#       lambda_ctm_corr   → ℒ_loc 局部性正则权重 (权 3)
#       lambda_id_aux     → λ_aux (辅助 ID 损失权重, 权 9)
#       lambda_dex_*      → DualExpertKD 蒸馏 (工程辅助, 不在权利要求范围)
# ============================================================================
parser = argparse.ArgumentParser(description='PyTorch Cross-Modality Training')
parser.add_argument('--dataset', default='cmship', help='dataset name (cmship only)')  # 数据集名 (本工程仅支持 cmship)
parser.add_argument('--lr', default=0.001, type=float, help='learning rate')  # 学习率
parser.add_argument('--optim', default='adam', type=str, help='optimizer')  # 优化器: adam / sgd
parser.add_argument('--arch', default='resnet50', type=str, help='network baseline:resnet18 or resnet50')  # 主干网络 (默认 ResNet50)
parser.add_argument('--resume', '-r', default='', type=str, help='resume from checkpoint')  # 断点续训路径
parser.add_argument('--test-only', action='store_true', help='test only')  # 仅评测开关
parser.add_argument('--model_path', default='checkpoints_sactr/', type=str, help='model save path')  # 模型保存路径
parser.add_argument('--save_epoch', default=20, type=int, metavar='s', help='save model every 10 epochs')  # 保存间隔
parser.add_argument('--log_path', default='log_sactr/', type=str, help='log save path')  # 日志保存路径
parser.add_argument('--vis_log_path', default='log_sactr/vis_log/', type=str, help='log save path')  # TensorBoard 可视化日志路径
parser.add_argument('--workers', default=4, type=int, metavar='N', help='number of data loading workers (default: 4)')  # DataLoader worker 数
parser.add_argument('--img_w', default=144, type=int, metavar='imgw', help='img width')  # 输入宽度 (cmship 内部会强制 224)
parser.add_argument('--img_h', default=384, type=int, metavar='imgh', help='img height')  # 输入高度 (cmship 内部会强制 224)
parser.add_argument('--batch-size', default=6, type=int, metavar='B', help='training batch size')  # 每模态 ID 数 (P), 实际 batch = B*num_pos
parser.add_argument('--test-batch', default=4, type=int, metavar='tb', help='testing batch size')  # 评测 batch
parser.add_argument('--margin', default=0.3, type=float, metavar='margin', help='triplet loss margin')  # Triplet margin (权 9 ℒ_tri)
parser.add_argument('--erasing_p', default=0.5, type=float, help='Random Erasing probability, in [0,1]')  # 随机擦除概率
parser.add_argument('--num_pos', default=4, type=int, help='num of pos per identity in each modality')  # 每身份每模态正样本数 (K)
parser.add_argument('--trial', default=2, type=int, metavar='t', help='trial (only for RegDB dataset)')  # RegDB trial 编号 (本工程不使用)
parser.add_argument('--seed', default=0, type=int, metavar='t', help='random seed')  # 全局随机种子
parser.add_argument('--gpu', default='3', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')  # 指定 GPU 设备号
parser.add_argument('--mode', default='all', type=str, help='all or indoor')  # SYSU 数据集场景模式 (本工程不使用)
# ----- 专利权 9 总损失各 λ 加权系数 -----
parser.add_argument('--lambda_1', default=0.4, type=float, help='lambda_1')  # λ_1: 身份子空间总损失 ℒ_sub 权重 (权 8)
parser.add_argument('--lambda_2', default=0.01, type=float, help='lambda_2')  # λ_2: 位移方向正交损失 ℒ_ort 权重 (权 7)
# ----- ℒ_xra 自/跨重建损失子项权重 (权 4) -----
parser.add_argument('--lambda_xra_sr', default=0.5, type=float,
                    help='weight for XReconAlign self-reconstruction loss (L_sr)')  # 自重建分量权重
parser.add_argument('--lambda_xra_cr', default=0.5, type=float,
                    help='weight for XReconAlign cross-reconstruction loss (L_cr)')  # 跨重建分量权重
parser.add_argument('--xra_beta', default=0.5, type=float,
                    help='cosine gap weight inside XReconAlign cross-reconstruction')  # 跨重建中余弦间隔权重 β
# ----- ℒ_shift 中心对齐损失权重 (权 7) -----
parser.add_argument('--lambda_shift_align', default=0.05, type=float,
                    help='weight for ShiftExpand context alignment loss (gamma)')  # γ_shift: 中心对齐权重
# ----- CrossTokenMixer / 局部性正则 ℒ_loc (权 3) -----
parser.add_argument('--ctm_lambda', default=0.5, type=float,
                    help='strength of CrossTokenMixer cross-attention residual (lambda in formula)')  # CTM 残差强度 λ_ctm
parser.add_argument('--lambda_ctm_corr', default=0.01, type=float,
                    help='weight for CrossTokenMixer local-correlation regularizer')  # ℒ_loc 局部性正则权重
parser.add_argument('--ctm_corr_radius', default=3, type=int,
                    help='radius (in tokens) for local mask in CrossTokenMixer corr regularizer')  # 局部 token 半径 r
parser.add_argument('--ctm_dim', default=0, type=int,
                    help='attention hidden dim for CrossTokenMixer (0 means use channels)')  # CTM 注意力隐藏维 (0=与通道数一致)
parser.add_argument('--ctm_delta', default=0.15, type=float,
                    help='fusion weight for CrossTokenMixer-projected features into base embedding')  # δ: CTM 投影特征融合权重
parser.add_argument('--lambda_ctm_tri', default=0.05, type=float,
                    help='optional extra triplet loss weight on CrossTokenMixer-projected pooled features')  # 可选 CTM 额外 Triplet (工程辅助)
parser.add_argument('--lambda_ctm_id', default=0.01, type=float,
                    help='optional extra ID loss weight on CrossTokenMixer-projected pooled features')  # 可选 CTM 额外 ID (工程辅助)
parser.add_argument('--use_ctq', action='store_true', default=True,
                    help='enable CrossQuery inside CrossTokenMixer cross-token interaction')  # 是否在 CTM 中启用跨模态 Query
parser.add_argument('--alpha_mix', default=0.5, type=float,
                    help='residual mix factor for CrossTokenMixer outputs relative to original feature map')  # α: CTM 输出残差融合系数
# ----- ShiftExpand/SEM 模块开关 (权 6/7) -----
parser.add_argument('--shift_enable', action='store_true', default=True,
                    help='enable ShiftExpand/SEM branch')  # 是否启用语义偏移扩展模块 (产生 K 个扩展分支)
# ----- DualExpertKD 蒸馏一致性 (工程辅助, 默认 0, 不在权利要求范围) -----
parser.add_argument('--lambda_dex_cross', default=0.0, type=float,
                    help='weight for DualExpertKD cross-predict loss '
                         '(default 0: 工程辅助, 不在专利权 9 总损失公式内, 启用需显式设置)')
parser.add_argument('--lambda_dex_kl', default=0.0, type=float,
                    help='weight for DualExpertKD KL consistency '
                         '(default 0: 工程辅助, 不在专利权 9 总损失公式内, 启用需显式设置)')
parser.add_argument('--dex_start', default=40, type=int,
                    help='epoch to start applying DualExpertKD (warmup delay)')  # DualExpertKD 启动 epoch (warmup)
parser.add_argument('--dex_temp', default=0.7, type=float,
                    help='temperature for DualExpertKD logits')  # 蒸馏温度 T
parser.add_argument('--dex_conf_thresh', default=0.6, type=float,
                    help='confidence threshold for DualExpertKD gating (base softmax max)')  # 蒸馏门控置信度阈值
# ----- λ_aux 辅助 ID 损失 (权 9 中独立项) -----
parser.add_argument('--lambda_id_aux', default=0.1, type=float,
                    help='weight for auxiliary ID loss on randomly sampled ShiftExpand branch')  # λ_aux: 辅助 ID 损失权重
# ----- ShiftExpand 运行中心动量 / Triplet 馈入模式 (权 6/7) -----
parser.add_argument('--shift_center_m', default=0.8, type=float,
                    help='momentum for ShiftExpand running ID centers used as align teacher')  # 中心 EMA 动量 m
parser.add_argument('--shift_triplet_mode', default='random', choices=['fused', 'random'],
                    help='how to feed ShiftExpand embeddings into Triplet: fused mean or random branch per sample')  # Triplet 输入策略
# ----- 内部 baseline 预设 (消融实验用, 不修改主默认值) -----
parser.add_argument('--baseline_mode', default='full', choices=['full', 'b0', 'b1', 'b2', 'b3', 'b4'],
                    help='internal baseline preset (full/b0/b1/b2/b3/b4)')  # baseline 消融配置
parser.add_argument('--epochs', default=200, type=int, help='total training epochs')  # 训练总 epoch 数
parser.add_argument('--weight-decay', default=5e-4, type=float, help='weight decay')  # 权重衰减 (L2 正则)
parser.add_argument('--adam-beta1', default=0.9, type=float, help='Adam beta1')  # Adam 一阶矩衰减系数
parser.add_argument('--adam-beta2', default=0.999, type=float, help='Adam beta2')  # Adam 二阶矩衰减系数
# ----- CMShipReID 数据集相关参数 (权 1 S1 数据集划分 / 评测协议) -----
parser.add_argument('--cmship-root', default='./CMshipReID-dataset', type=str,
                    help='root directory containing CMShipReID/ and exp/')  # 数据集根目录
parser.add_argument('--modal-a', default='vis', type=str, help='first modality (mapped to stream A)')  # 模态 A (默认可见光 vis)
parser.add_argument('--modal-b', default='nir', type=str, help='second modality (mapped to stream B)')  # 模态 B (默认近红外 nir)
parser.add_argument('--eval-directions', default='forward,backward', type=str,
                    help='comma separated evaluation directions (e.g., forward,backward or vis-nir,nir-vis)')  # 评测方向 (正/反向跨模态检索)
parser.add_argument('--shot-list', default='multi,1,3,5,10', type=str,
                    help='gallery shot configurations (multi plus optional integers); ignored when gallery_shot_per_cam > 0')  # gallery shot 配置
parser.add_argument('--multi_query', default='off', type=str,
                    help='multi-query pooling: off|mean|gem|max')  # 多 query 池化方式
parser.add_argument('--gem_p', default=3.0, type=float, help='GeM pooling exponent')  # GeM 池化指数 p
parser.add_argument('--gallery_shot_per_cam', default=0, type=int,
                    help='number of gallery images per (ID,cam); 0=use all')  # 每 (ID, cam) gallery 抽样数
parser.add_argument('--gallery_repeats', default=10, type=int,
                    help='repeats for gallery sampling')  # gallery 重复采样次数 (统计置信区间)
parser.add_argument('--gallery_seed', default=0, type=int,
                    help='base seed for gallery sampling')  # gallery 抽样种子
parser.add_argument('--eval_level', default='image', choices=['image', 'id'],
                    help='evaluation level: image or id')  # 评测口径 (image-level / id-level)
parser.add_argument('--cmship-random-split', default='off', choices=['off', 'on'],
                    help='for cmship: use random ID split (based on available_id) instead of fixed train/val/test files')  # 是否使用随机 ID 划分

# 解析命令行参数并设置可见 GPU 设备
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu  # 必须在 import torch.cuda 相关上下文之前生效

# ============================================================================
# baseline 预设 (内部消融实验, 非权利要求范围)
#   - 通过 --baseline_mode 选择 b0/b1/b2/b3/b4 来关闭部分模块, 而无需手动修改
#     众多 λ 系数.
#   - 'full' 等价于专利主流程 (完整 SACTR), 即不做任何覆盖.
#   - b0 : 纯 backbone + ID/Triplet (关闭 XRA/CTM/Shift/子空间)
#   - b1 : 仅保留 ShiftExpand 结构, 关闭其相关损失
#   - b2 : 仅启用身份子空间损失 (ℒ_sub)
#   - b3 : 仅启用 CrossTokenMixer (ℒ_loc/CTM)
#   - b4 : 仅启用 XReconAlign (ℒ_xra)
# 该函数被调用两次 (apply_baseline_presets 与下方 apply_baseline), 历史遗留
# 双入口, 行为一致, 属于工程辅助代码.
# ============================================================================
def apply_baseline_presets(a):
    """根据 baseline 预设关闭对应模块的损失系数.

    Args:
        a (argparse.Namespace): 命令行参数对象, 将被原地 (in-place) 修改.
    Returns:
        None. 通过修改 a 的属性来传递结果.
    与专利对应关系:
        非权利要求范围 (工程辅助), 仅用于消融实验.
    """
    mode = a.baseline_mode.lower()
    if mode == 'full':
        return  # full = 完整 SACTR, 不做任何覆盖
    if mode == 'b0':
        # b0: 关闭 XRA / CTM / Shift / 子空间损失, 等同于纯 backbone + ID/Triplet
        a.lambda_xra_sr = 0.0; a.lambda_xra_cr = 0.0
        a.ctm_lambda = 0.0; a.lambda_ctm_corr = 0.0; a.use_ctq = False; a.alpha_mix = 0.0; a.ctm_delta = 0.0
        a.shift_enable = False; a.lambda_1 = 0.0; a.lambda_2 = 0.0; a.lambda_shift_align = 0.0; a.lambda_id_aux = 0.0
        a.shift_triplet_mode = 'fused'
    elif mode == 'b1':
        # b1: 仅保留 ShiftExpand 结构, 不计算其损失
        a.lambda_xra_sr = 0.0; a.lambda_xra_cr = 0.0
        a.ctm_lambda = 0.0; a.lambda_ctm_corr = 0.0; a.use_ctq = False; a.alpha_mix = 0.0; a.ctm_delta = 0.0
        a.shift_enable = True; a.lambda_1 = 0.0; a.lambda_2 = 0.0; a.lambda_shift_align = 0.0; a.lambda_id_aux = 0.0
    elif mode == 'b2':
        # b2: 仅启用子空间损失 (ℒ_sub), 关闭 XRA/CTM
        a.lambda_xra_sr = 0.0; a.lambda_xra_cr = 0.0
        a.ctm_lambda = 0.0; a.lambda_ctm_corr = 0.0; a.use_ctq = False; a.alpha_mix = 0.0; a.ctm_delta = 0.0
        a.shift_enable = True
    elif mode == 'b3':
        # b3: 仅启用 CrossTokenMixer (ℒ_loc), 关闭 XRA 与 ShiftExpand 损失
        a.lambda_xra_sr = 0.0; a.lambda_xra_cr = 0.0
        a.shift_enable = False; a.lambda_1 = 0.0; a.lambda_2 = 0.0; a.lambda_shift_align = 0.0; a.lambda_id_aux = 0.0
        a.shift_triplet_mode = 'fused'
    elif mode == 'b4':
        # b4: 仅启用 XReconAlign (ℒ_xra), 关闭 CTM 与 ShiftExpand 损失
        a.ctm_lambda = 0.0; a.lambda_ctm_corr = 0.0; a.use_ctq = False; a.alpha_mix = 0.0; a.ctm_delta = 0.0
        a.shift_enable = False; a.lambda_1 = 0.0; a.lambda_2 = 0.0; a.lambda_shift_align = 0.0; a.lambda_id_aux = 0.0
        a.shift_triplet_mode = 'fused'

apply_baseline_presets(args)  # 应用预设 (第一次入口, 与下方 apply_baseline 行为一致, 历史遗留)

# ----------------------------------------------------------------------------
# apply_baseline: 与 apply_baseline_presets 行为等价的第二入口
#   - 历史代码中两个函数均存在, 此处保留以维持向后兼容; 实际无副作用 (重复设零).
#   - 非权利要求范围, 工程辅助.
# ----------------------------------------------------------------------------
def apply_baseline(args):
    """根据 baseline 预设关闭对应模块 (与 apply_baseline_presets 等价).

    Args:
        args (argparse.Namespace): 命令行参数对象, in-place 修改.
    Returns:
        None.
    与专利对应关系:
        非权利要求范围, 仅用于消融实验入口冗余保留.
    """
    mode = args.baseline_mode.lower()
    if mode == 'full':
        return
    if mode == 'b0':
        # pure backbone + ID/Triplet (关闭全部 SACTR 子模块)
        args.lambda_xra_sr = 0.0
        args.lambda_xra_cr = 0.0
        args.ctm_lambda = 0.0
        args.lambda_ctm_corr = 0.0
        args.use_ctq = False
        args.alpha_mix = 0.0
        args.ctm_delta = 0.0
        args.shift_enable = False
        args.lambda_1 = 0.0
        args.lambda_2 = 0.0
        args.lambda_shift_align = 0.0
        args.lambda_id_aux = 0.0
        args.shift_triplet_mode = 'fused'
    elif mode == 'b1':
        # only Shift structure, no shift losses (仅保留 Shift 结构而不计损失)
        args.lambda_xra_sr = 0.0
        args.lambda_xra_cr = 0.0
        args.ctm_lambda = 0.0
        args.lambda_ctm_corr = 0.0
        args.use_ctq = False
        args.alpha_mix = 0.0
        args.ctm_delta = 0.0
        args.shift_enable = True
        args.lambda_1 = 0.0
        args.lambda_2 = 0.0
        args.lambda_shift_align = 0.0
        args.lambda_id_aux = 0.0
    elif mode == 'b2':
        # only subspace losses (仅启用身份子空间总损失 ℒ_sub)
        args.lambda_xra_sr = 0.0
        args.lambda_xra_cr = 0.0
        args.ctm_lambda = 0.0
        args.lambda_ctm_corr = 0.0
        args.use_ctq = False
        args.alpha_mix = 0.0
        args.ctm_delta = 0.0
        args.shift_enable = True
    elif mode == 'b3':
        # only CTM (仅启用 CrossTokenMixer / ℒ_loc 局部性正则)
        args.lambda_xra_sr = 0.0
        args.lambda_xra_cr = 0.0
        args.shift_enable = False
        args.lambda_1 = 0.0
        args.lambda_2 = 0.0
        args.lambda_shift_align = 0.0
        args.lambda_id_aux = 0.0
        args.shift_triplet_mode = 'fused'
    elif mode == 'b4':
        # only XRA (仅启用 XReconAlign / ℒ_xra)
        args.ctm_lambda = 0.0
        args.lambda_ctm_corr = 0.0
        args.use_ctq = False
        args.alpha_mix = 0.0
        args.ctm_delta = 0.0
        args.shift_enable = False
        args.lambda_1 = 0.0
        args.lambda_2 = 0.0
        args.lambda_shift_align = 0.0
        args.lambda_id_aux = 0.0
        args.shift_triplet_mode = 'fused'

apply_baseline(args)  # 第二次入口 (与上方等价, 历史遗留)

# ----------------------------------------------------------------------------
# 稳定性约束: 当 CrossTokenMixer / ShiftExpand 联合启用时, 强制最小权重以避免
# 训练初期数值塌缩 / 模态崩塌 / 中心估计抖动.
#   - 工程经验值, 非权利要求范围 (用户仍可通过 baseline 显式置零关闭).
# ----------------------------------------------------------------------------
if args.ctm_lambda > 0:
    if args.lambda_ctm_corr < 0.01:
        print('[info] lambda_ctm_corr too low, set to 0.01 for stability.')
        args.lambda_ctm_corr = 0.01  # 保证 ℒ_loc 仍提供局部性引导
    if args.alpha_mix < 0.1:
        print('[info] alpha_mix too low, set to 0.1 for stability.')
        args.alpha_mix = 0.1  # 保证 CTM 残差仍能注入主特征图
    if args.ctm_delta < 0.1:
        print('[info] ctm_delta too low, set to 0.1 for stability.')
        args.ctm_delta = 0.1  # 保证 CTM 池化特征对 BNNeck 嵌入仍有贡献
    if args.lambda_shift_align < 0.05:
        print('[info] lambda_shift_align too low, set to 0.05 when CrossTokenMixer enabled.')
        args.lambda_shift_align = 0.05  # γ_shift 下限 (中心对齐)
    if args.lambda_id_aux < 0.1:
        # 修复 HIGH-2: 不再强制覆盖用户设定值, 仅打印警告.
        # 论文/权 9 推荐 λ_aux ≥ 0.1 以平衡辅助 ID 损失, 但允许用户显式调低或关闭.
        print(f'[warn] lambda_id_aux={args.lambda_id_aux} < 0.1, 与论文设置不同')
    if args.lambda_1 > 0.4:
        print('[info] lambda_1 (CPM) clipped to 0.4 to reduce conflict with CrossTokenMixer.')
        args.lambda_1 = 0.4  # λ_1 上限, 防止子空间损失抢占梯度

set_seed(args.seed)  # 全局随机种子 (numpy / torch / cuda), 保证可复现性 (权 1 S7)

# ============================================================================
# 数据集与全局路径初始化 (权 1 S1: 海事可见光-红外 ReID 数据集)
#   - CMShipReID 主数据集; 兼容 Tri-band 与 VAIS 变体 (识别根目录名).
#   - cmship 默认输入分辨率覆盖为 224x224.
#   - pool_dim=2048 对应 ResNet-50 输出通道数.
# ============================================================================
dataset = args.dataset                       # 数据集名 (本工程仅支持 cmship)
cmship_config = None                          # CMShip 评测配置字典 (后续填充)
modal_pair_tag = ''                           # 跨模态对 tag (如 "_vis-nir"), 用于文件命名
cmship_is_tri_band = False                    # 是否 Tri-band 变体 (小样本场景, 需冻结 backbone)
cmship_is_vais = False                        # 是否 VAIS 公开数据集变体
cmship_variant = None                         # 子变体标识 ('triband' / 'vais' / None)
# 当前实现仅支持 cmship (含 VAIS / Tri-band 子变体); 其他数据集直接抛错
if dataset != 'cmship':
    raise ValueError(f'Unsupported dataset: {dataset} (only cmship/VAIS/Tri-band supported)')
if dataset == 'cmship' and args.img_w == 144 and args.img_h == 384:
    # cmship 强制覆盖为 224x224 (与主干 ImageNet 预训练匹配, 也匹配 ViT-style token 网格)
    args.img_w = 224                          # 宽度 W=224
    args.img_h = 224                          # 高度 H=224
if dataset == 'cmship':
    data_path = resolve_image_root(args.cmship_root)              # 解析图像根目录 (适配多种目录布局)
    exp_root = os.path.join(args.cmship_root, 'exp')               # 实验划分目录 (train/val/test ID 列表)
    log_path = args.log_path + 'cmship_log/'                       # 子日志目录 (按数据集分组)
    pool_dim = 2048                                                # ResNet50 final feature dim = 嵌入维 D
    test_mode = None                                               # cmship 不使用全局 test_mode (按方向动态设置)
    modal_pair_tag = '_{}-{}'.format(args.modal_a.lower(), args.modal_b.lower())  # 跨模态对 tag, 用于 checkpoint 文件名
    # 识别数据集子变体: 根据根目录或图像目录的关键字判断
    root_base = os.path.basename(os.path.normpath(args.cmship_root)).lower()       # 规范化根目录名 (小写)
    data_base = os.path.basename(os.path.normpath(data_path)).lower()              # 规范化图像目录名 (小写)
    if 'tri-band' in root_base or 'triband' in root_base or 'tri-band' in data_base:
        # Tri-band 变体: 数据规模较小, 后续会冻结大部分 backbone (仅训练 BNNeck + classifier)
        cmship_is_tri_band = True
        cmship_variant = 'triband'
    elif 'vais' in root_base or 'vais' in data_base:
        # VAIS 变体: 公开海事可见光-红外舰船数据集 (按完整网络训练)
        cmship_is_vais = True
        cmship_variant = 'vais'
else:
    # 防御性分支 (前面已 raise, 此处兜底)
    raise ValueError(f'Unsupported dataset: {dataset}')

# ----------------------------------------------------------------------------
# 目录与日志后缀 (suffix) 构造
#   - suffix 拼接: 数据集 + 模态对 + 超参 + 种子, 用于唯一标识本次实验
#   - 对应权利要求中"可复现性"约束 (权 1 S7)
# ----------------------------------------------------------------------------
checkpoint_path = args.model_path             # checkpoint 保存目录

# 确保日志 / ckpt / 可视化目录存在 (不存在则创建)
if not os.path.isdir(log_path):
    os.makedirs(log_path)                     # 日志根目录
if not os.path.isdir(checkpoint_path):
    os.makedirs(checkpoint_path, exist_ok=True)  # ckpt 目录 (容忍并发创建)
if not os.path.isdir(args.vis_log_path):
    os.makedirs(args.vis_log_path)            # TensorBoard 根目录

# 构造本次实验的唯一标识 suffix (由数据集 + 模态对 + 关键超参 + seed 拼接)
dataset_label = dataset
if dataset == 'cmship' and cmship_variant:
    dataset_label = dataset + '_' + cmship_variant  # 加上 triband/vais 子类型
suffix = dataset_label + modal_pair_tag       # 形如 "cmship_vais_vis-nir"
# 追加: SACTR 算法标签 + 采样配置 + 学习率 + seed (唯一标识本次运行)
suffix = suffix + '_sactr_p{}_n{}_lr_{}_seed_{}'.format(args.num_pos, args.batch_size, args.lr, args.seed)
if args.baseline_mode != 'full':
    suffix = suffix + '_baseline-{}'.format(args.baseline_mode)  # baseline 消融实验追加 tag

if not args.optim == 'sgd':
    suffix = suffix + '_' + args.optim        # 非默认优化器追加 tag (adam 等)

if dataset == 'regdb':
    suffix = suffix + '_trial_{}'.format(args.trial)  # RegDB 兼容分支 (本工程不会进入)

sys.stdout = Logger(log_path + suffix + '_os.txt')  # 将 stdout 重定向到日志文件 (Tee 终端 + 文件)

# TensorBoard 可视化日志: 按 suffix 分目录, 避免多次实验互相覆盖
vis_log_dir = args.vis_log_path + suffix + '/'
if not os.path.isdir(vis_log_dir):
    os.makedirs(vis_log_dir)
writer = SummaryWriter(vis_log_dir)           # TensorBoardX 可视化 writer
print("==========\nArgs:{}\n==========".format(args))  # 打印完整配置到日志
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # 自动选择设备 (优先 GPU)
best_acc = 0           # 当前最优 Rank-1 (融合距离矩阵口径, 用于跟踪 best ckpt)
best_epoch = -1        # 当前最优 epoch (-1 表示尚未刷新, 防止引用未定义)
start_epoch = 0        # 起始 epoch (resume 时仍从 0 起算, 不复用 ckpt 的 epoch)
# 评测指标日志文件路径 (人类可读 plain-text, 与 TB 并存)
eval_log_path = os.path.join(log_path, suffix + '_metrics.log')
with open(eval_log_path, 'a') as flog:
    # 写入本次运行的时间戳与完整配置, 便于后期复盘
    flog.write('\n========== New Run ==========\n')
    flog.write('Time: {}\n'.format(time.strftime('%Y-%m-%d %H:%M:%S')))
    flog.write('Config: {}\n'.format(args))

def append_eval_log(text):
    """向评测日志文件追加一行文本.

    Args:
        text (str): 要追加的内容.
    Returns:
        None.
    """
    with open(eval_log_path, 'a') as flog:
        flog.write(text + '\n')

run_command = '{} {}'.format(sys.executable, ' '.join(sys.argv))  # 重建本次启动命令
print('Run command:', run_command)
append_eval_log('Run command: {}'.format(run_command))

print('==> Loading data..')
# ============================================================================
# 数据增广管线 (transforms) — 权 1 S1 数据准备
#   - normalize       : ImageNet 统计的 mean/std (与 ResNet50 预训练匹配)
#   - transform_sysu / regdb / llcm : 历史多数据集兼容分支 (本工程不会使用)
#   - transform_cmship: 海事 ReID 训练增广 (1.1x resize → 随机裁剪 → 翻转 →
#                       色彩抖动 → 归一化 → 随机擦除)
#   - transform_test  : 评测无随机增广, 仅 resize + 归一化
# ============================================================================
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# --- transform_sysu : SYSU-MM01 增广 (历史保留, 非权利要求范围) ---
transform_sysu = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Pad(10),
    transforms.RandomGrayscale(p=0.5),
    transforms.RandomCrop((args.img_h, args.img_w)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
    RandomErasing(probability = args.erasing_p, sl = 0.2, sh = 0.8, r1 = 0.3, mean=[0.485, 0.456, 0.406]),
])
# --- transform_regdb : RegDB 增广 (历史保留, 非权利要求范围) ---
transform_regdb = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Pad(10),
    transforms.RandomGrayscale(p=0.5),
    transforms.RandomCrop((args.img_h, args.img_w)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
    RandomErasing(probability = args.erasing_p, sl = 0.02, sh = 0.4, r1 = 0.3, mean=[0.485, 0.456, 0.406]),
])
# --- transform_llcm : LLCM 增广 (历史保留, 非权利要求范围) ---
transform_llcm = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Pad(10),
    transforms.RandomGrayscale(p=0.5),
    transforms.RandomCrop((args.img_h, args.img_w)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
    RandomErasing(probability = args.erasing_p, sl = 0.02, sh = 0.4, r1 = 0.3, mean=[0.485, 0.456, 0.406]),
])
# --- transform_cmship : 海事 ReID 主增广 (权 1 S1) ---
#   1) 1.1x resize + RandomCrop = 轻度随机平移
#   2) 水平翻转 + 轻度色彩抖动 提升光照鲁棒性
#   3) 随机擦除模拟舰船目标的局部遮挡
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
# --- transform_test : 评测阶段确定性 transform (权 1 S7) ---
transform_test = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((args.img_h, args.img_w)),
    transforms.ToTensor(),
    normalize,
])

end = time.time()
if dataset != 'cmship':
    raise ValueError(f'Only cmship supported, got {dataset}')
# ----------------------------------------------------------------------------
# CMShipReID 训练 / 验证 / 测试 ID 划分 (权 1 S1)
#   - 默认: 使用 exp/ 目录下预定义的固定划分 (train.txt / val.txt / test.txt)
#   - 可选: --cmship-random-split on 时按 seed 重新随机抽取相同大小的划分
#   - train_ids_all = train ∪ val, 用于训练; test_ids 用于评测
# ----------------------------------------------------------------------------
if args.cmship_random_split == 'on':
    # ---- 随机划分分支: 仅打乱 ID 归属, 各子集大小保持与默认划分一致 ----
    available_ids = read_id_file(exp_root, 'available')             # 可用 ID 全集
    default_train_ids = read_id_file(exp_root, 'train')             # 默认训练 ID 列表 (仅用于读取大小)
    default_val_ids = read_id_file(exp_root, 'val')                 # 默认验证 ID 列表
    default_test_ids = read_id_file(exp_root, 'test')               # 默认测试 ID 列表
    # 保持各子集大小与默认划分一致, 仅打乱 ID 归属
    n_train = len(default_train_ids)                                # 训练集 ID 数
    n_val = len(default_val_ids)                                    # 验证集 ID 数
    n_test = len(default_test_ids)                                  # 测试集 ID 数
    all_ids = sorted(available_ids)                                 # 全集排序 (保证 perm 可复现)
    if n_train + n_val + n_test > len(all_ids):
        # 防御: 子集总和超过可用 ID 数 (异常划分文件)
        raise ValueError('Requested random split sizes exceed available IDs.')
    rng = np.random.RandomState(args.seed)  # seed 控制随机划分的可复现性
    perm = rng.permutation(len(all_ids))    # 随机排列索引
    train_ids = [all_ids[i] for i in perm[:n_train]]                # 前 n_train 个 → train
    val_ids = [all_ids[i] for i in perm[n_train:n_train + n_val]]   # 中间 n_val 个 → val
    test_ids = [all_ids[i] for i in perm[n_train + n_val:n_train + n_val + n_test]]  # 末 n_test 个 → test
    print('Using RANDOM cmship ID split (seed={}): #train={} #val={} #test={}'
          .format(args.seed, len(train_ids), len(val_ids), len(test_ids)))
else:
    # ---- 默认分支: 使用 exp/ 中预定义的固定划分 (论文报点口径) ----
    train_ids = read_id_file(exp_root, 'train')                     # 训练集 ID
    val_ids = read_id_file(exp_root, 'val')                         # 验证集 ID
    test_ids = read_id_file(exp_root, 'test')                       # 测试集 ID
train_ids_all = sorted(set(train_ids + val_ids))  # train ∪ val 作为最终训练集 ID (经典做法, val 已并入 train)
# 解析模态字符串 ('vis'/'nir'/...) → 标准化 modality 标识 (用于路径解析)
modal_a = resolve_modality(args.modal_a)      # 模态 A 标准化标识 (默认 vis)
modal_b = resolve_modality(args.modal_b)      # 模态 B 标准化标识 (默认 nir)
# 构造跨模态训练集对象 (含 modal_a 与 modal_b 两路样本与同步标签)
trainset = CMShipData(data_path, modal_a, modal_b, train_ids_all, transform=transform_cmship)
# 计算各身份在两模态的样本索引, 用于身份采样器 IdentitySampler (权 1 S2 跨模态对采样)
# color_pos[i]   : 第 i 个身份在 modal_a 中所有样本的索引列表
# thermal_pos[i] : 第 i 个身份在 modal_b 中所有样本的索引列表
color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)
# CMShip 评测配置字典: 评测方向 + shot 设置, 在 test_cmship() 中消费
cmship_config = {
    'image_root': data_path,                                              # 图像根目录
    'test_ids': test_ids,                                                  # 测试集 ID 列表
    'modal_a': modal_a,                                                    # 模态 A 标识
    'modal_b': modal_b,                                                    # 模态 B 标识
    'directions': parse_direction_tokens(args.eval_directions, modal_a, modal_b),  # 评测方向列表
    'shots': parse_shot_list(args.shot_list),                              # 评测 shot 配置 (1/3/5/10/multi)
}
# branch_flags 映射: 模态 → 评测时传给 net 的 modal flag (1=A 支, 2=B 支)
cmship_config['branch_flags'] = {modal_a: 1, modal_b: 2}

# 评测时 gallery / query DataLoader 在 test_cmship() 中按方向动态创建; 此处占位
gall_loader = None                            # gallery DataLoader 占位
query_loader = None                           # query DataLoader 占位
nquery = 0                                    # query 样本数 占位
ngall = 0                                     # gallery 样本数 占位

# 训练集类别数 (身份数) = 不重复的可见光标签数; 用于初始化 classifier 输出维
n_class = len(np.unique(trainset.train_color_label))

print('Dataset {} statistics:'.format(dataset))
print('  ------------------------------')
print('  subset   | # ids | # images')
print('  ------------------------------')
print('  visible  | {:5d} | {:8d}'.format(n_class, len(trainset.train_color_label)))
print('  thermal  | {:5d} | {:8d}'.format(n_class, len(trainset.train_thermal_label)))
print('  ------------------------------')
print('  query    | {:5d} | {:8d}'.format(len(cmship_config['test_ids']), 0))
print('  gallery  | {:5d} | {:8d}'.format(len(cmship_config['test_ids']), 0))
print('  ------------------------------')
print('Data Loading Time:\t {:.3f}'.format(time.time() - end))

print('==> Building model..')
# ============================================================================
# 模型配置字典 — 传入 embed_net 构造 SACTR 网络 (权 1 S3 / 权 2-9)
#   - xra_cfg   : XReconAlign 自/跨重建模块配置 (权 4, ℒ_xra)
#   - ctm_cfg   : CrossTokenMixer 跨模态令牌混合 + 局部性正则 (权 3, ℒ_loc)
#   - shift_cfg : ShiftExpand/SEM 语义偏移扩展 + 中心对齐 (权 6/7, ℒ_shift)
#   - dex_cfg   : DualExpertKD 双专家蒸馏 (工程辅助, 非权利要求范围)
# ============================================================================
xra_cfg = {
    'lambda_sr': args.lambda_xra_sr,       # 自重建损失权重
    'lambda_cr': args.lambda_xra_cr,       # 跨重建损失权重
    'beta': args.xra_beta,                  # 跨重建余弦间隔权重 β
}
ctm_cfg = {
    'lambda_attn': args.ctm_lambda,         # 残差强度 λ_ctm (权 3)
    'lambda_corr': args.lambda_ctm_corr,    # 局部性正则权重 (ℒ_loc)
    'corr_radius': args.ctm_corr_radius,    # 局部 token 半径 r
    'attn_dim': None if args.ctm_dim == 0 else args.ctm_dim,  # 注意力隐藏维 (None=与通道一致)
    'use_ctq': args.use_ctq,                # 是否启用跨模态 Query
    'alpha_mix': args.alpha_mix,            # 输出与原特征图融合系数 α
    'delta_embed': args.ctm_delta,          # CTM 池化特征对 BNNeck 嵌入的融合权重 δ
}
shift_cfg = {
    'k_shifts': 0 if not args.shift_enable else 2,  # K=2 个语义偏移方向 (权 6)
    'gamma_align': args.lambda_shift_align,         # γ_shift 中心对齐损失权重 (权 7)
    'center_momentum': args.shift_center_m,         # 中心 EMA 动量 m
    'enable': args.shift_enable,
}
dex_cfg = {
    'lambda_cross': args.lambda_dex_cross,  # DualExpertKD 跨预测损失权重 (默认 0)
    'lambda_kl': args.lambda_dex_kl,        # DualExpertKD KL 一致性权重 (默认 0)
}
# 构造完整 SACTR 网络: ResNet50 主干 + 子空间投影 + CTM + Shift + XRA + 分类器
net = embed_net(n_class, dataset, arch=args.arch, xra_cfg=xra_cfg, ctm_cfg=ctm_cfg, shift_cfg=shift_cfg, dex_cfg=dex_cfg)
net.to(device)                              # 移动到 GPU/CPU
cudnn.benchmark = True                      # 启用 cuDNN auto-tuner, 加速固定尺寸卷积

# ----------------------------------------------------------------------------
# Tri-band 数据集小样本场景: 冻结大部分 backbone, 仅训练 bottleneck + classifier
#   - 工程经验: 小数据集全网更新易过拟合, 故仅微调 BNNeck 与分类头
#   - 非权利要求范围 (工程辅助)
# ----------------------------------------------------------------------------
if dataset == 'cmship' and cmship_is_tri_band:
    frozen = 0
    total_params = 0
    for name, param in net.named_parameters():
        total_params += 1
        if name.startswith('bottleneck.') or name.startswith('classifier.'):
            param.requires_grad = True   # 只放开 BNNeck + 分类器
        else:
            param.requires_grad = False  # 其它参数冻结
            frozen += 1
    print('Tri-band mode: froze {} of {} parameters; training bottleneck/classifier only.'
          .format(frozen, total_params))
else:
    print('Training all network parameters (no backbone freezing).')

# ----------------------------------------------------------------------------
# 断点续训 (Resume) — 加载已有 checkpoint
#   - 跳过分类器 / 专家头 / ShiftExpand 中心等类数相关参数, 防止形状不匹配
#   - strict=False 容忍新结构的额外参数 (即 missing keys)
# ----------------------------------------------------------------------------
if len(args.resume) > 0:
    # 支持绝对路径与相对 checkpoint_path 的两种 resume 形式
    model_path = args.resume if os.path.isabs(args.resume) else os.path.join(checkpoint_path, args.resume)
    if os.path.isfile(model_path):
        print('==> loading checkpoint {}'.format(model_path))
        checkpoint = torch.load(model_path)          # 反序列化为 dict
        start_epoch = 0  # 强制从 0 起算 (历史决定, 不复用 ckpt 中的 epoch 字段)
        state_dict = checkpoint['net']               # 已保存的网络参数
        current_state = net.state_dict()             # 当前网络参数 (用于形状对照)
        filtered_state = {}                          # 过滤后保留加载的参数
        skipped = []                                 # 因不匹配而跳过的 key 列表
        for k, v in state_dict.items():
            # 跳过类数相关的不兼容参数: 分类器 / 双专家头 / ShiftExpand 中心
            #   - n_class 在不同数据集划分下可能不同
            if k.startswith('classifier.') or k.startswith('expert_heads.') \
               or k.startswith('shift_block.centers') or k.startswith('shift_block.center_counts'):
                skipped.append(k)
                continue
            # 跳过形状不一致的参数 (例如 BNNeck 维度变化、shift_block 注册的 buffer)
            if k not in current_state or current_state[k].shape != v.shape:
                skipped.append(k)
                continue
            filtered_state[k] = v                    # 保留可安全加载的参数
        # strict=False 容忍新结构的额外参数 (missing keys 即新引入层, 保留随机初始化)
        missing, unexpected = net.load_state_dict(filtered_state, strict=False)
        if missing:
            print('   [resume] Missing keys (expected for new heads):', missing)
        if unexpected:
            print('   [resume] Unexpected keys (ignored):', unexpected)
        if skipped:
            print('   [resume] Skipped incompatible keys:', skipped)
        print('==> loaded checkpoint {} (epoch {})'
              .format(model_path, checkpoint.get('epoch', 'N/A')))
    else:
        # 路径不存在: 仅打印, 不抛错 (允许首次训练时传入空字符串以外的非法路径)
        print('==> no checkpoint found at {}'.format(model_path))

# ----------------------------------------------------------------------------
# 损失函数定义 (对应专利权 9 总损失各项)
#   - criterion_id  : 交叉熵, 对应 ℒ_id 与 λ_aux·ℒ_id-aux (权 5/9)
#   - criterion_tri : Batch-hard Triplet, 对应 ℒ_tri (权 9)
#   - criterion_cpm : Grassmann 流形 + SES 子空间总损失, 对应 ℒ_sub (权 1 S6/8)
# ----------------------------------------------------------------------------
criterion_id = nn.CrossEntropyLoss()                              # 主 ID 分类损失 (ℒ_id 与 ℒ_id-aux 共用)

loader_batch = args.batch_size * args.num_pos                     # 每 batch 总样本数 = P * K (每模态)
criterion_tri = OriTripletLoss(batch_size=loader_batch, margin=args.margin)  # Triplet margin = args.margin (默认 0.3)
criterion_cpm = SubspacePairLoss(margin=0.2)                      # 子空间分离 margin = 0.2 (权 8 默认)

# 将损失模块移动到 device (主要是 SubspacePairLoss 中含可学习 anchor / buffer)
criterion_id.to(device)
criterion_tri.to(device)
criterion_cpm.to(device)

# ----------------------------------------------------------------------------
# 优化器构造 (权 1 S7 训练超参)
#   - SGD : backbone 用 0.1*lr, bottleneck/classifier 用 lr, momentum=0.9 + Nesterov
#   - Adam: 仅训练 requires_grad=True 的参数 (与 Tri-band 冻结策略协同)
# ----------------------------------------------------------------------------
optim_name = args.optim.lower()               # 规范化优化器名称 (小写)
if optim_name == 'sgd':
    # 分组学习率: 主干 / BNNeck / 分类器 三组, 主干用 0.1x lr (经典 ReID 实践)
    # 步骤 1: 收集 BNNeck + classifier 的参数 id 作为 ignored 集合
    ignored_params =   list(map(id, net.bottleneck.parameters())) \
                     + list(map(id, net.classifier.parameters()))
    # 步骤 2: 剩余参数即 backbone 主干 (用 0.1*lr 微调)
    base_params = filter(lambda p: id(p) not in ignored_params, net.parameters())
    # 步骤 3: 构造三参数组 SGD (momentum=0.9 + Nesterov 加速)
    optimizer = optim.SGD([
        {'params': base_params, 'lr': 0.1 * args.lr},                 # backbone: 0.1x lr
        {'params': net.bottleneck.parameters(), 'lr': args.lr},        # BNNeck: 1.0x lr
        {'params': net.classifier.parameters(), 'lr': args.lr}],       # classifier: 1.0x lr
        weight_decay=args.weight_decay, momentum=0.9, nesterov=True)
elif optim_name == 'adam':
    # 仅训练未冻结参数 (与 Tri-band 冻结策略协同, 避免向 frozen 参数发送梯度)
    params_to_optimize = [p for p in net.parameters() if p.requires_grad]
    optimizer = optim.Adam(params_to_optimize,
                           lr=args.lr,                                  # 全网统一 lr
                           betas=(args.adam_beta1, args.adam_beta2),    # Adam 矩衰减系数 (β1, β2)
                           weight_decay=args.weight_decay)              # L2 正则
else:
    # 未实现的优化器类型直接抛错
    raise ValueError('Unsupported optimizer: {}'.format(args.optim))

def adjust_learning_rate(optimizer, epoch):
    """分段学习率调度 (含 warmup 与多级衰减).

    调度策略:
        - epoch ∈ [0, 10)  : 线性 warmup, lr = target * (epoch+1)/10
        - epoch ∈ [10, 20) : lr = target
        - epoch ∈ [20, 60) : lr = target * 0.1
        - epoch ∈ [60, 120): lr = target * 0.01
        - epoch ≥ 120     : lr = target * 0.001

    Args:
        optimizer (torch.optim.Optimizer): 待调整学习率的优化器.
        epoch (int): 当前 epoch (0-based).

    Returns:
        float: 当前 epoch 实际使用的基准学习率 lr.

    与专利对应关系:
        权 1 S7 训练超参 (工程实现细节, 总损失公式未指定调度形式).
    """
    target_lr = args.lr
    if epoch < 10:
        lr = target_lr * float(epoch + 1) / 10.0    # 线性 warmup
    elif epoch < 20:
        lr = target_lr                               # 保持基准学习率
    elif epoch < 60:
        lr = target_lr * 0.1                         # 第一次衰减 (x0.1)
    elif epoch < 120:
        lr = target_lr * 0.01                        # 第二次衰减 (x0.01)
    else:
        lr = target_lr * 0.001                       # 第三次衰减 (x0.001)
    # SGD 多组优化器时, 第一组 (backbone) 维持 0.1x 比例
    for idx, param_group in enumerate(optimizer.param_groups):
        if optim_name == 'sgd' and idx == 0 and len(optimizer.param_groups) > 1:
            param_group['lr'] = 0.1 * lr
        else:
            param_group['lr'] = lr
    return lr

def train(epoch):
    """单 epoch 训练循环, 装配并反传专利权 9 总损失.

    完整流程:
        1) 调整学习率, 初始化各损失 meter.
        2) 遍历 trainloader 的每个 batch (跨模态对样本).
        3) 前向 net(input1, input2, labels_base), 得到:
             - feat_base       : 主分支 BNNeck 后嵌入 [2B, D]
             - feat_cpm        : 多分支拼接 [(K+1)*2B, D] (用于 ℒ_sub)
             - out1            : 主分类 logits [2B, n_class]
             - loss_ort_val    : 位移方向正交损失 (权 7)
             - xra_losses      : dict, 含 ℒ_xra / ℒ_loc / ℒ_shift
             - expert_logits   : DualExpertKD 三路 logits (工程辅助)
             - ctm_feat_proj   : CTM 池化投影特征 (可选)
             - aux_logits      : 辅助 ID 分支 logits (用于 λ_aux·ℒ_id-aux)
        4) 计算并累加专利权 9 各项损失 → 反传 → 优化器步进.
        5) 写 TensorBoard 标量并刷新 meter.

    Args:
        epoch (int): 当前 epoch.

    Returns:
        None. 副作用为更新 net 参数与日志.

    与专利对应关系:
        权 9 总损失 ℒ_total = ℒ_id + λ_aux·ℒ_id-aux + ℒ_tri
                           + λ_1·ℒ_sub + λ_2·ℒ_ort
                           + ℒ_xra + ℒ_loc + ℒ_shift.
    """
    current_lr = adjust_learning_rate(optimizer, epoch)   # 调整 lr 并返回当前 epoch 的基准 lr
    # ----- 损失 / 计时 meter (滑动平均, AverageMeter 用 count 加权) -----
    train_loss = AverageMeter()      # 总损失 ℒ_total
    id_loss = AverageMeter()         # ℒ_id + λ_aux·ℒ_id-aux (汇总记录)
    tri_loss = AverageMeter()        # ℒ_tri (Triplet)
    cpm_loss = AverageMeter()        # λ_1·ℒ_sub (身份子空间总损失)
    ort_loss = AverageMeter()        # λ_2·ℒ_ort (位移方向正交)
    xra_loss_meter = AverageMeter()  # ℒ_xra (自/跨重建)
    ctm_loss_meter = AverageMeter()  # ℒ_loc (局部性正则)
    align_loss_meter = AverageMeter()# ℒ_shift (中心对齐)
    dex_loss_meter = AverageMeter()  # 工程辅助 DualExpertKD (默认 0)
    data_time = AverageMeter()       # 单 batch 数据加载耗时
    batch_time = AverageMeter()      # 单 batch 总耗时 (含前向 + 反传)
    correct = 0                       # 累计正确预测数 (当前未使用)
    total = 0                         # 累计样本数

    # 切换到训练模式 (启用 dropout / BN running stats 更新)
    net.train()
    end = time.time()                 # 计时锚点 (用于 data_time)

    for batch_idx, (input1, input2, label1, label2) in enumerate(trainloader):
        # ----- 标签拼接 (历史变量, 保留兼容) -----
        # labs   长度 4B (legacy, 部分扩展支路使用)
        # labels 长度 6B (legacy, 部分扩展支路使用)
        labs = torch.cat((label1, label2, label1, label2), 0)
        labels = torch.cat((label1, label2, label1, label2, label1, label2), 0)

        # 输入张量送 GPU; input1 形状 [B, C, H, W] (modal_a), input2 同 (modal_b)
        input1 = Variable(input1.cuda())
        input2 = Variable(input2.cuda())

        labs = Variable(labs.cuda())
        labels = Variable(labels.cuda())

        # base 标签 [2B] (modal_a 拼 modal_b), 用于主 ID / Triplet / 子空间损失
        labels_base = torch.cat((label1, label2), 0).cuda()

        # 模态标记 [2B]: 0=VIS (modal_a), 1=IR (modal_b), 用于子空间损失模态分组
        modal_vis = torch.zeros_like(label1)
        modal_ir = torch.ones_like(label2)
        modalities_base = torch.cat((modal_vis, modal_ir), 0).cuda()

        data_time.update(time.time() - end)

        # ========================================================
        # 前向传播: SACTR 完整网络 (权 1 S3 / 权 2-9)
        #   - 兼容三种输出长度 (6 / 7 / 8), 历史版本演进保留
        #   - 长度 8 = 当前完整版本 (含 aux_logits 用于 λ_aux·ℒ_id-aux)
        # ========================================================
        outputs = net(input1, input2, labels_base=labels_base)
        if len(outputs) == 6:
            # 旧版本: 无 CTM 投影特征 与 辅助 ID logits
            feat_base, feat_cpm, out1, loss_ort_val, xra_losses, expert_logits = outputs
            ctm_feat_proj = None
            aux_logits = None
        elif len(outputs) == 7:
            # 中间版本: 仅含 CTM 投影特征
            feat_base, feat_cpm, out1, loss_ort_val, xra_losses, expert_logits, ctm_feat_proj = outputs
            aux_logits = None
        else:
            # 当前完整版本 (len==8)
            feat_base, feat_cpm, out1, loss_ort_val, xra_losses, expert_logits, ctm_feat_proj, aux_logits = outputs

        # ----- 拆分 ShiftExpand 多分支特征 (权 6) -----
        # feat_cpm: [(1+K)*2B, D], 按 0 维分块得到 M = 1 + K 个 chunk
        #   - chunks[0] = e^(0): base 分支嵌入 (无位移)
        #   - chunks[1..K] = e^(1)..e^(K): K 个语义偏移扩展分支嵌入
        num_chunks = feat_cpm.size(0) // labels_base.size(0)  # M = 1 + K
        chunks = torch.chunk(feat_cpm, num_chunks, 0)
        base_chunk = chunks[0]                                # [2B, D]
        exp_chunks = list(chunks[1:]) if len(chunks) > 1 else []

        # 计算扩展分支均值嵌入 (用于 ID/Triplet 的融合输入)
        if len(exp_chunks) == 0:
            # ShiftExpand 关闭时退化为 feat_base
            feat_exp_mean = feat_base
            exp_chunks = [feat_base]
        else:
            # 沿分支维堆叠后取均值 → [2B, D]
            feat_exp_mean = torch.stack(exp_chunks, dim=0).mean(0)

        # 主分支与扩展分支均值的平均融合 (用于 Triplet 默认输入)
        feat_fused = 0.5 * (feat_base + feat_exp_mean)        # [2B, D]

        # ----- Triplet 输入特征构造 (权 9 ℒ_tri 嵌入空间数据增广) -----
        # feat_exp_stack: [2B, K, D], 每个样本有 K 个扩展嵌入
        feat_exp_stack = torch.stack(exp_chunks, dim=0).permute(1, 0, 2)
        if args.shift_triplet_mode == 'random':
            # random 模式: 每个样本随机抽取 1 个扩展分支作为 Triplet 输入 (默认)
            rand_idx = torch.randint(
                0, feat_exp_stack.size(1),
                (feat_base.size(0), 1, 1),
                device=feat_base.device
            )
            # gather 后 squeeze, 得到 [2B, D]
            feat_triplet = feat_exp_stack.gather(
                dim=1,
                index=rand_idx.expand(-1, 1, feat_base.size(1))
            ).squeeze(1)
        else:
            # fused 模式: 直接使用 0.5*(base + mean(exp)) 作为 Triplet 输入
            feat_triplet = feat_fused

        # ===== ID 分类损失 ℒ_id (主支) - 专利权 5/9 =====
        # 主支: 对 BNNeck(e_id) 经分类器输出的 logits 做交叉熵
        loss_id_main = criterion_id(out1, labels_base)
        # ===== 辅助 ID 损失 λ_aux·ℒ_id-aux (独立项) - 专利权 9 =====
        # 在某一被随机采样的扩展分支上额外计算 ℒ_id-aux;
        # 与主 ℒ_id 分离以避免 id_weight 联动缩放 (与权 9 公式默认权重 1 一致).
        if aux_logits is not None and args.lambda_id_aux > 0:
            loss_id_aux = args.lambda_id_aux * criterion_id(aux_logits, labels_base)
        else:
            loss_id_aux = torch.zeros((), device=feat_base.device)
        # 兼容下方 id_loss meter 显示与历史日志格式
        loss_id = loss_id_main + loss_id_aux

        # ===== Triplet 损失 ℒ_tri (batch-hard) - 专利权 9 =====
        loss_tri = criterion_tri(feat_triplet, labels_base)

        # ===== 身份子空间总损失 ℒ_sub (Grassmann 流形 + SES) - 专利权 1 S6 / 权 8 =====
        # 含 ℒ_sub-ort (基稳定项) + ℒ_sub-align (跨模态对齐) + ℒ_sub-sep (分离项), 总计 λ_1·ℒ_sub
        num_branches = num_chunks  # M = 1 + K (1 个 base + K 个邻域分支)
        labels_cpm = labels_base.repeat(num_branches).cuda()
        modalities_cpm = modalities_base.repeat(num_branches).cuda()
        loss_cpm = criterion_cpm(
            feat_cpm,          # [M*N, D] 多分支特征 (含 e^(0), e^(1), …, e^(K))
            labels_cpm,        # [M*N]    身份标签
            modalities_cpm,    # [M*N]    模态标记 (0=VIS, 1=IR)
            num_branches       # M = 1 + K
        ) * args.lambda_1     # λ_1 = 身份子空间总损失加权系数

        # ===== 位移方向正交损失 λ_2·ℒ_ort - 专利权 7 =====
        # 已在 embed_net.forward 中由 Gram 矩阵非对角元计算得到
        loss_ort = loss_ort_val * args.lambda_2

        # ----- 从 xra_losses 字典中提取专利权 9 中其余三项损失 -----
        zero = torch.zeros(1, device=feat_base.device)
        # ℒ_xra 自/跨重建总损失 — 专利权 4 (内部别名 cra)
        loss_xra = xra_losses.get('loss_cra', zero) if xra_losses is not None else zero
        # ℒ_loc 局部性正则损失 — 专利权 3 (内部别名 dcti_corr)
        loss_ctm = xra_losses.get('loss_dcti_corr', zero) if xra_losses is not None else zero
        # ℒ_shift 中心对齐损失 — 专利权 7 (内部别名 align)
        loss_align = xra_losses.get('loss_align', zero) if xra_losses is not None else zero
        loss_dex = zero                           # 工程辅助默认 0
        loss_ctm_tri = zero                       # 工程辅助 (强制 0)
        loss_ctm_id = zero                        # 工程辅助 (强制 0)

        if ctm_feat_proj is not None:
            # 对 NaN 做防护; CTM 投影特征当前不参与额外判别损失, 仅用于内部对齐
            ctm_feat_proj = torch.nan_to_num(ctm_feat_proj)
            loss_ctm_tri = zero
            loss_ctm_id = zero

        # ========================================================
        # DualExpertKD 蒸馏一致性 (工程辅助, 默认 lambda=0 关闭)
        #   - 用基分类器 logits (teacher) 蒸馏两专家头 (logits_v / logits_r)
        #   - 置信度门控: 仅 teacher 置信度 ≥ dex_conf_thresh 的样本参与
        #   - 不在专利权 9 公式内, 启用需显式设置 --lambda_dex_cross > 0
        # ========================================================
        if expert_logits is not None and args.lambda_dex_cross > 0 and epoch >= args.dex_start:
            logits_v, logits_r, logits_c = expert_logits  # 专家头 logits (visible / reflective / common)
            Bv = label1.size(0)
            # teacher: 主分类器输出 (detach 切断梯度回流, 防止 student 反作用)
            teacher_v = out1[:Bv].detach()
            teacher_r = out1[Bv:].detach()
            temp = args.dex_temp                          # 蒸馏温度 T
            # KL(student || teacher) 逐样本计算, 后续按门控 mask 求加权均值
            kl_v = F.kl_div(F.log_softmax(logits_v / temp, dim=1),
                            F.softmax(teacher_v / temp, dim=1),
                            reduction='none').sum(dim=1)
            kl_r = F.kl_div(F.log_softmax(logits_r / temp, dim=1),
                            F.softmax(teacher_r / temp, dim=1),
                            reduction='none').sum(dim=1)
            # teacher 最大概率作为置信度, 低于阈值的样本不参与蒸馏
            conf_v = F.softmax(teacher_v, dim=1).max(dim=1)[0].detach()
            conf_r = F.softmax(teacher_r, dim=1).max(dim=1)[0].detach()
            mask_v = (conf_v >= getattr(args, 'dex_conf_thresh', 0.6)).float()
            mask_r = (conf_r >= getattr(args, 'dex_conf_thresh', 0.6)).float()
            mask_both = (mask_v * mask_r)                 # 两模态均高置信度的样本
            if mask_v.sum() > 0:
                kl_v = (kl_v * mask_v).sum() / mask_v.sum()
            else:
                kl_v = zero
            if mask_r.sum() > 0:
                kl_r = (kl_r * mask_r).sum() / mask_r.sum()
            else:
                kl_r = zero
            # 两专家分布的一致性约束 (MSE)
            student_v = F.softmax(logits_v / temp, dim=1)
            student_r = F.softmax(logits_r / temp, dim=1)
            mse_per = F.mse_loss(student_v, student_r, reduction='none').mean(dim=1)
            if mask_both.sum() > 0:
                mse_expert = (mse_per * mask_both).sum() / mask_both.sum()
            else:
                mse_expert = zero
            # 总 DEX 损失 = 蒸馏 KL + 专家一致性 MSE
            loss_dex = args.lambda_dex_cross * (kl_v + kl_r) + args.lambda_dex_kl * mse_expert

        # ----- 小数据集 Tri-band: 降低主 ℒ_id 权重 (不联动 λ_aux) -----
        if dataset == 'cmship' and cmship_is_tri_band:
            id_weight = 0.3      # Tri-band 数据少, 降低 ID 主项防过拟合
        else:
            id_weight = 1.0      # 默认权重 (与权 9 公式 ℒ_id 系数 1 一致)

        # ============================================================
        # 总损失装配 — 严格对应专利权 9 公式:
        #   ℒ_total = ℒ_id + λ_aux·ℒ_id-aux + ℒ_tri
        #           + λ_1·ℒ_sub + λ_2·ℒ_ort
        #           + ℒ_xra + ℒ_loc + ℒ_shift
        # 其中 ℒ_xra、ℒ_loc、ℒ_shift 默认加权系数为 1, 公式中未显式标出加权
        # 系数的损失项以默认权重 1 参与加权.
        # 注: id_weight 仅作用于 ℒ_id 主项, λ_aux·ℒ_id-aux 不联动缩放,
        #     与专利 v17 权 9 中"辅助 ID 损失独立加权"的描述严格一致.
        # loss_dex / loss_ctm_tri / loss_ctm_id 为工程辅助, 不在权利要求范围内
        # (默认 0, 用户需显式启用).
        # ============================================================
        loss = (id_weight * loss_id_main  # ℒ_id (id_weight 仅作用于主 ID)
                + loss_id_aux             # λ_aux·ℒ_id-aux (独立, 不被 id_weight 缩放)
                + loss_tri                # ℒ_tri (Triplet)
                + loss_cpm                # λ_1·ℒ_sub (身份子空间总损失)
                + loss_ort                # λ_2·ℒ_ort (位移方向正交损失)
                + loss_xra                # ℒ_xra (自/跨重建)
                + loss_ctm                # ℒ_loc (局部性正则)
                + loss_align              # ℒ_shift (中心对齐)
                + loss_dex                # 工程辅助: DualExpertKD 蒸馏 (默认 0)
                + loss_ctm_tri            # 工程辅助 (强制 0)
                + loss_ctm_id)            # 工程辅助 (强制 0)

        # 标准 PyTorch 训练步: 清梯度 → 反传 → 优化器步进
        optimizer.zero_grad()                        # 清空累积梯度 (默认不会自动清零)
        loss.backward()                              # 反向传播, 计算各参数梯度
        # 注: 此处未做 gradient clipping; 若出现梯度爆炸可在此插入 nn.utils.clip_grad_norm_
        optimizer.step()                             # 应用梯度更新

        # ----- 更新各损失 meter (按本 batch 样本数 2B 加权) -----
        train_loss.update(loss.item(), 2 * input1.size(0))                # 总损失
        id_loss.update(loss_id.item(), 2 * input1.size(0))                # ℒ_id 主项 + λ_aux·ℒ_id-aux
        tri_loss.update(loss_tri.item(), 2 * input1.size(0))              # ℒ_tri
        cpm_loss.update(loss_cpm.item(), 2 * input1.size(0))              # λ_1·ℒ_sub
        ort_loss.update(loss_ort.item(), 2 * input1.size(0))              # λ_2·ℒ_ort
        xra_loss_meter.update(loss_xra.item(), 2 * input1.size(0))        # ℒ_xra
        ctm_loss_meter.update(loss_ctm.item(), 2 * input1.size(0))        # ℒ_loc
        align_loss_meter.update(loss_align.item(), 2 * input1.size(0))    # ℒ_shift
        dex_loss_meter.update(loss_dex.item(), 2 * input1.size(0))        # DualExpertKD
        total += labels.size(0)                                            # 累计样本数

        # 计时 + 周期性打印
        batch_time.update(time.time() - end)                               # 单 batch 耗时
        end = time.time()                                                  # 推进计时锚点
        if batch_idx % 50 == 0:
            # 每 50 个 batch 打印一次进度 (避免日志爆炸)
            print('Epoch: [{}][{}/{}] Loss:{train_loss.val:.3f}'.format(
                epoch, batch_idx, len(trainloader), train_loss=train_loss))

    # ----- TensorBoard 标量写入 (每 epoch) -----
    # 对应专利权 9 总损失的各项分量, 便于可视化训练动态
    writer.add_scalar('total_loss', train_loss.avg, epoch)        # ℒ_total
    writer.add_scalar('id_loss', id_loss.avg, epoch)              # ℒ_id (+ ℒ_id-aux)
    writer.add_scalar('tri_loss', tri_loss.avg, epoch)            # ℒ_tri
    writer.add_scalar('cpm_loss', cpm_loss.avg, epoch)            # λ_1·ℒ_sub
    writer.add_scalar('ort_loss', ort_loss.avg, epoch)            # λ_2·ℒ_ort
    writer.add_scalar('xra_loss', xra_loss_meter.avg, epoch)      # ℒ_xra
    writer.add_scalar('ctm_loss', ctm_loss_meter.avg, epoch)      # ℒ_loc
    writer.add_scalar('align_loss', align_loss_meter.avg, epoch)  # ℒ_shift
    writer.add_scalar('dex_loss', dex_loss_meter.avg, epoch)      # DualExpertKD (工程辅助)
    writer.add_scalar('lr', current_lr, epoch)                    # 当前 lr

def test(epoch):
    """单 epoch 评测入口 (按数据集分派).

    Args:
        epoch (int): 当前 epoch.
    Returns:
        tuple: 9-元组 (cmc1, mAP1, mINP1, cmc2, mAP2, mINP2, cmc7, mAP7, mINP7)
        其中 *_1 *_2 为单分支结果, *_7 为多分支距离矩阵融合后的最终指标.

    与专利对应关系:
        权 1 S7 评测协议; CMShip 分支转 test_cmship() 完成方向感知评测.
    """
    if dataset == 'cmship':
        # CMShip 分支转 test_cmship() 完成方向感知评测 (主路径)
        return test_cmship(epoch)

    # ----- 非 cmship 路径 (历史保留, 本工程不进入) -----
    net.eval()                                   # 切换为评测模式 (关闭 dropout / BN 用 running stats)
    print('Extracting Gallery Feature...')
    start = time.time()                          # gallery 特征提取计时锚点
    ptr = 0                                       # 写入指针 (沿 ngall 维度递增)
    # 6 路 gallery 特征矩阵 (每路对应一个分支或注意力变体)
    gall_feat1 = np.zeros((ngall, pool_dim))     # 第 1 路: 主分支 BNNeck 前
    gall_feat2 = np.zeros((ngall, pool_dim))     # 第 2 路: 主分支 BNNeck 后
    gall_feat3 = np.zeros((ngall, pool_dim))     # 第 3 路: 扩展分支 1 BNNeck 前
    gall_feat4 = np.zeros((ngall, pool_dim))     # 第 4 路: 扩展分支 1 BNNeck 后
    gall_feat5 = np.zeros((ngall, pool_dim))     # 第 5 路: 扩展分支 2 BNNeck 前
    gall_feat6 = np.zeros((ngall, pool_dim))     # 第 6 路: 扩展分支 2 BNNeck 后
    with torch.no_grad():
        for batch_idx, (input, label) in enumerate(gall_loader):
            batch_num = input.size(0)                       # 本 batch 样本数
            input = Variable(input.cuda())                  # 移动到 GPU
            feat, feat_att = net(input, input, test_mode[0])  # 推理: 三路 batch 拼接输出
            # 拆分三路输出到 6 个 feat 矩阵 (BNNeck 前/后 × 三分支)
            gall_feat1[ptr:ptr + batch_num, :] = feat[:batch_num].detach().cpu().numpy()
            gall_feat2[ptr:ptr + batch_num, :] = feat_att[:batch_num].detach().cpu().numpy()
            gall_feat3[ptr:ptr + batch_num, :] = feat[batch_num:batch_num*2].detach().cpu().numpy()
            gall_feat4[ptr:ptr + batch_num, :] = feat_att[batch_num:batch_num*2].detach().cpu().numpy()
            gall_feat5[ptr:ptr + batch_num, :] = feat[batch_num*2:].detach().cpu().numpy()
            gall_feat6[ptr:ptr + batch_num, :] = feat_att[batch_num*2:].detach().cpu().numpy()
            ptr = ptr + batch_num                            # 推进写入指针
    print('Extracting Time:\t {:.3f}'.format(time.time() - start))

    # ----- Query 6 路特征提取 (与 gallery 对称, 非 cmship 路径) -----
    net.eval()                                               # 保持 eval (重置)
    print('Extracting Query Feature...')
    start = time.time()                                      # 计时锚点
    ptr = 0                                                  # 写入指针
    query_feat1 = np.zeros((nquery, pool_dim))               # query 第 1 路
    query_feat2 = np.zeros((nquery, pool_dim))               # query 第 2 路
    query_feat3 = np.zeros((nquery, pool_dim))               # query 第 3 路
    query_feat4 = np.zeros((nquery, pool_dim))               # query 第 4 路
    query_feat5 = np.zeros((nquery, pool_dim))               # query 第 5 路
    query_feat6 = np.zeros((nquery, pool_dim))               # query 第 6 路
    with torch.no_grad():
        for batch_idx, (input, label) in enumerate(query_loader):
            batch_num = input.size(0)                        # 本 batch 样本数
            input = Variable(input.cuda())                   # 移动到 GPU
            feat, feat_att = net(input, input, test_mode[1])  # 推理 query 模态分支
            # 6 路特征写入 (与 gallery 完全对称)
            query_feat1[ptr:ptr + batch_num, :] = feat[:batch_num].detach().cpu().numpy()
            query_feat2[ptr:ptr + batch_num, :] = feat_att[:batch_num].detach().cpu().numpy()
            query_feat3[ptr:ptr + batch_num, :] = feat[batch_num:batch_num*2].detach().cpu().numpy()
            query_feat4[ptr:ptr + batch_num, :] = feat_att[batch_num:batch_num*2].detach().cpu().numpy()
            query_feat5[ptr:ptr + batch_num, :] = feat[batch_num*2:].detach().cpu().numpy()
            query_feat6[ptr:ptr + batch_num, :] = feat_att[batch_num*2:].detach().cpu().numpy()
            ptr = ptr + batch_num                             # 推进写入指针
    print('Extracting Time:\t {:.3f}'.format(time.time() - start))

    # ----- 多 query 池化 -----
    query_feats = [query_feat1, query_feat2, query_feat3, query_feat4, query_feat5, query_feat6]
    query_feats, query_label, query_cam = multi_query_pool(
        query_feats, query_label, query_cam, method=args.multi_query, gem_p=args.gem_p)
    query_feat1, query_feat2, query_feat3, query_feat4, query_feat5, query_feat6 = query_feats
    nquery = len(query_label)

    start = time.time()
    # ----- 6 路余弦相似度 + 融合矩阵 (distmat7 = 各路相加) -----
    distmat1 = np.matmul(query_feat1, np.transpose(gall_feat1))
    distmat2 = np.matmul(query_feat2, np.transpose(gall_feat2))
    distmat3 = np.matmul(query_feat3, np.transpose(gall_feat3))
    distmat4 = np.matmul(query_feat4, np.transpose(gall_feat4))
    distmat5 = np.matmul(query_feat5, np.transpose(gall_feat5))
    distmat6 = np.matmul(query_feat6, np.transpose(gall_feat6))
    distmat7 = distmat1 + distmat2 + distmat3 + distmat4 + distmat5 + distmat6  # 多分支融合

    # 按 eval_level 切换 image / id 口径
    gall_label_eval = gall_label
    gall_cam_eval = gall_cam
    dist_eval_list = []
    for dist in (distmat1, distmat2, distmat7):
        dist_eval, gall_label_eval, gall_cam_eval = apply_eval_level(
            dist, gall_label_eval, gall_cam_eval, args.eval_level)
        dist_eval_list.append(dist_eval)
    distmat1_e, distmat2_e, distmat7_e = dist_eval_list

    # ----- 评测: cmship 采用 regdb 口径 (无 cam), -dist 把相似度转为距离 -----
    cmc1, mAP1, mINP1 = eval_regdb(-distmat1_e, query_label, gall_label_eval)
    cmc2, mAP2, mINP2 = eval_regdb(-distmat2_e, query_label, gall_label_eval)
    cmc7, mAP7, mINP7 = eval_regdb(-distmat7_e, query_label, gall_label_eval)
    print('Evaluation Time:\t {:.3f}'.format(time.time() - start))
    return cmc1, mAP1, mINP1, cmc2, mAP2, mINP2, cmc7, mAP7, mINP7

def test_cmship(epoch):
    """CMShipReID 单 epoch 方向感知跨模态评测.

    流程 (对应权 1 S7 评测协议):
        1) 遍历 cmship_config['directions'] 中每个评测方向 (query→gallery).
        2) 过滤两模态共有 ID, 构造 query/gallery DataLoader.
        3) 提取 6 路特征 (BNNeck 前后 × 三分支), 计算 6 路相似度.
        4) 多 query 池化 + 多 shot 评测 + (可选) gallery 抽样重复, 统计置信区间.
        5) 用 regdb 口径 (无 cam) 计算 CMC / mAP / mINP, 汇总到文件日志.

    Args:
        epoch (int): 当前 epoch (仅用于日志).
    Returns:
        tuple: 9-元组 (复用首个方向 multi-shot 的 CMC/mAP/mINP, 形状与 test() 一致).
    """
    net.eval()                                              # 切换为评测模式 (关闭 dropout)
    results = []                                            # 收集各方向的评测结果
    # 逐评测方向 (例如 vis→nir, nir→vis) 独立评测
    for query_modal, gallery_modal in cmship_config['directions']:
        # 仅保留两模态均有图像的共享 ID, 避免 query/gallery 空集
        # filter_ids_by_modality 过滤出某模态下确实存在图像的 ID 集合
        available_query_ids = set(filter_ids_by_modality(cmship_config['image_root'], query_modal, cmship_config['test_ids']))
        available_gallery_ids = set(filter_ids_by_modality(cmship_config['image_root'], gallery_modal, cmship_config['test_ids']))
        shared_ids = sorted(available_query_ids & available_gallery_ids)  # 取交集 + 排序
        if not shared_ids:
            # 没有共享 ID, 跳过本方向 (打印警告)
            print(f'[{format_direction(query_modal, gallery_modal)}] Skipped (no overlapping identities).')
            continue
        # 构造 query / gallery 图像与标签 (按 ID 索引返回图像路径列表 + 对应标签)
        query_img, query_label, query_cam = process_query_cmship(
            cmship_config['image_root'], query_modal, shared_ids)
        gall_img, gall_label, gall_cam = process_gallery_cmship(
            cmship_config['image_root'], gallery_modal, shared_ids)

        # 评测用 DataLoader (不打乱, 无 drop_last; TestData 内部完成 transform_test 增广)
        gallset = TestData(gall_img, gall_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        queryset = TestData(query_img, query_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        gall_loader = data.DataLoader(gallset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)
        query_loader = data.DataLoader(queryset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)

        direction_label = format_direction(query_modal, gallery_modal)   # 人类可读方向标签 (例如 "vis->nir")
        print(f'[{direction_label}] Extracting gallery/query features...')
        start = time.time()                                  # 特征提取计时锚点
        ngall = len(gall_label)                              # gallery 样本数
        nquery = len(query_label)                            # query 样本数
        # 6 路 gallery 特征 (BNNeck 前 / 后 × 三分支)
        gall_feat = [np.zeros((ngall, pool_dim)) for _ in range(6)]   # 形状 [ngall, D] * 6
        modal_flag = cmship_config['branch_flags']         # 模态 → branch flag (1=A, 2=B)

        # ----- Gallery 特征提取 (no_grad, 节省显存) -----
        with torch.no_grad():
            ptr = 0                                            # 写入位置 (沿 ngall 维度推进)
            for input, _ in gall_loader:
                batch_num = input.size(0)                       # 本 batch 实际样本数 (末 batch 可能 < test_batch)
                # 推理模式 net(input, input, modal_flag): 同模态两路输入 → BNNeck 前后 + (可选) 扩展分支
                outputs = net(Variable(input.cuda()), Variable(input.cuda()), modal_flag[gallery_modal])
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    feat, feat_att, feat_exp = outputs   # 含 ShiftExpand 扩展分支
                else:
                    feat, feat_att = outputs                    # 无扩展分支 (Shift 关闭)
                    feat_exp = None
                # 第 0/1 路: BNNeck 前 / 后 (主分支)
                gall_feat[0][ptr:ptr + batch_num, :] = feat[:batch_num].detach().cpu().numpy()       # BNNeck 前
                gall_feat[1][ptr:ptr + batch_num, :] = feat_att[:batch_num].detach().cpu().numpy()   # BNNeck 后
                # 第 2-5 路: ShiftExpand 扩展分支 (若存在)
                src_feat = feat_exp if feat_exp is not None else feat       # BNNeck 前源 (有扩展则用扩展)
                src_att = feat_exp if feat_exp is not None else feat_att    # BNNeck 后源
                # 分支数 = 行数 / batch_num (主分支 + ShiftExpand 各 batch_num 行)
                branches = src_feat.shape[0] // batch_num if batch_num > 0 else 1
                if branches >= 2:
                    # 取第 2 个分支 (索引 1)
                    gall_feat[2][ptr:ptr + batch_num, :] = src_feat[batch_num:batch_num * 2].detach().cpu().numpy()
                    gall_feat[3][ptr:ptr + batch_num, :] = src_att[batch_num:batch_num * 2].detach().cpu().numpy()
                if branches >= 3:
                    # 取第 3 个分支 (索引 2)
                    gall_feat[4][ptr:ptr + batch_num, :] = src_feat[batch_num * 2:batch_num * 3].detach().cpu().numpy()
                    gall_feat[5][ptr:ptr + batch_num, :] = src_att[batch_num * 2:batch_num * 3].detach().cpu().numpy()
                ptr += batch_num                                # 推进写入位置

        # ----- Query 特征提取 (与 gallery 对称, 仅 modal_flag 切换为 query 模态) -----
        query_feat = [np.zeros((nquery, pool_dim)) for _ in range(6)]    # 6 路 query 特征矩阵
        with torch.no_grad():
            ptr = 0                                            # 写入位置
            for input, _ in query_loader:
                batch_num = input.size(0)                       # 本 batch 样本数
                # 同模态两路输入 → 走 query 模态分支
                outputs = net(Variable(input.cuda()), Variable(input.cuda()), modal_flag[query_modal])
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    feat, feat_att, feat_exp = outputs          # 含 ShiftExpand 扩展分支
                else:
                    feat, feat_att = outputs                    # 仅主分支
                    feat_exp = None
                # 第 0/1 路: 主分支 BNNeck 前 / 后
                query_feat[0][ptr:ptr + batch_num, :] = feat[:batch_num].detach().cpu().numpy()
                query_feat[1][ptr:ptr + batch_num, :] = feat_att[:batch_num].detach().cpu().numpy()
                src_feat = feat_exp if feat_exp is not None else feat
                src_att = feat_exp if feat_exp is not None else feat_att
                branches = src_feat.shape[0] // batch_num if batch_num > 0 else 1
                if branches >= 2:
                    # 第 2/3 路: 扩展分支 1
                    query_feat[2][ptr:ptr + batch_num, :] = src_feat[batch_num:batch_num * 2].detach().cpu().numpy()
                    query_feat[3][ptr:ptr + batch_num, :] = src_att[batch_num:batch_num * 2].detach().cpu().numpy()
                if branches >= 3:
                    # 第 4/5 路: 扩展分支 2
                    query_feat[4][ptr:ptr + batch_num, :] = src_feat[batch_num * 2:batch_num * 3].detach().cpu().numpy()
                    query_feat[5][ptr:ptr + batch_num, :] = src_att[batch_num * 2:batch_num * 3].detach().cpu().numpy()
                ptr += batch_num                                # 推进写入位置

        # ----- 多 query 池化 (off/mean/gem/max) -----
        # multi_query_pool: 将同 ID 的多张 query 图像聚合为一个 query 向量 (off=不聚合)
        query_feat, query_label, query_cam = multi_query_pool(
            query_feat, query_label, query_cam, method=args.multi_query, gem_p=args.gem_p)
        nquery = len(query_label)                               # 池化后 query 数 (可能减少)

        # ----- 计算 6 路相似度矩阵 (内积 = 余弦相似度, 特征已归一化) -----
        # dist_mats[i] 形状: [nquery, ngall], 行为 query, 列为 gallery
        dist_mats = [np.matmul(query_feat[i], np.transpose(gall_feat[i])) for i in range(6)]

        # 防御: 评测模态必须出现在当前训练的模态对中
        if query_modal not in modal_flag or gallery_modal not in modal_flag:
            raise ValueError(f'Modality {query_modal}/{gallery_modal} not part of current training pair.')

        # ----- (可选) gallery 抽样: 每 (ID, cam) 随机抽 k 张, 重复多次取统计 -----
        use_gallery_sampling = args.gallery_shot_per_cam > 0    # 是否启用抽样
        repeats = args.gallery_repeats if use_gallery_sampling else 1   # 重复次数 (统计置信区间)
        shot_agg = None                                          # shot 配置累加字典 (后续初始化)
        shot_order = None                                        # shot 名顺序

        # 评测时 shot 列表 (1/3/5/10/multi); 若启用 gallery 抽样仅使用 multi
        effective_shot_list = cmship_config['shots']
        for rep in range(repeats):
            if use_gallery_sampling:
                # 每次重复用不同 seed 抽样, 计算置信区间
                sel = sample_gallery_k_per_id_per_cam(
                    gall_label, gall_cam, k=args.gallery_shot_per_cam,
                    seed=args.gallery_seed + rep)
            else:
                # 不抽样: 使用 gallery 全集
                sel = np.arange(len(gall_label))

            # 6 路距离矩阵相加融合 (对应专利权 1 S7 多视图融合检索)
            # dist_sum 形状: [nquery, len(sel)]
            dist_sum = sum(mat[:, sel] for mat in dist_mats)
            gall_label_sel = gall_label[sel]                     # 对应抽样的 gallery 标签
            gall_cam_sel = gall_cam[sel]                         # 对应抽样的 gallery cam

            # 按 shot 配置 (1/3/5/10/multi) 构造 gallery 子集索引
            shot_indices = build_cmship_shot_subsets(
                gall_label_sel,
                effective_shot_list if not use_gallery_sampling else ['multi'])
            if shot_order is None:
                # 第一次循环时建立累积字典
                shot_order = list(shot_indices.keys())
                # 每个 shot 配置维护: cmc 累加 / mAP 累加 / 各 rep 列表 (用于 std/CI)
                shot_agg = {
                    name: {'cmc': None, 'mAP': 0.0, 'mINP': 0.0,
                           'rank1_list': [], 'mAP_list': [], 'mINP_list': []}
                    for name in shot_order
                }

            # 对每个 shot 配置单独评测
            for shot_name, indices in shot_indices.items():
                dist_subset = dist_sum[:, indices]               # 子集距离矩阵
                g_label_subset = gall_label_sel[indices]         # 子集标签
                g_cam_subset = gall_cam_sel[indices]             # 子集 cam
                # 评测口径切换 (image / id), id-level 会做 max-pool 聚合
                dist_subset, g_label_subset, g_cam_subset = apply_eval_level(
                    dist_subset, g_label_subset, g_cam_subset, args.eval_level)
                # CMShip 评测采用 regdb 口径 (无 cam 约束); -dist 把相似度转为距离
                cmc, mAP, mINP = eval_regdb(-dist_subset, query_label, g_label_subset)
                stats = shot_agg[shot_name]                       # 取该 shot 的累加器
                if stats['cmc'] is None:
                    stats['cmc'] = cmc                            # 首次直接赋值
                else:
                    stats['cmc'] += cmc      # 多次重复累加, 末尾除以 repeats 取均值
                stats['mAP'] += mAP                               # mAP 累加
                stats['mINP'] += mINP                             # mINP 累加
                stats['rank1_list'].append(cmc[0])                # 记录单次 Rank-1
                stats['mAP_list'].append(mAP)                     # 记录单次 mAP
                stats['mINP_list'].append(mINP)                   # 记录单次 mINP

        # ----- 汇总各 shot 配置的均值与 (可选) 标准差/95% 置信区间 -----
        shot_metrics = []                                  # 收集本方向的所有 shot 指标
        for shot_name in shot_order:
            shot_data = shot_agg[shot_name]                # 该 shot 的累加结果
            cmc_avg = shot_data['cmc'] / repeats           # 多次重复均值 (CMC 曲线)
            mAP_avg = shot_data['mAP'] / repeats           # mAP 均值
            mINP_avg = shot_data['mINP'] / repeats         # mINP 均值
            shot_entry = {'name': shot_name, 'cmc': cmc_avg, 'mAP': mAP_avg, 'mINP': mINP_avg}
            if use_gallery_sampling:
                # 启用抽样时额外报告 std/CI (估计抽样导致的不确定性)
                def _stats(arr):
                    """计算样本无偏标准差与 95% 置信区间半宽 (z=1.96).

                    Args:
                        arr (list[float]): 多次重复评测的单项指标列表.
                    Returns:
                        tuple[float, float]: (无偏标准差, 95% CI 半宽).
                    """
                    arr = np.array(arr, dtype=np.float64)
                    if arr.size <= 1:
                        # 样本不足时无法估计 std
                        return 0.0, 0.0
                    std = arr.std(ddof=1)                  # 无偏标准差 (ddof=1)
                    ci = 1.96 * std / np.sqrt(arr.size)    # 95% CI 半宽 (z=1.96)
                    return std, ci
                shot_entry['rank1_stats'] = _stats(shot_data['rank1_list'])   # Rank-1 std/CI
                shot_entry['mAP_stats'] = _stats(shot_data['mAP_list'])       # mAP std/CI
                shot_entry['mINP_stats'] = _stats(shot_data['mINP_list'])     # mINP std/CI
            shot_metrics.append(shot_entry)                # 加入指标列表

        # ----- 评测结果格式化打印 + 写入日志 -----
        log_lines = []                                       # 本方向的日志缓存 (待写入文件)
        log_lines.append('[{}] Evaluation (queries: {}, gallery: {})'.format(direction_label, nquery, len(gall_label)))
        print(log_lines[-1])
        header = ' Shot      | Rank-1 | Rank-5 | Rank-10 |   mAP |  mINP'   # 表头
        print(header)
        log_lines.append(header)
        for item in shot_metrics:
            shot_name = item['name']                          # shot 名 (multi/1/3/5/10)
            cmc = item['cmc']                                 # CMC 曲线 (各 rank 累积准确率)
            mAP = item['mAP']                                 # mAP
            mINP = item['mINP']                               # mINP
            disp = 'multi-shot' if shot_name == 'multi' else shot_name   # 显示名
            rank1 = cmc[0] if len(cmc) > 0 else 0             # Rank-1
            rank5 = cmc[4] if len(cmc) > 4 else cmc[-1]       # Rank-5 (不足则取末值)
            rank10 = cmc[9] if len(cmc) > 9 else cmc[-1]      # Rank-10 (不足则取末值)
            # 单行表格 (左对齐 shot 名 + 百分号格式数值)
            row = ' {disp:<9}| {r1:6.2%} | {r5:6.2%} | {r10:7.2%} | {mapv:6.2%} | {minpv:6.2%}'.format(
                disp=disp, r1=rank1, r5=rank5, r10=rank10, mapv=mAP, minpv=mINP)
            print(row)
            log_lines.append(row)
            # 只有启用了图库抽样复采，且统计字段存在时，才打印 std / CI
            if use_gallery_sampling and ('rank1_stats' in item) and ('mAP_stats' in item):
                r_std, r_ci = item['rank1_stats']             # Rank-1 std/CI
                map_std, map_ci = item['mAP_stats']           # mAP std/CI
                stats_line = ('    Stats: Rank-1 std={:.2f}% CI={:.2f}% | mAP std={:.2f}% CI={:.2f}%'
                              .format(r_std * 100, r_ci * 100, map_std * 100, map_ci * 100))
                print(stats_line)
                log_lines.append(stats_line)

        # 评测配置串 (落盘日志, 便于后续审核协议)
        # gallery_pool_label: 用何种 pool 策略汇聚 gallery (id_cam / id / none)
        gallery_pool_label = 'id_cam' if args.gallery_shot_per_cam > 0 else ('id' if args.eval_level == 'id' else 'none')
        config_line = ('Config: ShotPerCam={} MultiQuery={} GalleryPool={} EvalLevel={} Repeats={} Seed={}'
                       .format(args.gallery_shot_per_cam, args.multi_query, gallery_pool_label,
                               args.eval_level, repeats, args.gallery_seed))
        print(config_line)
        log_lines.append(config_line)
        append_eval_log('Epoch {} direction {}:'.format(epoch, direction_label))   # 写入分组头
        for line in log_lines[1:]:
            append_eval_log(line)                             # 逐行追加到指标日志

        # 当前方向评测结果追加到 results 总列表
        results.append({
            'direction': direction_label,                     # 方向标签
            'shots': shot_metrics,                            # 各 shot 配置指标
        })

    # 兜底: 若所有方向均被跳过, 直接抛错 (避免后续返回 None)
    if not results:
        raise RuntimeError('No CMShip evaluation results were produced. Please check modal pair and direction settings.')
    # 取第一个方向的第一个 shot 配置作为主指标 (复制 3 份以匹配 test() 的 9-元组签名)
    # 设计动机: 上层逻辑只比较 cmc7[0] (Rank-1), 三组返回值仅为接口对齐.
    primary_shot = results[0]['shots'][0]
    cmc_primary, mAP_primary, mINP_primary = primary_shot['cmc'], primary_shot['mAP'], primary_shot['mINP']
    return cmc_primary, mAP_primary, mINP_primary, cmc_primary, mAP_primary, mINP_primary, cmc_primary, mAP_primary, mINP_primary

# ============================================================================
# 主训练循环 — 对应专利权 1 S2-S7 + 权 9 端到端优化
#   每个 epoch:
#     1) 构造 IdentitySampler (跨模态 P×K 采样, 权 1 S2)
#     2) DataLoader 接入采样器, drop_last=True 保证 Triplet 形状一致
#     3) train(epoch) 单 epoch 优化 ℒ_total (权 9)
#     4) test(epoch) 评测, 维护 best_acc / best_epoch
#     5) full 模式下保存 best & last checkpoint
# 评测频率: epoch > 0 且 epoch % 1 == 0 (每 epoch 评测一次, 适合中小数据集)
# ============================================================================
print('==> Start Training...')
# 外层循环: epoch ∈ [start_epoch, args.epochs)
for epoch in range(start_epoch, args.epochs):

    print('==> Preparing Data Loader...')
    # ----- 身份采样器 (权 1 S2: P 个身份 × K 张可见光 + K 张红外) -----
    #   - IdentitySampler 内部根据 epoch 设置不同随机种子, 保证 epoch 间样本组合不同
    #   - sampler 输出 index1 (modal_a 索引) 与 index2 (modal_b 索引) 一一配对
    sampler = IdentitySampler(trainset.train_color_label,
                              trainset.train_thermal_label, color_pos, thermal_pos, args.num_pos, args.batch_size,
                              epoch)

    # 将采样器输出的索引写回 trainset (CMShipData 的 __getitem__ 通过 cIndex/tIndex 取样本)
    trainset.cIndex = sampler.index1  # 可见光样本索引 (per epoch 重采样)
    trainset.tIndex = sampler.index2  # 红外样本索引
    print(f'Epoch {epoch}: sampler prepared with {len(trainset.cIndex)} pairs.')

    loader_batch = args.batch_size * args.num_pos  # 每 batch 总样本 = P*K (每模态)

    # 构造 trainloader; drop_last=True 保证 Batch-hard Triplet 形状一致
    # 注意: 这里 batch_size 是每模态 P*K, DataLoader 会同时返回 (input1, input2, label1, label2)
    trainloader = data.DataLoader(trainset, batch_size=loader_batch,
                                  sampler=sampler, num_workers=args.workers, drop_last=True)

    # ----- 单 epoch 训练 (装配并反传专利权 9 总损失) -----
    train(epoch)

    # ----- 评测块: 每 epoch 都跑一次 (epoch>0 跳过第一次, 给训练一次预热机会) -----
    if epoch > 0 and epoch % 1 == 0:
        print('Test Epoch: {}'.format(epoch))

        # ----- 单 epoch 评测: 返回 9 个指标 (单分支 + 多分支融合) -----
        cmc1, mAP1, mINP1, cmc2, mAP2, mINP2, cmc7, mAP7, mINP7 = test(epoch)
        # ----- 保存模型: 仅 full 模式存 ckpt (baseline 消融实验不存) -----
        # 以多分支融合 Rank-1 (cmc7[0]) 为 best 判定指标 (对应权 1 S7 评测口径)
        if cmc7[0] > best_acc:
            best_acc = cmc7[0]                # 更新 best Rank-1
            best_epoch = epoch                # 记录 best epoch
            if args.baseline_mode == 'full':
                # 仅 full 模式保存 ckpt: baseline 实验仅用于报点, 不存模型
                state = {
                    'net': net.state_dict(),  # 完整网络权重
                    'cmc': cmc7,              # CMC 曲线
                    'mAP': mAP7,              # mAP
                    'mINP': mINP7,            # mINP
                    'epoch': epoch,           # 当前 epoch
                }
                torch.save(state, checkpoint_path + suffix + '_best.t')   # 写入 best ckpt
        # 训练结束时额外保存最后一个 epoch 的 ckpt, 便于复现/继续训练
        if args.baseline_mode == 'full' and epoch == args.epochs - 1:
            state_last = {
                'net': net.state_dict(),      # 末 epoch 权重
                'cmc': cmc7,
                'mAP': mAP7,
                'mINP': mINP7,
                'epoch': epoch,
            }
            torch.save(state_last, checkpoint_path + suffix + '_last.t')  # 写入 last ckpt

        # 非 cmship 数据集打印 POOL 行 (历史保留, 本工程不进入)
        if dataset != 'cmship':
            # 三路指标: 单分支 1 / 单分支 2 / 融合 7
            line1 = 'POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
                cmc1[0], cmc1[4], cmc1[9], cmc1[19], mAP1, mINP1)
            line2 = 'POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
                cmc2[0], cmc2[4], cmc2[9], cmc2[19], mAP2, mINP2)
            line3 = 'POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
                cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7)
            print(line1)                     # 控制台打印
            print(line2)
            print(line3)
            append_eval_log('Epoch {} results:'.format(epoch))   # 同时写入指标日志文件
            append_eval_log(line1)
            append_eval_log(line2)
            append_eval_log(line3)
        # 打印目前最佳 epoch (用于断点回溯)
        print('Best Epoch [{}]'.format(best_epoch if best_epoch >= 0 else 'N/A'))
