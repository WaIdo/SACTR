# ============================================================================
# 文件: test.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: 推理/测试入口 (对应权利要求 1 的完整推理 + 权利要求 10 的相似度集成)
#
# 推理阶段实现专利权 10 的「加性集成相似度」:
#   s(c, g) = ⟨f_base(c), f_base(g)⟩ + ⟨f_bn(c), f_bn(g)⟩ + ⟨f_exp(c), f_exp(g)⟩
# 其中:
#   f_base = Norm_ℓ2(e_fused)           对最终融合嵌入做 ℓ2 归一化得到基础嵌入
#   f_bn   = Norm_ℓ2(BNNeck(e_id))      训练用身份嵌入经 BNNeck 后再 ℓ2 归一化
#   f_exp  = Norm_ℓ2([e^(0), …, e^(K)]) 邻域样本按特征维顺序拼接后 ℓ2 归一化
#
# 这三个嵌入由 embed_net.forward 在推理模式下返回 (l2norm 后的三元组).
# 测试时分别对 query/gallery 计算三个相似度矩阵, 相加得到最终相似度 s(c, g),
# 按 s(c, g) 排序即为检索结果 (权利要求 10 严格表述).
#
# 顶层执行流 (按时间顺序):
#   1. 解析 argparse 参数 (含专利权 10 兼容回退开关 --legacy_6way_eval).
#   2. 配置 CMShip 数据集 (训练/验证/测试 ID 列表, 模态, 图像根目录).
#   3. 实例化 embed_net 并将 checkpoint 权重加载到 GPU.
#   4. 调用 evaluate_cmship_directions(), 该函数执行专利权 10 的三视图加性集成相似度.
#   5. 打印每个检索方向 / 每个 shot 配置的 CMC/mAP/mINP 指标.
#
# 注意: SYSU-MM01 / RegDB 分支 (位于文件下半部分) 为历史遗留路径,
# 不在专利权利要求范围内, 仅作参考实现, 实际不会被触发 (顶部 dataset 限定为 cmship).
#
# 详细的代码-专利对应表参见同目录 "专利-代码对应表.md".
# ============================================================================

# ----------------------------------------------------------------------------
# 标准库 / 第三方库导入
# 说明:
#   - 仅推理路径依赖的核心库: torch / numpy / torchvision.transforms;
#   - 历史保留: torch.nn (仅 method='id' 分支)、scipy.io / torchvision (兼容旧脚本);
#   - 自定义: data_loader.TestData / model.embed_net / utils / eval_metrics / cmship_dataset.
# ----------------------------------------------------------------------------
from __future__ import print_function  # 兼容 py2 的 print 函数语法 (历史遗留)
import argparse                         # 命令行参数解析
import time                             # 计时与日志时间戳
import sys                              # 标准输出重定向至 Logger
import os                               # 路径与环境变量
import numpy as np                      # 距离矩阵等纯 numpy 运算
import torch                            # PyTorch 张量与推理
import torch.nn as nn                   # 损失函数 (仅 method='id' 分支使用)
import torch.backends.cudnn as cudnn    # cudnn benchmark 开关
from torch.autograd import Variable     # 历史 API, 推理阶段仅作显存搬运
import torch.utils.data as data         # DataLoader
import torchvision.transforms as transforms  # 测试预处理
from data_loader import TestData        # 测试集 Dataset 包装
from model import embed_net             # 专利对应的双流嵌入网络 (SACTR)
from utils import *                     # Logger / multi_query_pool / sample_gallery_k_per_id_per_cam / apply_eval_level 等
import pdb                              # 调试用 (生产路径不触发)
import scipy.io                         # 兼容历史脚本, 本文件未实际调用
import torchvision                      # 兼容历史脚本, 本文件未实际调用
from eval_metrics import eval_regdb     # CMC/mAP/mINP 评测核心 (cmship 也复用 regdb 评测函数)
# CMShip 数据集相关工具: 解析模态/路径/ID/方向/shot 列表, 以及构建 query/gallery 索引
from cmship_dataset import (
    resolve_modality,
    resolve_image_root,
    read_id_file,
    parse_shot_list,
    parse_direction_tokens,
    format_direction,
    filter_ids_with_both_modalities,
    filter_ids_by_modality,
    process_query_cmship,
    process_gallery_cmship,
    build_cmship_shot_subsets,
)

# ============================================================================
# 命令行参数 (argparse)
# 重点关注 (与专利权 10 评测口径直接相关):
#   --legacy_6way_eval       专利权 10 兼容回退开关 (默认关闭, 走严格 3 视图)
#   --eval-directions        检索方向 (例如 "forward,backward" 或 "vis-nir,nir-vis")
#   --shot-list              gallery shot 配置 (例如 "multi,1,3,5,10")
#   --multi_query            多 query 聚合方式 (off/mean/gem/max)
#   --gallery_shot_per_cam   每 (ID, cam) 抽 k 张 (0 表示禁用)
#   --eval_level             image-level / id-level 评测口径
# 其他超参 (CTM / ShiftExpand / XRA / BNNeck) 需与训练保持一致以正确加载 ckpt
# ============================================================================
parser = argparse.ArgumentParser(description='PyTorch Cross-Modality Training (cmship only)')
parser.add_argument('--dataset', default='cmship', help='dataset name (only cmship supported)')
parser.add_argument('--lr', default=0.1 , type=float, help='learning rate, 0.00035 for adam')  # 推理阶段不用
parser.add_argument('--optim', default='sgd', type=str, help='optimizer')                      # 推理阶段不用
parser.add_argument('--arch', default='resnet50', type=str, help='network baseline: resnet50') # 主干网络
parser.add_argument('--resume', '-r', default='cmship_best.t', type=str, help='resume from checkpoint')  # 必填: 待加载权重
parser.add_argument('--test-only', action='store_true', help='test only')
parser.add_argument('--model_path', default='checkpoints_sactr/', type=str, help='model save path')  # checkpoint 根目录
parser.add_argument('--save_epoch', default=20, type=int, metavar='s', help='save model every 10 epochs')
parser.add_argument('--log_path', default='log_sactr/', type=str, help='log save path')
parser.add_argument('--vis_log_path', default='log_sactr/vis_log/', type=str, help='log save path')
parser.add_argument('--workers', default=4, type=int, metavar='N', help='number of data loading workers (default: 4)')
parser.add_argument('--img_w', default=144, type=int, metavar='imgw', help='img width')   # 旧 SYSU/RegDB 默认 144x384
parser.add_argument('--img_h', default=384, type=int, metavar='imgh', help='img height')  # cmship 后续覆盖为 224x224
parser.add_argument('--batch-size', default=16, type=int, metavar='B', help='training batch size')
parser.add_argument('--test-batch', default=32, type=int, metavar='tb', help='testing batch size')
parser.add_argument('--method', default='awg', type=str, metavar='m', help='method type: base or awg')
parser.add_argument('--margin', default=0.3, type=float, metavar='margin', help='triplet loss margin')
parser.add_argument('--num_pos', default=4, type=int, help='num of pos per identity in each modality')
parser.add_argument('--trial', default=1, type=int, metavar='t', help='trial (only for RegDB dataset)')
parser.add_argument('--seed', default=0, type=int, metavar='t', help='random seed')
parser.add_argument('--gpu', default='1', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
parser.add_argument('--mode', default='all', type=str, help='all or indoor for sysu')  # unused for cmship (非权利要求范围, 仅 SYSU 路径用)
parser.add_argument('--tvsearch', default=True, help='whether thermal to visible search on RegDB')  # unused (非权利要求范围, 仅 RegDB 路径用)
# ---- CMShip 专用 ----
parser.add_argument('--cmship-root', default='./CMshipReID-dataset', type=str,
                    help='root directory containing CMShipReID/ and exp/')
parser.add_argument('--modal-a', default='vis', type=str, help='first modality stream (training)')   # 双流第 1 模态 (默认可见光)
parser.add_argument('--modal-b', default='nir', type=str, help='second modality stream (training)')  # 双流第 2 模态 (默认近红外)
parser.add_argument('--eval-directions', default='forward,backward', type=str,
                    help='evaluation directions for CMShip (e.g., forward,backward or vis-nir,nir-vis)')  # 跨模态检索方向
parser.add_argument('--shot-list', default='multi,1,3,5,10', type=str,
                    help='gallery shot configurations for CMShip evaluation')  # 1/3/5/10-shot + multi-shot 设置
parser.add_argument('--multi_query', default='off', type=str,
                    help='multi-query pooling: off|mean|gem|max')  # 多 query 聚合
parser.add_argument('--gem_p', default=3.0, type=float, help='GeM pooling exponent')
parser.add_argument('--gallery_shot_per_cam', default=0, type=int,
                    help='number of gallery images per (ID,cam); 0=use all')  # 0 表示禁用 per-cam 采样
parser.add_argument('--gallery_repeats', default=10, type=int,
                    help='repeats for gallery sampling')  # 多次采样取均值, 估计 CI
parser.add_argument('--gallery_seed', default=0, type=int,
                    help='base seed for gallery sampling')
parser.add_argument('--eval_level', default='image', choices=['image', 'id'],
                    help='evaluation level: image or id')  # image-level / id-level (id-level 会塌缩同 ID 距离)
# ---- 模型超参 (与训练一致, 用于实例化 embed_net 后加载权重) ----
parser.add_argument('--lambda_xra_sr', default=0.5, type=float,
                    help='weight for XReconAlign self-reconstruction loss (L_sr)')
parser.add_argument('--lambda_xra_cr', default=0.5, type=float,
                    help='weight for XReconAlign cross-reconstruction loss (L_cr)')
parser.add_argument('--xra_beta', default=0.5, type=float,
                    help='cosine gap weight inside XReconAlign cross-reconstruction')
parser.add_argument('--ctm_lambda', default=0.5, type=float,
                    help='strength of CrossTokenMixer cross-attention residual')   # CTM 残差强度 λ_attn (与 train.py 对齐: 0.5)
parser.add_argument('--lambda_ctm_corr', default=0.01, type=float,
                    help='weight for CrossTokenMixer local-correlation regularizer')  # 与 train.py 对齐: 0.01
parser.add_argument('--ctm_corr_radius', default=3, type=int,
                    help='radius (in tokens) for local mask in CrossTokenMixer corr regularizer')
parser.add_argument('--ctm_dim', default=0, type=int,
                    help='attention hidden dim for CrossTokenMixer (0 means use channels)')
parser.add_argument('--ctm_delta', default=0.15, type=float,
                    help='fusion weight for CrossTokenMixer-projected features into base embedding')  # δ: CTM 嵌入与 base 融合权 (与 train.py 对齐: 0.15)
parser.add_argument('--lambda_shift_align', default=0.05, type=float,
                    help='weight for ShiftExpand context alignment loss (gamma)')  # γ_shift: 中心对齐权重 (与 train.py:139 对齐, 默认 0.05)
parser.add_argument('--use_ctq', action='store_true', default=True,
                    help='enable CTQ inside CrossTokenMixer (default on, 与 train.py 对齐)')
parser.add_argument('--alpha_mix', default=0.5, type=float,
                    help='mix factor for CrossTokenMixer residual (tilde + alpha*(tilde - f))')
# ----- ShiftExpand/SEM 模块开关 (权 6/7), 与 train.py 对齐 (默认 True) -----
parser.add_argument('--shift_enable', action='store_true', default=True,
                    help='enable ShiftExpand/SEM branch (default on, 与 train.py 对齐)')
parser.add_argument('--fuse_exp_eval', action='store_true',
                    help='[legacy] fuse base/exp features (mean) for evaluation instead of 6-way split')  # 旧 6 槽兼容下的均值融合开关
parser.add_argument('--legacy_6way_eval', action='store_true',
                    help='[legacy] use 6-way feature split + sum (pre-patent-v17 eval scheme); '
                         'default (off) uses strict 3-view additive similarity per 专利权 10')
# 默认 (关闭) 走严格 3 视图加性集成相似度; 显式 --legacy_6way_eval 才走旧 6 槽路径

# ----------------------------------------------------------------------------
# 解析 argparse: 把命令行参数实例化为 args 命名空间
# 此后所有配置 (模型超参/数据路径/评测开关) 都通过 args.* 访问
# ----------------------------------------------------------------------------
args = parser.parse_args()
# 必须在 import torch 之后设置 CUDA_VISIBLE_DEVICES; PyTorch 在第一次创建 CUDA 上下文前会读这个环境变量
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu  # 指定可见 GPU (例如 '0' 或 '0,1')
# ----------------------------------------------------------------------------
# 专利 v17 改造 (P0-2): 默认走严格 3 视图加性集成相似度 s = ⟨f_base⟩ + ⟨f_bn⟩ + ⟨f_exp⟩
# 仅 --legacy_6way_eval 显式启用旧 6 槽逻辑, fuse_exp_eval 默认关闭
# 这里的兼容判断保证: 若启用 legacy 且开启了 CTM/ShiftExpand 又未手动指定 fuse_exp_eval,
# 自动补开 fuse_exp_eval 以匹配 v17 之前的旧评测口径
# ----------------------------------------------------------------------------
# 条件解释:
#   - args.legacy_6way_eval=True: 用户显式要求走旧 6 槽路径
#   - args.ctm_lambda>0 或 args.lambda_shift_align>0: 启用了 CTM 或 ShiftExpand 子模块
#   - not args.fuse_exp_eval: 用户尚未显式指定融合开关
# 满足以上三个条件时, 自动开启 fuse_exp_eval 以保证 legacy 评测口径完全一致
if args.legacy_6way_eval and (args.ctm_lambda > 0 or args.lambda_shift_align > 0) and not args.fuse_exp_eval:
    print('[legacy] Enabling fuse_exp_eval (6-way mean) for legacy compatibility.')
    args.fuse_exp_eval = True  # 自动补开旧 6 槽均值融合

# ----------------------------------------------------------------------------
# 数据集与模态配置: 仅支持 cmship; 解析 train/val/test ID 列表与图像根目录
# 对应专利说明书中 CMShipReID 数据集组织方式
# 主要步骤:
#   1. 数据集名称白名单检查 (仅 cmship)
#   2. 覆盖默认输入尺寸 (144x384 -> 224x224, 与训练保持一致)
#   3. 解析图像根目录 / exp split / 模态名
#   4. 读取 ID 列表 -> 过滤双模态可用 ID -> 得到 n_class (分类头规模)
#   5. 构建 cmship_config 字典 (含方向 / shot / 分支编号)
# ----------------------------------------------------------------------------
nested_dataset = args.dataset  # 读取数据集名称, 仅允许 'cmship'
if nested_dataset != 'cmship':
    # 本精简版仅保留 cmship 推理路径 (sysu/regdb 分支保留但不会触发, 见底部断言)
    raise ValueError(f'Only cmship supported in this trimmed script, got {nested_dataset}')
dataset = nested_dataset       # 拷贝一份, 便于下方分支使用
cmship_config = None           # 占位, 稍后填充为 CMShip 评测配置字典
modal_pair_tag = ''            # 日志文件名后缀片段 (cmship 留空)
# CMShip 默认输入尺寸 224x224 (覆盖 SYSU/RegDB 的 144x384 默认值)
# 仅在用户未显式指定尺寸时才覆盖, 避免破坏 SYSU/RegDB 历史脚本
if args.img_w == 144 and args.img_h == 384:
    args.img_w = 224  # 覆盖宽度: 144 -> 224
    args.img_h = 224  # 覆盖高度: 384 -> 224
data_path = resolve_image_root(args.cmship_root)               # 图像数据根目录 (拼接 CMShipReID 子路径)
exp_root = os.path.join(args.cmship_root, 'exp')               # 实验 split 目录 (train/val/test ID 文件)
modal_a = resolve_modality(args.modal_a)                       # 规范化模态标签 ("vis"/"nir" 等)
modal_b = resolve_modality(args.modal_b)                       # 第 2 模态标签规范化
train_ids = read_id_file(exp_root, 'train')                    # 读取训练集 ID 列表 (List[int])
val_ids = read_id_file(exp_root, 'val')                        # 验证集 ID
test_ids = read_id_file(exp_root, 'test')                      # 测试集 ID
train_ids_all = sorted(set(train_ids + val_ids))               # 训练 + 验证 ID 合并作为身份分类头规模 (与训练保持一致)
# 仅保留两种模态都存在的 ID, 决定分类头维度 n_class (需与训练一致以正确加载权重)
valid_ids = filter_ids_with_both_modalities(data_path, modal_a, modal_b, train_ids_all)
n_class = len(valid_ids)       # 分类头输出维度 (训练阶段的 num_classes)
test_mode = None               # cmship 路径不使用 test_mode (SYSU/RegDB 才用; 占位以兼容旧函数签名)
pool_dim = 2048                # ResNet50 + BNNeck 最终池化/嵌入维度 D = 2048
# CMShip 评测配置: 图像根、测试 ID、两模态、检索方向与 shot 列表
# 该字典在 evaluate_cmship_directions() 中被反复访问
cmship_config = {
    'image_root': data_path,    # 图像数据根目录
    'test_ids': test_ids,       # 测试集 ID 列表
    'modal_a': modal_a,         # 第 1 模态 (例如 'vis')
    'modal_b': modal_b,         # 第 2 模态 (例如 'nir')
    # 解析检索方向: 例如 'forward,backward' -> [(modal_a, modal_b), (modal_b, modal_a)]
    'directions': parse_direction_tokens(args.eval_directions, modal_a, modal_b),
    # 解析 shot 列表: 例如 'multi,1,3,5,10' -> ['multi', 1, 3, 5, 10]
    'shots': parse_shot_list(args.shot_list),
}
# embed_net.forward 需要 modal flag 区分模态分支 (1: modal_a, 2: modal_b)
cmship_config['branch_flags'] = {modal_a: 1, modal_b: 2}

# 计算设备: 有 CUDA 则用 cuda, 否则 fallback 到 CPU (实测 CPU 推理过慢, 仅 dev 兼容)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
best_acc = 0  # best test accuracy (此脚本仅评测, 仅占位)
start_epoch = 0  # 占位, 与训练脚本签名兼容

# ----------------------------------------------------------------------------
# 评测日志: 在 log_path/eval_runs 下按时间戳建立日志文件, 重定向 stdout
# ----------------------------------------------------------------------------
eval_log_dir = os.path.join(args.log_path, 'eval_runs')  # 评测日志根目录
os.makedirs(eval_log_dir, exist_ok=True)                 # 若不存在则创建
# 非 cmship 数据集才会填充 modal_pair_tag, cmship 保持空串
modal_pair_tag = modal_pair_tag if dataset == 'cmship' else ''
# 日志文件名格式: {dataset}{tag}_eval_YYYYMMDD-HHMMSS.log
log_suffix = '{}{}_eval_{}'.format(dataset, modal_pair_tag, time.strftime('%Y%m%d-%H%M%S'))
eval_log_path = os.path.join(eval_log_dir, log_suffix + '.log')
sys.stdout = Logger(eval_log_path)   # 之后所有 print 同步写入磁盘日志文件 (Logger 来自 utils)

# 打印完整启动命令, 便于复现实验 (含 python 解释器路径 + 所有命令行参数)
run_command = '{} {}'.format(sys.executable, ' '.join(sys.argv))
print('Run command:', run_command)

# ============================================================================
# 模型构建: 与训练严格一致地实例化 embed_net (SACTR), 以便正确加载权重
# 三组子模块配置对应专利:
#   xra_cfg   -> XReconAlign 跨模态重建对齐 (L_sr + L_cr, 权利要求 7)
#   ctm_cfg   -> CrossTokenMixer 跨令牌混合器 (权利要求 5/6)
#   shift_cfg -> ShiftExpand 邻域上下文扩展 (权利要求 8)
# ============================================================================
print('==> Building model..')
# XReconAlign (XRA) 子模块配置 (专利权 7)
xra_cfg = {
    'lambda_sr': args.lambda_xra_sr,   # 自重建损失权重 (intra-modality reconstruction)
    'lambda_cr': args.lambda_xra_cr,   # 跨模态重建损失权重 (cross-modality reconstruction)
    'beta': args.xra_beta,             # cosine gap β: 控制重建相似性与判别性的平衡
}
# CrossTokenMixer (CTM) 子模块配置 (专利权 5/6)
ctm_cfg = {
    'lambda_attn': args.ctm_lambda,                                  # 残差强度 λ_attn (CTM 残差占比)
    'lambda_corr': args.lambda_ctm_corr,                             # 局部相关性正则 λ_corr
    'corr_radius': args.ctm_corr_radius,                             # 局部窗口半径 (token 单位)
    'attn_dim': None if args.ctm_dim == 0 else args.ctm_dim,         # 0 表示沿通道维, 否则指定隐藏维
    'use_ctq': args.use_ctq,                                         # 是否启用 CTQ (跨令牌量化)
    'alpha_mix': args.alpha_mix,                                     # tilde + α*(tilde - f) 混合系数
    'delta_embed': args.ctm_delta,                                   # CTM 嵌入融入 base 的权 δ
}
# ShiftExpand 子模块配置 (专利权 8); 与 train.py 一致: 关闭时 k_shifts=0, 开启时 k_shifts=2
shift_cfg = {
    'k_shifts': 0 if not args.shift_enable else 2,  # 邻域偏移数 K (开启时 K=2 -> K+1=3 个上下文版本)
    'gamma_align': args.lambda_shift_align,         # 上下文对齐损失 γ
    'enable': args.shift_enable,                    # 模块开关 (与 train.py 对齐)
}
# 实例化 SACTR 嵌入网络 (双流 + CTM + ShiftExpand + XRA + BNNeck)
# 推理时只关心 forward 三元组返回值 (f_base, f_bn, f_exp); 损失子模块仅占用参数空间, 不会被调用
net = embed_net(n_class, dataset, arch=args.arch, xra_cfg=xra_cfg, ctm_cfg=ctm_cfg, shift_cfg=shift_cfg, dex_cfg=None)
net.to(device)              # 把模型搬到 GPU (或 CPU fallback)
cudnn.benchmark = True      # 启用 cudnn 自动调优 (推理也能加速 conv; 输入尺寸固定时收益明显)

checkpoint_path = args.model_path  # checkpoint 根目录 (用于 resume 相对路径解析)

# 兼容历史: --method id 时使用交叉熵 (cmship 路径未真正使用, 仅为旧 SYSU/RegDB 接口保留)
if args.method =='id':
    criterion = nn.CrossEntropyLoss()
    criterion.to(device)

# ----------------------------------------------------------------------------
# 数据预处理: ImageNet 归一化 + Resize 到 (img_h, img_w)
# transform_train 仅为兼容历史脚本保留, 推理阶段实际只用 transform_test
# 注意:
#   - 训练/推理预处理必须严格一致 (mean/std/Resize 尺寸)
#   - cmship 默认 224x224, 与训练阶段保持一致
# ----------------------------------------------------------------------------
print('==> Loading data..')
# Data loading code
# ImageNet 预训练统计量 (mean/std): 训练/推理必须一致, 否则与权重不匹配会显著掉点
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
# transform_train: 随机裁剪 + 随机翻转 — 仅为兼容历史脚本保留, 推理阶段不会调用
transform_train = transforms.Compose([
    transforms.ToPILImage(),                            # numpy [H, W, 3] uint8 -> PIL.Image
    transforms.RandomCrop((args.img_h,args.img_w)),     # 随机裁剪到 (H, W)
    transforms.RandomHorizontalFlip(),                  # 50% 概率水平翻转
    transforms.ToTensor(),                              # PIL -> [3, H, W] float in [0, 1]
    normalize,                                          # 减均值除方差
])

# 测试 transform: Resize -> ToTensor -> Normalize (无随机增广, 保证可复现)
# 注意: 直接 Resize 到 (img_h, img_w), 不保留 aspect ratio (训练时也是这样)
transform_test = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((args.img_h,args.img_w)),         # 强制缩放到 (H, W)
    transforms.ToTensor(),                              # -> [3, H, W] float
    normalize,                                          # 与训练保持一致的归一化
])

end = time.time()  # 数据加载计时基准 (供 SYSU/RegDB 旧路径打印数据加载耗时使用)


def _filter_ckpt_state_dict(model, ckpt_sd):
    """防御性过滤 checkpoint state_dict 中与模型不匹配的键.

    主要针对 DualExpertHead (sactr_blocks.DualExpertHead) 等辅助分类头:
    其 num_classes 维度依赖于数据集 ID 数, 跨数据集复用 ckpt 时易出现 shape mismatch.
    本函数遍历 ckpt 中所有以 ``dual_expert.`` 前缀开头的张量, 对比模型同名参数的
    shape, 不匹配则从 state_dict 中移除并打印警告 (推理时这些头不被使用, 跳过安全).

    Args:
        model    : 当前已实例化的网络 (nn.Module).
        ckpt_sd  : checkpoint['net'] 形式的 state_dict.
    Returns:
        过滤后的 state_dict (新 dict, 原 ckpt_sd 不被修改).
    """
    model_sd = model.state_dict()
    filtered = {}
    dropped = []
    for k, v in ckpt_sd.items():
        if k.startswith('dual_expert.'):
            if k in model_sd and tuple(model_sd[k].shape) != tuple(v.shape):
                dropped.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
                continue
        filtered[k] = v
    if dropped:
        print('[warning] Dropped DualExpertHead keys due to shape mismatch:')
        for k, ck_shape, m_shape in dropped:
            print('    {} : ckpt {} vs model {}'.format(k, ck_shape, m_shape))
    return filtered


def fliplr(img):
    """水平翻转工具函数.

    Args:
        img (torch.Tensor): 形状 [N, C, H, W] 的 4 维张量.
    Returns:
        torch.Tensor: 沿宽度维 W 翻转后的张量, 形状不变.

    用于 SYSU/RegDB 的 TTA (左右翻转融合); 在 cmship 推理主路径中不调用,
    属于工程辅助代码, 不在专利权利要求范围内.
    """
    '''flip horizontal'''
    # 构造 W 维倒序索引: [W-1, W-2, ..., 0]
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    # index_select 沿第 3 维 (W) 重排实现水平翻转
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def evaluate_cmship_directions():
    """CMShip 多方向跨模态检索评测主流程 (本脚本核心函数).

    实现专利权 10 的「加性集成相似度」推理:
        s(c, g) = ⟨f_base(c), f_base(g)⟩ + ⟨f_bn(c), f_bn(g)⟩ + ⟨f_exp(c), f_exp(g)⟩

    流程:
        1. 遍历每个检索方向 (query_modal -> gallery_modal);
        2. 用 embed_net 分别抽取 query 与 gallery 的三视图嵌入
           (f_base, f_bn, f_exp), 其中 f_exp 通过把邻域样本沿特征维拼接再 ℓ2 归一化构造;
        3. 分别计算三个相似度矩阵并求和, 得到 s(c, g);
        4. 按 shot 配置 (multi/1/3/5/10) 与可选 per-cam 采样进行多次重复评测,
           输出 CMC@Rank-1/5/10、mAP、mINP 与置信区间统计.

    Args: 无 (使用全局 cmship_config, net, args, transform_test).
    Returns: 无 (结果通过 print 打印至日志).
    """
    if cmship_config is None:
        # 安全检查: 顶层必须已经填好 cmship_config, 否则属于编程错误
        raise RuntimeError('CMShip configuration is missing.')
    modal_flag = cmship_config['branch_flags']   # 模态 -> embed_net 分支编号 (1/2)

    # ========================================================================
    # 外层循环: 逐个方向 (query_modal, gallery_modal) 评测
    # 例如 directions = [(vis, nir), (nir, vis)] 时, 会顺序评测两个方向
    # ========================================================================
    for query_modal, gallery_modal in cmship_config['directions']:
        # 仅保留 query 与 gallery 模态都存在的 ID, 否则跳过 (某些 ID 可能只有单模态图像)
        # filter_ids_by_modality 扫描图像根目录, 返回该模态下确实存在图像的 ID 集合
        available_query_ids = set(filter_ids_by_modality(cmship_config['image_root'], query_modal, cmship_config['test_ids']))
        available_gallery_ids = set(filter_ids_by_modality(cmship_config['image_root'], gallery_modal, cmship_config['test_ids']))
        # 取交集: 同时具备 query 与 gallery 模态图像的 ID, 才能进行跨模态匹配
        shared_ids = sorted(available_query_ids & available_gallery_ids)
        # 生成方向标签 (例如 "vis->nir"), 用于日志打印
        direction_label = format_direction(query_modal, gallery_modal)
        if not shared_ids:
            # 该方向没有可评测 ID, 跳过 (例如某模态测试集为空时)
            print(f'[{direction_label}] Skipped (no overlapping identities).')
            continue

        # 构建当前方向的 query / gallery 索引 (路径, label, 摄像头 ID)
        # 返回值含义:
        #   *_img:   List[str], 图像路径
        #   *_label: np.ndarray[int], 身份 ID
        #   *_cam:   np.ndarray[int], 摄像头 ID (用于 per-cam 采样与同摄像头过滤)
        query_img, query_label, query_cam = process_query_cmship(cmship_config['image_root'], query_modal, shared_ids)
        gall_img, gall_label, gall_cam = process_gallery_cmship(cmship_config['image_root'], gallery_modal, shared_ids)

        # 测试 Dataset/Loader: 单模态推理, 不打乱 (shuffle=False) 以保证特征顺序与 label 顺序一致
        gallset = TestData(gall_img, gall_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        queryset = TestData(query_img, query_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        gall_loader = data.DataLoader(gallset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)
        query_loader = data.DataLoader(queryset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)

        net.eval()                # 关闭 dropout / 固定 BN (batch 统计 -> 跑训练均值/方差)
        ngall = len(gall_label)   # gallery 样本总数
        nquery = len(query_label) # query 样本总数

        # ============================================================
        # 专利权 10 三视图加性集成相似度 (P0-2):
        #   s(c, g) = ⟨f_base(c), f_base(g)⟩ + ⟨f_bn(c), f_bn(g)⟩ + ⟨f_exp(c), f_exp(g)⟩
        # 其中 f_exp 为邻域样本 e^(0), e^(1), …, e^(K) 按特征维度顺序拼接 (得到 (K+1)·D 向量)
        # 后再经 ℓ2 归一化得到的扩展嵌入.
        # 当 args.legacy_6way_eval 为 True 时, 回退到旧的 6 槽分块相似度求和方案.
        # ============================================================
        # K+1: ShiftExpand 邻域版本数 (含原图本身); 未启用时退化为 1
        # 例如 net.shift_k=2 时, 每张图会生成 3 个上下文版本 (e^(0), e^(1), e^(2))
        K_plus_1 = (net.shift_k + 1) if net.enable_shift else 1
        if args.legacy_6way_eval:
            # legacy: 把 (feat, feat_att) × 3 段拆成 6 个 D 维特征槽分别匹配
            # 槽数固定 6 (与训练阶段 ShiftExpand K=2 对齐, 即 3 段 × 2 视图)
            gall_feat = [np.zeros((ngall, pool_dim)) for _ in range(6)]
            query_feat = [np.zeros((nquery, pool_dim)) for _ in range(6)]
        else:
            # 严格 3 视图: f_base (D), f_bn (D), f_exp ((K+1)·D) — 形状对应专利权 10
            # 注: 推理时只缓存这三个矩阵, 后续构距与 shot 切片都基于它们
            gall_base = np.zeros((ngall, pool_dim))                  # [ngall, D] - f_base
            gall_bn = np.zeros((ngall, pool_dim))                    # [ngall, D] - f_bn
            gall_exp = np.zeros((ngall, pool_dim * K_plus_1))        # [ngall, (K+1)·D] - f_exp
            query_base = np.zeros((nquery, pool_dim))                # [nquery, D] - f_base
            query_bn = np.zeros((nquery, pool_dim))                  # [nquery, D] - f_bn
            query_exp = np.zeros((nquery, pool_dim * K_plus_1))      # [nquery, (K+1)·D] - f_exp

        def _build_f_exp(feat_exp_raw, batch):
            """构造专利权 10 中的扩展嵌入 f_exp.

            feat_exp_raw 形状为 [(K+1)·B, D], 已逐行 ℓ2 归一化 (来自 model.l2norm).
            将其重排为 [B, (K+1)·D] 后再次整体 ℓ2 归一化, 即得严格意义上的 f_exp.

            Args:
                feat_exp_raw (Tensor): 模型输出的邻域嵌入, 形状 [(K+1)·B, D],
                    按 [chunk0, chunk1, ..., chunkK] 沿 batch 维拼接, 其中
                    chunk0 = e^(0) (原图嵌入), chunk_k = e^(k) (第 k 个 shift).
                batch (int): 本批样本数 B.

            Returns:
                Tensor: 形状 [B, (K+1)·D], 行 ℓ2 归一化后的扩展嵌入 f_exp.
            """
            # 把 [(K+1)·B, D] 沿 batch 维切成 K+1 段, 每段 [B, D]
            chunks = torch.chunk(feat_exp_raw, K_plus_1, dim=0)
            # 取前 batch 个样本 (single-modality 推理时第 1 段即为该模态特征)
            # 沿特征维 (dim=1) 拼接, 得到 [B, (K+1)·D]
            f_exp_cat = torch.cat([c[:batch] for c in chunks], dim=1)  # [B, (K+1)·D]
            # 行 ℓ2 归一化, 得到 f_exp = Norm_ℓ2([e^(0), …, e^(K)])
            return torch.nn.functional.normalize(f_exp_cat, dim=1)

        # ============================================================
        # Gallery 特征抽取: 遍历 gall_loader, 把三视图嵌入写回 numpy 缓冲
        # 对应专利推理路径中 c (candidate) 侧的特征构建
        # ============================================================
        # torch.no_grad: 推理不需要反传, 显存 / 速度更优
        with torch.no_grad():
            ptr = 0   # 写指针, 累计已填入缓冲的样本数
            for input, _ in gall_loader:
                # input: [B, 3, H, W]; 标签在评测时不用 (用全局 gall_label 替代)
                batch = input.size(0)  # 当前批次实际大小 (末批可能 < test-batch)
                # 单模态推理时 input1=input2=input, 第 3 个参数指定模态分支 (1 或 2)
                # embed_net.forward 内部根据 modal flag 选择对应模态分支
                outputs = net(Variable(input.cuda()), Variable(input.cuda()), modal_flag[gallery_modal])
                # 解包: 若启用 ShiftExpand, 返回 (feat, feat_att, feat_exp); 否则 (feat, feat_att)
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    feat, feat_att, feat_exp = outputs   # feat: f_base, feat_att: f_bn, feat_exp: 邻域嵌入
                else:
                    feat, feat_att = outputs            # 旧网络结构 (无 ShiftExpand) 仅返回二元组
                    feat_exp = None

                if args.legacy_6way_eval:
                    # ---- 旧 6 槽路径: 把 feat/feat_att × 3 段写到 6 个槽 ----
                    # feat 的 batch 维形状为 (K+1)·batch (因为 ShiftExpand 会扩展样本数)
                    # 这里按 batch 切片填入 6 个槽 — 注: legacy 严格依赖 K=2 (3 段)
                    gall_feat[0][ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()                # f_base 段 1
                    gall_feat[1][ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()            # f_bn 段 1
                    # 优先用 feat_exp 切段 (与新代码一致), 否则退化用 feat/feat_att
                    src_feat = feat_exp if feat_exp is not None else feat
                    src_att = feat_exp if feat_exp is not None else feat_att
                    # ---- 空切片防御 (Round 3 修复) ----
                    # legacy 6 槽要求 src_feat / src_att 至少含 3·batch 行 (即 K+1>=3 段)
                    # 当 feat_exp is None (shift_enable=False) 或 K_plus_1<3 时,
                    # src_feat[batch:batch*2] / src_feat[batch*2:] 会得到空切片,
                    # 直接赋值到 gall_feat[2..5] 会引发 broadcast 错误.
                    # 修复策略: 检查行数, 不足则用 feat[:batch] 复制填充 (退化为 base 视图).
                    need_rows_seg1 = batch * 2  # src_feat[batch:batch*2] 需要 src_feat.shape[0] >= 2·batch
                    need_rows_seg2 = batch * 3  # src_feat[batch*2:batch*3] 需要 src_feat.shape[0] >= 3·batch
                    if src_feat.shape[0] >= need_rows_seg1 and src_att.shape[0] >= need_rows_seg1:
                        gall_feat[2][ptr:ptr + batch, :] = src_feat[batch:batch * 2].detach().cpu().numpy()   # shift 段 1 (feat 视图)
                        gall_feat[3][ptr:ptr + batch, :] = src_att[batch:batch * 2].detach().cpu().numpy()    # shift 段 1 (att 视图)
                    else:
                        # fallback: 用 base 段填充, 保证形状一致 (退化为 3×f_base+3×f_bn)
                        print(f'[WARN] legacy_6way_eval gallery: src_feat rows={src_feat.shape[0]} < {need_rows_seg1} (need shift seg1); falling back to base view.')
                        gall_feat[2][ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()
                        gall_feat[3][ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()
                    if src_feat.shape[0] >= need_rows_seg2 and src_att.shape[0] >= need_rows_seg2:
                        gall_feat[4][ptr:ptr + batch, :] = src_feat[batch * 2:batch * 3].detach().cpu().numpy()  # shift 段 2 (feat)
                        gall_feat[5][ptr:ptr + batch, :] = src_att[batch * 2:batch * 3].detach().cpu().numpy()   # shift 段 2 (att)
                    else:
                        print(f'[WARN] legacy_6way_eval gallery: src_feat rows={src_feat.shape[0]} < {need_rows_seg2} (need shift seg2); falling back to base view.')
                        gall_feat[4][ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()
                        gall_feat[5][ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()
                else:
                    # ---- 严格 3 视图 (专利权 10): f_base, f_bn, f_exp ----
                    # 只取 batch 前 batch 行 (即原图嵌入, 不含 shift 扩展)
                    gall_base[ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()       # [batch, D]
                    gall_bn[ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()     # [batch, D]
                    if feat_exp is not None:
                        # 拼接 + ℓ2 归一化 -> [batch, (K+1)·D] (调用上面定义的内部函数)
                        f_exp_view = _build_f_exp(feat_exp, batch)
                    else:
                        # 无 ShiftExpand 时, f_exp 退化为 f_base (K+1=1, 单段)
                        f_exp_view = feat[:batch]
                    gall_exp[ptr:ptr + batch, :] = f_exp_view.detach().cpu().numpy()          # [batch, (K+1)·D]
                ptr += batch  # 推进写指针, 准备下一批

        # ============================================================
        # Query 特征抽取: 与 Gallery 同构, 写入 query_* 缓冲
        # 对应专利推理路径中 g (gallery 端 query 入口) 侧特征构建
        # ============================================================
        # Query 侧抽取逻辑与 Gallery 完全对称, 仅 modal flag 不同 (modal_flag[query_modal])
        with torch.no_grad():
            ptr = 0
            for input, _ in query_loader:
                batch = input.size(0)   # 末批可能 < test-batch, 必须用动态 batch
                # 用 query_modal 的分支编号 (区别于 gallery 的分支)
                outputs = net(Variable(input.cuda()), Variable(input.cuda()), modal_flag[query_modal])
                # 同 gallery, 三元组解包
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    feat, feat_att, feat_exp = outputs
                else:
                    feat, feat_att = outputs
                    feat_exp = None

                if args.legacy_6way_eval:
                    # 同 gallery, 6 槽写入
                    query_feat[0][ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()
                    query_feat[1][ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()
                    src_feat = feat_exp if feat_exp is not None else feat
                    src_att = feat_exp if feat_exp is not None else feat_att
                    # ---- 空切片防御 (Round 3 修复, 与 gallery 同步) ----
                    # 当 feat_exp is None 或 K_plus_1<3 时, src_feat/src_att 行数不足以喂满 6 槽,
                    # 必须做行数检查, 否则空切片赋值会触发 ValueError: could not broadcast.
                    need_rows_seg1 = batch * 2
                    need_rows_seg2 = batch * 3
                    if src_feat.shape[0] >= need_rows_seg1 and src_att.shape[0] >= need_rows_seg1:
                        query_feat[2][ptr:ptr + batch, :] = src_feat[batch:batch * 2].detach().cpu().numpy()
                        query_feat[3][ptr:ptr + batch, :] = src_att[batch:batch * 2].detach().cpu().numpy()
                    else:
                        print(f'[WARN] legacy_6way_eval query: src_feat rows={src_feat.shape[0]} < {need_rows_seg1} (need shift seg1); falling back to base view.')
                        query_feat[2][ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()
                        query_feat[3][ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()
                    if src_feat.shape[0] >= need_rows_seg2 and src_att.shape[0] >= need_rows_seg2:
                        query_feat[4][ptr:ptr + batch, :] = src_feat[batch * 2:batch * 3].detach().cpu().numpy()
                        query_feat[5][ptr:ptr + batch, :] = src_att[batch * 2:batch * 3].detach().cpu().numpy()
                    else:
                        print(f'[WARN] legacy_6way_eval query: src_feat rows={src_feat.shape[0]} < {need_rows_seg2} (need shift seg2); falling back to base view.')
                        query_feat[4][ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()
                        query_feat[5][ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()
                else:
                    # 严格 3 视图写入 (与 gallery 完全对称)
                    query_base[ptr:ptr + batch, :] = feat[:batch].detach().cpu().numpy()    # [batch, D]
                    query_bn[ptr:ptr + batch, :] = feat_att[:batch].detach().cpu().numpy()  # [batch, D]
                    if feat_exp is not None:
                        # 拼接 + ℓ2 归一化 -> [batch, (K+1)·D]
                        f_exp_view = _build_f_exp(feat_exp, batch)
                    else:
                        # 无 ShiftExpand 时退化为 f_base
                        f_exp_view = feat[:batch]
                    query_exp[ptr:ptr + batch, :] = f_exp_view.detach().cpu().numpy()       # [batch, (K+1)·D]
                ptr += batch

        # ============================================================
        # 距离矩阵构建: 对应专利权 10 加性集成相似度
        # legacy 路径: 6 槽分别内积再相加 (兼容历史评测口径)
        # 严格 3 视图: 三个视图分别内积, 再相加得到 s(c, g) (即推理目标)
        # ============================================================
        if args.legacy_6way_eval:
            # multi-query 聚合 (off/mean/gem/max) — 6 槽列表整体 pool
            # off: 不聚合, 每张 query 图独立; mean/gem/max: 同 ID 的 query 多张图聚合为一张
            query_feat, query_label, _ = multi_query_pool(
                query_feat, query_label, query_cam, method=args.multi_query, gem_p=args.gem_p)
            nquery = len(query_label)  # 聚合后 query 数量可能 < 原始数量
            # 6 槽分别构距 (向量内积 = 余弦相似度, 因为前面已 ℓ2 归一化), 形状均为 [nquery, ngall]
            dist_mats = [np.matmul(query_feat[i], np.transpose(gall_feat[i])) for i in range(6)]
            dist_fused = None
            if args.fuse_exp_eval:
                # 旧 fuse 路径: 6 槽特征均值后再点积 (与单纯加和不等价, 仅 legacy 复现用)
                # 注: 均值后点积 != 点积后均值, 这两种口径在数值上有差异
                q_fused = sum(query_feat) / 6.0
                g_fused = sum(gall_feat) / 6.0
                dist_fused = np.matmul(q_fused, np.transpose(g_fused))   # [nquery, ngall]
        else:
            # ---- 严格 3 视图加性集成相似度 (专利权 10) ----
            # multi_query_pool 仅在 list 形态下定义, 把三视图打包后 pool, 再解包
            # 这样可以保证 f_base / f_bn / f_exp 三者使用同一份聚合后的 label
            query_base_list = [query_base, query_bn, query_exp]
            query_base_list, query_label, _ = multi_query_pool(
                query_base_list, query_label, query_cam, method=args.multi_query, gem_p=args.gem_p)
            # 解包回三个独立矩阵, 形状可能因聚合而变化
            query_base, query_bn, query_exp = query_base_list[0], query_base_list[1], query_base_list[2]
            nquery = len(query_label)
            # 三视图分别构建距离矩阵, 加和得到 s(c, g)
            # 形状: query_base @ gall_base.T = [nquery, D] @ [D, ngall] = [nquery, ngall]
            dist_base = np.matmul(query_base, np.transpose(gall_base))   # ⟨f_base(c), f_base(g)⟩, [nquery, ngall]
            dist_bn = np.matmul(query_bn, np.transpose(gall_bn))         # ⟨f_bn(c), f_bn(g)⟩, [nquery, ngall]
            dist_exp = np.matmul(query_exp, np.transpose(gall_exp))      # ⟨f_exp(c), f_exp(g)⟩, [nquery, ngall]
            dist_mats = [dist_base, dist_bn, dist_exp]                   # 三视图距离矩阵列表 (待加和)
            dist_fused = None                                            # 非 legacy 路径不使用 fuse

        # ============================================================
        # Gallery 采样与多 shot 评测循环
        # gallery_shot_per_cam>0 时启用 per-(ID, cam) 采样, 重复 gallery_repeats 次取均值并估计 CI
        # ============================================================
        # 是否启用 per-(ID, cam) 采样: gallery_shot_per_cam>0 表示对 gallery 做下采样
        use_gallery_sampling = args.gallery_shot_per_cam > 0
        # 不采样时只跑一次; 采样时跑 gallery_repeats 次, 取均值与 CI
        repeats = args.gallery_repeats if use_gallery_sampling else 1
        shot_order = None    # 首次循环时根据 shot_indices 顺序确定打印顺序
        shot_agg = None      # 累加器: 各 shot 配置的 cmc/mAP/mINP 与重复值列表

        # 打印当前方向的评测概况
        print(f'[{direction_label}] Evaluation (queries: {nquery}, gallery: {len(gall_label)})')
        print(' Shot      | Rank-1 | Rank-5 | Rank-10 |   mAP |  mINP')

        # 多次重复采样循环 (use_gallery_sampling=False 时 repeats=1, 仅跑一次)
        for rep in range(repeats):
            # ---- 1) 采样 gallery 子集索引 ----
            if use_gallery_sampling:
                # 每个 (ID, cam) 抽 k 张, 每次重复换种子 (gallery_seed + rep)
                # sel: np.ndarray[int], 长度 = 唯一 (ID, cam) 数 × k
                sel = sample_gallery_k_per_id_per_cam(
                    gall_label, gall_cam, k=args.gallery_shot_per_cam,
                    seed=args.gallery_seed + rep)
            else:
                sel = np.arange(len(gall_label))  # 不采样: 全 gallery (sel = [0, 1, ..., ngall-1])

            # ---- 2) 在采样子集上汇总最终距离矩阵 (专利权 10 加和) ----
            if dist_fused is not None:
                # legacy fuse 路径: 已是均值点积, 直接按 sel 列切片
                dist_sum = dist_fused[:, sel]                              # [nquery, |sel|]
            else:
                # 严格 3 视图: dist_base + dist_bn + dist_exp (= 加性集成相似度)
                # legacy 6 槽: 6 个分块距离矩阵求和 (历史等价口径)
                # sum(...) 等价于: dist_mats[0][:, sel] + dist_mats[1][:, sel] + ... — 这就是专利权 10 的相似度加和
                dist_sum = sum(mat[:, sel] for mat in dist_mats)           # [nquery, |sel|]
            gall_label_sel = gall_label[sel]     # 对应 sel 的 label 子集
            gall_cam_sel = gall_cam[sel]         # 对应 sel 的 cam 子集

            # ---- 3) 按 shot (1/3/5/10/multi) 构建 gallery 子集索引 ----
            # build_cmship_shot_subsets 返回 OrderedDict[shot_name -> np.ndarray[int]]
            # 例如 {'multi': [...全部...], 1: [每 ID 第 1 张], 3: [每 ID 前 3 张], ...}
            shot_indices = build_cmship_shot_subsets(gall_label_sel, cmship_config['shots'])
            if shot_order is None:
                # 首次构造累加器: 与第一次的 shot 列表顺序一致
                shot_order = list(shot_indices.keys())
                # 每个 shot 维护: 累加的 cmc 曲线/mAP/mINP, 以及每次重复值列表 (用于 std/CI)
                shot_agg = {
                    name: {'cmc': None, 'mAP': 0.0, 'mINP': 0.0,
                           'rank1_list': [], 'mAP_list': [], 'mINP_list': []}
                    for name in shot_order
                }

            # ---- 4) 逐 shot 评测: 取距离子矩阵 -> 可选 id-level 塌缩 -> CMC/mAP/mINP ----
            for shot_name, indices in shot_indices.items():
                # 在已采样过的 dist_sum 基础上, 再次按 shot 子集切列
                dist_subset = dist_sum[:, indices]              # [nquery, |subset|]
                g_label_subset = gall_label_sel[indices]
                g_cam_subset = gall_cam_sel[indices]
                # image-level 不变; id-level 会按 ID 把同 ID gallery 距离塌缩为 1 列
                # 这一步对应专利说明书评测部分的 id-level / image-level 切换
                dist_subset, g_label_subset, g_cam_subset = apply_eval_level(
                    dist_subset, g_label_subset, g_cam_subset, args.eval_level)
                # eval_regdb 输入「越小越优」的距离, 故传 -dist_subset (相似度越大 -> 距离越小)
                # cmc: np.ndarray, Rank-k 曲线; mAP, mINP: 标量
                cmc, mAP, mINP = eval_regdb(-dist_subset, query_label, g_label_subset)
                # 累加多次重复 (rep=0 时 cmc 为 None 直接赋值, 之后加和)
                stats = shot_agg[shot_name]
                if stats['cmc'] is None:
                    stats['cmc'] = cmc
                else:
                    stats['cmc'] += cmc        # 元素级累加, 后续除以 repeats 取均值
                stats['mAP'] += mAP
                stats['mINP'] += mINP
                # 每次重复值单独存储, 用于计算标准差与置信区间
                stats['rank1_list'].append(cmc[0])
                stats['mAP_list'].append(mAP)
                stats['mINP_list'].append(mINP)

        # ============================================================
        # 打印逐 shot 平均指标; 若启用采样则附加标准差/置信区间
        # ============================================================
        # 按 shot_order (首次构造顺序) 输出指标, 保证多方向之间格式一致
        for shot_name in shot_order:
            shot_data = shot_agg[shot_name]
            cmc = shot_data['cmc'] / repeats        # 平均 CMC 曲线 (元素级除法)
            mAP = shot_data['mAP'] / repeats        # 平均 mAP
            mINP = shot_data['mINP'] / repeats      # 平均 mINP
            # 'multi' 是字符串, 其余 shot_name 是 int; 显示时统一映射为 'multi-shot' / '1' / '3' / ...
            disp = 'multi-shot' if shot_name == 'multi' else shot_name
            # 取 Rank-1/5/10 (长度不足时退化为末位值, 防止 IndexError)
            rank1 = cmc[0] if len(cmc) > 0 else 0
            rank5 = cmc[4] if len(cmc) > 4 else cmc[-1]
            rank10 = cmc[9] if len(cmc) > 9 else cmc[-1]
            # 格式化输出, % 输出保留 2 位小数
            print(f' {disp:<9}| {rank1:6.2%} | {rank5:6.2%} | {rank10:7.2%} | {mAP:6.2%} | {mINP:6.2%}')
            if use_gallery_sampling:
                # 仅采样场景才有重复值, 输出 std / 95% CI 估计
                def _stats(arr):
                    """计算样本标准差与 95% CI 半宽 (1.96 σ / √n).

                    Args:
                        arr (list/array): 多次重复评测的指标值.
                    Returns:
                        Tuple[float, float]: (std, ci_half_width); 样本数<=1 时返回 (0, 0).
                    """
                    arr = np.array(arr, dtype=np.float64)
                    if arr.size <= 1:
                        # 样本数不足以计算 ddof=1 标准差, 返回 0
                        return 0.0, 0.0
                    std = arr.std(ddof=1)              # 样本标准差 (n-1 自由度)
                    ci = 1.96 * std / np.sqrt(arr.size)  # 95% 双侧 CI 半宽
                    return std, ci
                # 分别对 Rank-1 与 mAP 求统计量
                r_std, r_ci = _stats(shot_data['rank1_list'])
                map_std, map_ci = _stats(shot_data['mAP_list'])
                print('    Stats: Rank-1 std={:.2f}% CI={:.2f}% | mAP std={:.2f}% CI={:.2f}%'
                      .format(r_std * 100, r_ci * 100, map_std * 100, map_ci * 100))
        # 评测配置回显, 便于日志中追溯每次跑的设置
        # gallery_pool_label 区分三种 gallery 池子构造方式: id_cam / id / none
        gallery_pool_label = 'id_cam' if args.gallery_shot_per_cam > 0 else ('id' if args.eval_level == 'id' else 'none')
        print('Config: ShotPerCam={} MultiQuery={} GalleryPool={} EvalLevel={} Repeats={} Seed={}'
              .format(args.gallery_shot_per_cam, args.multi_query, gallery_pool_label,
                      args.eval_level, repeats, args.gallery_seed))

def extract_gall_feat(gall_loader):
    """SYSU/RegDB 旧路径的 Gallery 6 槽特征抽取 (含左右翻转 TTA).

    Args:
        gall_loader (DataLoader): gallery 测试集 DataLoader.
    Returns:
        Tuple[np.ndarray, ...]: 6 个 [ngall, pool_dim] 特征矩阵 (gall_feat1..6),
            分别对应 (feat, feat_att) × ShiftExpand 3 段拼接.

    注: cmship 推理主路径不调用本函数, 仅 SYSU/RegDB 分支使用.
    这里保留旧的「翻转 TTA + 6 槽分块」逻辑, 不在专利权利要求范围内, 属工程辅助代码.
    """
    net.eval()                  # 切换到推理模式
    print ('Extracting Gallery Feature...')
    start = time.time()         # 计时开始
    ptr = 0                     # 写指针
    # 6 个槽: (feat, feat_att) × 3 个 ShiftExpand 段 (K=2, K+1=3)
    # 槽 1, 3, 5: feat (f_base 视图); 槽 2, 4, 6: feat_att (f_bn 视图)
    gall_feat1 = np.zeros((ngall, pool_dim))   # [ngall, D] - feat 段 1 (原图)
    gall_feat2 = np.zeros((ngall, pool_dim))   # [ngall, D] - feat_att 段 1 (原图)
    gall_feat3 = np.zeros((ngall, pool_dim))   # [ngall, D] - feat 段 2 (shift 1)
    gall_feat4 = np.zeros((ngall, pool_dim))   # [ngall, D] - feat_att 段 2 (shift 1)
    gall_feat5 = np.zeros((ngall, pool_dim))   # [ngall, D] - feat 段 3 (shift 2)
    gall_feat6 = np.zeros((ngall, pool_dim))   # [ngall, D] - feat_att 段 3 (shift 2)
    with torch.no_grad():
        for batch_idx, (input, label) in enumerate(gall_loader):
            batch_num = input.size(0)                    # 当前批次大小
            input1 = Variable(input.cuda())              # 原图
            input2 = Variable(fliplr(input).cuda())      # 水平翻转, 用于 TTA
            # 分别前向: 原图与翻转图. test_mode[0] 指定 gallery 端的模态分支
            feat_pool1, feat_fc1 = net(input1, input1, test_mode[0])
            feat_pool2, feat_fc2 = net(input2, input2, test_mode[0])
            # TTA: 原图 + 翻转特征相加 (相当于均值池化的双视图融合, 无除以 2 只是不归一化)
            feat = feat_pool1 + feat_pool2               # [(K+1)·batch, D]
            feat_att = feat_fc1 + feat_fc2               # [(K+1)·batch, D]
            # 把每段 batch_num 区间分别写到 6 个槽 (按 ShiftExpand 段切片)
            gall_feat1[ptr:ptr + batch_num, :] = feat[:batch_num].detach().cpu().numpy()
            gall_feat2[ptr:ptr + batch_num, :] = feat_att[:batch_num].detach().cpu().numpy()
            gall_feat3[ptr:ptr + batch_num, :] = feat[batch_num:batch_num*2].detach().cpu().numpy()
            gall_feat4[ptr:ptr + batch_num, :] = feat_att[batch_num:batch_num*2].detach().cpu().numpy()
            gall_feat5[ptr:ptr + batch_num, :] = feat[batch_num*2:].detach().cpu().numpy()
            gall_feat6[ptr:ptr + batch_num, :] = feat_att[batch_num*2:].detach().cpu().numpy()
            ptr = ptr + batch_num    # 推进写指针
    print('Extracting Time:\t {:.3f}'.format(time.time()-start))   # 打印总耗时
    return gall_feat1, gall_feat2, gall_feat3, gall_feat4, gall_feat5, gall_feat6

def extract_query_feat(query_loader):
    """SYSU/RegDB 旧路径的 Query 6 槽特征抽取 (含左右翻转 TTA).

    Args:
        query_loader (DataLoader): query 测试集 DataLoader.
    Returns:
        Tuple[np.ndarray, ...]: 6 个 [nquery, pool_dim] 特征矩阵.

    与 extract_gall_feat 同构, 仅模态分支 test_mode[1] 不同 (query 端模态).
    cmship 推理主路径不调用, 不在专利权利要求范围内, 属工程辅助代码.
    """
    net.eval()                  # 切换到推理模式
    print ('Extracting Query Feature...')
    start = time.time()         # 计时开始
    ptr = 0                     # 写指针
    # 6 个槽, 与 extract_gall_feat 完全对称
    query_feat1 = np.zeros((nquery, pool_dim))   # [nquery, D] - feat 段 1
    query_feat2 = np.zeros((nquery, pool_dim))   # [nquery, D] - feat_att 段 1
    query_feat3 = np.zeros((nquery, pool_dim))   # [nquery, D] - feat 段 2
    query_feat4 = np.zeros((nquery, pool_dim))   # [nquery, D] - feat_att 段 2
    query_feat5 = np.zeros((nquery, pool_dim))   # [nquery, D] - feat 段 3
    query_feat6 = np.zeros((nquery, pool_dim))   # [nquery, D] - feat_att 段 3
    with torch.no_grad():
        for batch_idx, (input, label) in enumerate(query_loader):
            batch_num = input.size(0)                  # 当前批次大小
            input1 = Variable(input.cuda())            # 原图
            input2 = Variable(fliplr(input).cuda())    # 翻转 TTA
            # test_mode[1] 指定 query 端的模态分支 (与 gallery 端 test_mode[0] 区别)
            feat_pool1, feat_fc1 = net(input1, input1, test_mode[1])
            feat_pool2, feat_fc2 = net(input2, input2, test_mode[1])
            # TTA 融合: 原图 + 翻转
            feat = feat_pool1 + feat_pool2             # [(K+1)·batch, D]
            feat_att = feat_fc1 + feat_fc2             # [(K+1)·batch, D]
            # 6 槽切片写入 (按 ShiftExpand 段切片)
            query_feat1[ptr:ptr + batch_num, :] = feat[:batch_num].detach().cpu().numpy()
            query_feat2[ptr:ptr + batch_num, :] = feat_att[:batch_num].detach().cpu().numpy()
            query_feat3[ptr:ptr + batch_num, :] = feat[batch_num:batch_num*2].detach().cpu().numpy()
            query_feat4[ptr:ptr + batch_num, :] = feat_att[batch_num:batch_num*2].detach().cpu().numpy()
            query_feat5[ptr:ptr + batch_num, :] = feat[batch_num*2:].detach().cpu().numpy()
            query_feat6[ptr:ptr + batch_num, :] = feat_att[batch_num*2:].detach().cpu().numpy()
            ptr = ptr + batch_num   # 推进写指针
    print('Extracting Time:\t {:.3f}'.format(time.time()-start))
    return query_feat1, query_feat2, query_feat3, query_feat4, query_feat5, query_feat6

# ============================================================================
# 推理入口分发: 根据 dataset 选择路径
#   - cmship (本专利): 加载 checkpoint -> evaluate_cmship_directions -> 退出
#   - sysu / regdb: 历史路径, 仅保留接口, 不在专利权利要求范围内 (内含 RuntimeError 断言)
# ============================================================================
if dataset == 'cmship':
    # ========== CMShip 路径 (专利权 1 完整推理 + 权 10 加性集成相似度) ==========
    print('==> Resuming from checkpoint..')
    # ---- 加载训练好的 SACTR checkpoint ----
    if len(args.resume) > 0:
        # 支持绝对路径 / 相对 model_path 的两种 resume 写法
        # 绝对路径: 直接使用; 相对路径: 拼接 checkpoint_path
        model_path = args.resume if os.path.isabs(args.resume) else os.path.join(checkpoint_path, args.resume)
        if os.path.isfile(model_path):
            print('==> loading checkpoint {}'.format(model_path))
            # checkpoint 字典格式: {'net': state_dict, 'epoch': int, ...}
            checkpoint = torch.load(model_path)
            # 防御性过滤: 移除与模型 shape 不匹配的 dual_expert.* 键
            ckpt_sd = _filter_ckpt_state_dict(net, checkpoint['net'])
            # strict=False: 允许 head/辅助子模块结构差异 (兼容不同训练版本)
            # missing: 模型中存在但 ckpt 中缺失的 key; unexpected: ckpt 中多余的 key
            missing, unexpected = net.load_state_dict(ckpt_sd, strict=False)
            if missing:
                # 通常是 classifier 头维度变化导致, 打印警告以便排查
                print('[warning] Missing keys (ignored):', missing)
            if unexpected:
                # 通常是旧版本的辅助模块, 推理时不需要
                print('[warning] Unexpected keys (ignored):', unexpected)
            print('==> loaded checkpoint {} (epoch {})'
                  .format(args.resume, checkpoint['epoch']))
        else:
            # checkpoint 文件不存在: 必须报错, 不能让评测在随机初始化的模型上跑
            raise FileNotFoundError('==> no checkpoint found at {}'.format(args.resume))
    # 执行专利权 10 多方向评测主流程 (本脚本核心)
    evaluate_cmship_directions()
    sys.exit(0)   # cmship 路径执行完毕直接退出, 不进入下面的 sysu/regdb 分支

elif dataset == 'sysu':
    # ============================================================================
    # SYSU-MM01 旧路径: 非专利权利要求范围, 仅作历史参考实现
    # 实际触发会因 process_query_sysu 未导入而 RuntimeError, 不会执行后续逻辑
    # 此分支保留是为了兼容历史评测脚本, 不影响 cmship 推理路径
    # ============================================================================
    print('==> Resuming from checkpoint..')
    if len(args.resume) > 0:
        # 与 cmship 路径相同的 checkpoint 加载逻辑 (路径解析 + strict=False 加载)
        model_path = args.resume if os.path.isabs(args.resume) else os.path.join(checkpoint_path, args.resume)
        if os.path.isfile(model_path):
            print('==> loading checkpoint {}'.format(model_path))
            checkpoint = torch.load(model_path)
            # 防御性过滤: 移除与模型 shape 不匹配的 dual_expert.* 键
            ckpt_sd = _filter_ckpt_state_dict(net, checkpoint['net'])
            missing, unexpected = net.load_state_dict(ckpt_sd, strict=False)
            if missing:
                print('[warning] Missing keys (ignored):', missing)
            if unexpected:
                print('[warning] Unexpected keys (ignored):', unexpected)
            print('==> loaded checkpoint {} (epoch {})'
                  .format(args.resume, checkpoint['epoch']))
        else:
            # 注意: SYSU 路径下 checkpoint 缺失只打印不抛错 (历史行为)
            print('==> no checkpoint found at {}'.format(args.resume))

    # testing set
    # 本精简版未导入 process_query_sysu, 显式抛错以避免误用
    # 工程辅助 / 死代码标注: 非权利要求范围 (仅 SYSU-MM01 旧评测路径)
    raise RuntimeError('process_query_sysu is not supported in cmship-only version')

    # ---- 以下为死代码 (上 raise 后不可达), 仅保留供历史参考 ----
    # 非权利要求范围 (SYSU-MM01 旧路径), 此处保留原始实现注释以便对比
    nquery = len(query_label)      # query 样本总数
    ngall = len(gall_label)        # gallery 样本总数
    # 打印数据集统计 (Person Re-ID 经典输出格式)
    print("Dataset statistics:")
    print("  ------------------------------")
    print("  subset   | # ids | # images")
    print("  ------------------------------")
    print("  query    | {:5d} | {:8d}".format(len(np.unique(query_label)), nquery))
    print("  gallery  | {:5d} | {:8d}".format(len(np.unique(gall_label)), ngall))
    print("  ------------------------------")

    # 构建 query DataLoader (与 cmship 路径相同的接口)
    queryset = TestData(query_img, query_label, transform=transform_test, img_size=(args.img_w, args.img_h))
    query_loader = data.DataLoader(queryset, batch_size=args.test_batch, shuffle=False, num_workers=4)
    print('Data Loading Time:\t {:.3f}'.format(time.time() - end))

    # SYSU 旧路径: 6 槽特征 -> multi_query_pool 聚合
    # 调用 extract_query_feat 得到 (qf1..qf6), 转为 list 以便 multi_query_pool 处理
    query_feat_list = list(extract_query_feat(query_loader))
    # multi-query 聚合: 同 ID 的多张图按 mean/gem/max 池化为一张
    query_feat_list, query_label, query_cam = multi_query_pool(
        query_feat_list, query_label, query_cam, method=args.multi_query, gem_p=args.gem_p)
    # 解包回 6 个独立特征矩阵
    query_feat1, query_feat2, query_feat3, query_feat4, query_feat5, query_feat6 = query_feat_list
    nquery = len(query_label)      # 聚合后 query 数量
    # SYSU 评测做 10 次 trial (gallery 每次随机采样), 取平均
    for trial in range(10):
        # 工程辅助 / 死代码标注: 非权利要求范围 (process_gallery_sysu 已移除)
        raise RuntimeError('process_gallery_sysu is not supported in cmship-only version')

        # 每次 trial 重新采样 gallery (SYSU 多 trial 标准评测)
        trial_gallset = TestData(gall_img, gall_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        trial_gall_loader = data.DataLoader(trial_gallset, batch_size=args.test_batch, shuffle=False, num_workers=4)

        # 抽取 6 槽 gallery 特征 (含翻转 TTA)
        gall_feat1, gall_feat2, gall_feat3, gall_feat4, gall_feat5, gall_feat6 = extract_gall_feat(trial_gall_loader)

        # 6 槽分别内积构成 6 个相似度矩阵 (因特征已 ℓ2 归一化, 内积即余弦相似度)
        distmat1 = np.matmul(query_feat1, np.transpose(gall_feat1))   # [nquery, ngall]
        distmat2 = np.matmul(query_feat2, np.transpose(gall_feat2))
        distmat3 = np.matmul(query_feat3, np.transpose(gall_feat3))
        distmat4 = np.matmul(query_feat4, np.transpose(gall_feat4))
        distmat5 = np.matmul(query_feat5, np.transpose(gall_feat5))
        distmat6 = np.matmul(query_feat6, np.transpose(gall_feat6))
        if args.fuse_exp_eval:
            # legacy 融合: 6 槽均值后点积 (非加和, 仅 legacy 复现)
            q_fused = (query_feat1 + query_feat2 + query_feat3 + query_feat4 + query_feat5 + query_feat6) / 6.0
            g_fused = (gall_feat1 + gall_feat2 + gall_feat3 + gall_feat4 + gall_feat5 + gall_feat6) / 6.0
            dist_fused = np.matmul(q_fused, np.transpose(g_fused))     # [nquery, ngall]
        else:
            dist_fused = None
        if not args.tvsearch:
            # 反向检索 (gallery->query): 距离矩阵转置, 形状变为 [ngall, nquery]
            distmat1 = distmat1.transpose()
            distmat2 = distmat2.transpose()
            distmat3 = distmat3.transpose()
            distmat4 = distmat4.transpose()
            distmat5 = distmat5.transpose()
            distmat6 = distmat6.transpose()
        a = 0.1   # 混合系数: feat 视图占 a, feat_att 视图占 (1-a)
        if dist_fused is not None and not args.tvsearch:
            # legacy fuse + 反向: 直接复用 dist_fused
            distmat7 = dist_fused
            distmat8 = dist_fused
        else:
            # distmat7: 等权加和 (6 槽直接相加); distmat8: feat / feat_att 加权混合
            # 这两种是 SYSU 历史评测的两种 ensemble 方式
            distmat7 = distmat1 + distmat3 + distmat5 + distmat2 + distmat4 + distmat6
            distmat8 = a * (distmat1 + distmat3 + distmat5) + (1 - a) * (distmat2 + distmat4 + distmat6)
        def collapse(dist):
            """按 args.eval_level 把距离矩阵塌缩到 image/id 级别 (SYSU 局部辅助函数).

            Args:
                dist (np.ndarray): 距离矩阵, 形状 [nquery, ngall].
            Returns:
                Tuple[np.ndarray, np.ndarray, np.ndarray]: 塌缩后的 (dist, gall_label, gall_cam).
            """
            return apply_eval_level(dist, gall_label, gall_cam, args.eval_level)
        # 对几个关键距离矩阵分别塌缩 (image/id-level 切换)
        distmat1_e, gall_label_eval, gall_cam_eval = collapse(distmat1)
        distmat2_e, _, _ = collapse(distmat2)
        distmat7_e, _, _ = collapse(distmat7)
        distmat8_e, _, _ = collapse(distmat8)

        # eval_sysu 输入「越小越优」的距离, 故传 -dist (相似度取负)
        cmc7, mAP7, mINP7 = eval_sysu(-distmat7_e, query_label, gall_label_eval, query_cam, gall_cam_eval)
        cmc8, mAP8, mINP8 = eval_sysu(-distmat8_e, query_label, gall_label_eval, query_cam, gall_cam_eval)
        if trial == 0:
            # 第一次试验: 初始化 10-trial 累加器
            all_cmc7 = cmc7
            all_mAP7 = mAP7
            all_mINP7 = mINP7

            all_cmc8 = cmc8
            all_mAP8 = mAP8
            all_mINP8 = mINP8

        else:
            # 后续试验: 累加进累加器
            all_cmc7 = all_cmc7 + cmc7
            all_mAP7 = all_mAP7 + mAP7
            all_mINP7 = all_mINP7 + mINP7

            all_cmc8 = all_cmc8 + cmc8
            all_mAP8 = all_mAP8 + mAP8
            all_mINP8 = all_mINP8 + mINP8

        # 当前 trial 的指标输出 (Rank-1/5/10/20 + mAP + mINP)
        print('Test Trial: {}'.format(trial))
        print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
            cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7))
        print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
            cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8))

elif dataset == 'regdb':
    # ============================================================================
    # RegDB 旧路径: 非专利权利要求范围, 仅保留作为参考实现
    # 10 个 trial 取平均, 仍走 6 槽距离矩阵加和
    # 每个 trial 对应一份独立 checkpoint (按官方 split 划分)
    # ============================================================================
    for trial in range(10):
        test_trial = trial +1     # RegDB trial 从 1 开始计数 (而不是 0)
        # 每个 trial 对应一个独立 checkpoint (训练时每个 split 单独训一份模型)
        model_path = checkpoint_path + 'regdb_agw_p4_n6_lr_0.1_seed_0_trial_{}_best.t'.format(test_trial)
        if os.path.isfile(model_path):
            print('==> loading checkpoint {}'.format(args.resume))
            checkpoint = torch.load(model_path)
            # 防御性过滤: 移除与模型 shape 不匹配的 dual_expert.* 键
            ckpt_sd = _filter_ckpt_state_dict(net, checkpoint['net'])
            # strict=False: 容许结构差异 (与 cmship/sysu 一致)
            missing, unexpected = net.load_state_dict(ckpt_sd, strict=False)
            if missing:
                print('[warning] Missing keys (ignored):', missing)
            if unexpected:
                print('[warning] Unexpected keys (ignored):', unexpected)

        # training set
        # RegDB 训练集 (仅用于生成 ID 索引, 评测不依赖)
        # 注: 当前精简版中 RegDBData/GenIdx 未导入, 实际触达会 NameError (历史代码保留)
        trainset = RegDBData(data_path, test_trial, transform=transform_train)
        # generate the idx of each person identity
        # color_pos: 每个 ID 对应的可见光样本索引; thermal_pos: 红外样本索引
        color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)

        # testing set
        # 默认 query=thermal, gallery=visible (后续按 tvsearch 决定是否转置距离)
        # process_test_regdb 返回 (image_list, label_list)
        query_img, query_label = process_test_regdb(data_path, trial=test_trial, modal='thermal')
        gall_img, gall_label = process_test_regdb(data_path, trial=test_trial, modal='visible')

        # 构建 gallery DataLoader
        gallset = TestData(gall_img, gall_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        gall_loader = data.DataLoader(gallset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)

        # 构建 query DataLoader
        queryset = TestData(query_img, query_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        query_loader = data.DataLoader(queryset, batch_size=args.test_batch, shuffle=False, num_workers=4)
        print('Data Loading Time:\t {:.3f}'.format(time.time() - end))

        # 6 槽 query 特征 + multi-query 聚合
        # RegDB 无 cam 维度, 故 multi_query_pool 第 3 个参数传 None
        query_feat_list = list(extract_query_feat(query_loader))
        query_feat_list, query_label, _ = multi_query_pool(
            query_feat_list, query_label, None, method=args.multi_query, gem_p=args.gem_p)
        query_feat1, query_feat2, query_feat3, query_feat4, query_feat5, query_feat6 = query_feat_list
        nquery = len(query_label)
        ngall = len(gall_label)

        # 抽取 6 槽 gallery 特征 (含翻转 TTA)
        gall_feat1, gall_feat2, gall_feat3, gall_feat4, gall_feat5, gall_feat6 = extract_gall_feat(gall_loader)

        if args.tvsearch:
            # thermal -> visible 检索: distmat[i,j] = ⟨query_i, gall_j⟩
            # 即 query=thermal 行向量与 gall=visible 行向量逐对内积
            distmat1 = np.matmul(query_feat1, np.transpose(gall_feat1))   # [nquery, ngall]
            distmat2 = np.matmul(query_feat2, np.transpose(gall_feat2))
            distmat3 = np.matmul(query_feat3, np.transpose(gall_feat3))
            distmat4 = np.matmul(query_feat4, np.transpose(gall_feat4))
            distmat5 = np.matmul(query_feat5, np.transpose(gall_feat5))
            distmat6 = np.matmul(query_feat6, np.transpose(gall_feat6))
            # legacy fuse: 6 槽均值再点积
            dist_fused = (np.matmul((query_feat1 + query_feat2 + query_feat3 + query_feat4 + query_feat5 + query_feat6) / 6.0,
                                    np.transpose((gall_feat1 + gall_feat2 + gall_feat3 + gall_feat4 + gall_feat5 + gall_feat6) / 6.0))
                          if args.fuse_exp_eval else None)
        else:
            # visible -> thermal 检索: 先以 gall 为行计算, 再转置等价
            # 这种写法是历史遗留 (本质上等价于 query @ gall.T 再转置)
            distmat1 = np.matmul(gall_feat1, np.transpose(query_feat1))
            distmat2 = np.matmul(gall_feat2, np.transpose(query_feat2))
            distmat3 = np.matmul(gall_feat3, np.transpose(query_feat3))
            distmat4 = np.matmul(gall_feat4, np.transpose(query_feat4))
            distmat5 = np.matmul(gall_feat5, np.transpose(query_feat5))
            distmat6 = np.matmul(gall_feat6, np.transpose(query_feat6))
            # 转置使形状统一为 [nquery, ngall]
            distmat1 = distmat1.transpose()
            distmat2 = distmat2.transpose()
            distmat3 = distmat3.transpose()
            distmat4 = distmat4.transpose()
            distmat5 = distmat5.transpose()
            distmat6 = distmat6.transpose()
            # legacy fuse (visible->thermal): 同上, 先 gall @ query.T 再转置
            dist_fused = (np.matmul((gall_feat1 + gall_feat2 + gall_feat3 + gall_feat4 + gall_feat5 + gall_feat6) / 6.0,
                                    np.transpose((query_feat1 + query_feat2 + query_feat3 + query_feat4 + query_feat5 + query_feat6) / 6.0)).transpose()
                          if args.fuse_exp_eval else None)
        a = 0.1   # 混合系数 (与 SYSU 分支保持一致)
        if dist_fused is not None:
            # legacy fuse 路径
            distmat7 = dist_fused
            distmat8 = dist_fused
        else:
            # 与 SYSU 相同: 等权加和 + 加权混合
            distmat7 = distmat1 + distmat3 + distmat5 + distmat2 + distmat4 + distmat6   # 等权加和
            distmat8 = a * (distmat1 + distmat3 + distmat5) + (1 - a) * (distmat2 + distmat4 + distmat6)   # 加权混合

        # 按 eval_level 塌缩 (RegDB 无 cam, 故传 None)
        # image-level: 距离矩阵原样; id-level: 同 ID gallery 距离塌缩为 1 列
        distmat7_e, _, _ = apply_eval_level(distmat7, gall_label, None, args.eval_level)
        distmat8_e, gall_label_eval, _ = apply_eval_level(distmat8, gall_label, None, args.eval_level)
        # 取负: eval_regdb 输入「越小越优」的距离
        cmc7, mAP7, mINP7 = eval_regdb(-distmat7_e, query_label, gall_label_eval)
        cmc8, mAP8, mINP8 = eval_regdb(-distmat8_e, query_label, gall_label_eval)

        if trial == 0:
            # 初始化 10-trial 累加器 (与 SYSU 路径相同)
            all_cmc7 = cmc7
            all_mAP7 = mAP7
            all_mINP7 = mINP7

            all_cmc8 = cmc8
            all_mAP8 = mAP8
            all_mINP8 = mINP8

        else:
            # 累加 (后续除以 10 取平均)
            all_cmc7 = all_cmc7 + cmc7
            all_mAP7 = all_mAP7 + mAP7
            all_mINP7 = all_mINP7 + mINP7

            all_cmc8 = all_cmc8 + cmc8
            all_mAP8 = all_mAP8 + mAP8
            all_mINP8 = all_mINP8 + mINP8

        # 当前 trial 指标输出
        print('Test Trial: {}'.format(trial))
        print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
            cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7))
        print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
            cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8))

# ============================================================================
# 10-trial 平均结果输出 (仅 SYSU/RegDB 旧路径触达; cmship 已在前面 sys.exit 退出)
# 非权利要求范围, 工程辅助输出 (这段代码在 cmship 路径下不会执行)
# ============================================================================
# 等权加和 (distmat7) 的 10-trial 平均
cmc7 = all_cmc7 / 10
mAP7 = all_mAP7 / 10
mINP7 = all_mINP7 / 10

# 加权混合 (distmat8) 的 10-trial 平均
cmc8 = all_cmc8 / 10
mAP8 = all_mAP8 / 10
mINP8 = all_mINP8 / 10

# 打印两组 ensemble 方式的最终平均指标
print('All Average:')
print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
    cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7))
print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
    cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8))
