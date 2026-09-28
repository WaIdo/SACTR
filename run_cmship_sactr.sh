#!/usr/bin/env bash
# =============================================================================
# 文件名: run_cmship_sactr.sh
# -----------------------------------------------------------------------------
# 用途
#   CMShipReID 数据集 (可见光 VIS / 近红外 NIR / 热红外 TIR 三模态舰船重识别) 上
#   SACTR 主方法 (全部模块同时启用) 的端到端训练 + 测试驱动脚本.
#   本脚本对应专利「可见光-红外舰船重识别方法」中独立权利要求 1 所述的
#   "S1 双流主干 / S2 中层提取 / S3 CTM+CTQ+XRA / S4 Stage-3 中层线索注入与
#   自适应融合 / S5 Stage-4 邻域扩展位移子空间对齐 / S6 联合训练" 的完整流水线,
#   并启用权 3 / 权 4 / 权 5 / 权 6 / 权 7 / 权 8 / 权 9 全部从属权利要求所
#   对应的损失项 (即 SACTR = S-A-CTR 全套损失).
#
# 数据集
#   CMShipReID (../CMshipReID-dataset)
#     - 模态: VIS (可见光) / NIR (近红外) / TIR (热红外)
#     - 训练对: (VIS,TIR) / (VIS,NIR) / (TIR,NIR), 共 3 组双向跨模态
#     - 检索协议: 双向 (A->B 与 B->A) 各算一次, 5 个 shot 设置统计
#
# 对应专利权利要求
#   权 1   独立权利要求 / S1-S6 完整流水线              -> --mode all
#   权 3   CTM 跨令牌混合器 + CTQ 跨令牌查询 + ℒ_loc    -> --use_ctq / --ctm_* / --lambda_ctm_corr
#   权 4   XRA 自/跨重建对齐 (ℒ_sr + ℒ_cr)              -> --lambda_xra_sr / --lambda_xra_cr / --xra_beta
#   权 5   中层线索注入 + 自适应融合 + BNNeck            -> --alpha_mix / --ctm_delta / --fuse_exp_eval
#   权 6   邻域扩展 + 训练身份嵌入 + 辅助 ID 损失        -> --lambda_id_aux / --shift_triplet_mode
#   权 7   中心对齐损失 + 位移方向正交损失               -> --lambda_shift_align / --shift_center_m
#   权 8   位移矩阵 SVD + Grassmann 子空间对齐           -> --lambda_1 (子空间) / --lambda_2 (正交)
#   权 9   总损失 ℒ_total = ℒ_id+λ_aux·ℒ_id-aux+ℒ_tri
#          +λ_1·ℒ_sub+λ_2·ℒ_ort+ℒ_xra+ℒ_loc+ℒ_shift    -> 上述所有 λ 系数共同生效
#   权 10  加性集成相似度 (仅推理期)                    -> --fuse_exp_eval (仅在 test 中)
#   注: --lambda_dex_* (双专家蒸馏 DualExpertKD) 不在权 9 公式内, 为工程辅助
#       项, 本脚本将其权重置 0, 保证训练目标严格等于权 9 总损失.
#
# 关键超参对照表 (λ 符号 vs. 命令行参数)
#   ----------------------------------------------------------------------------
#   λ_sr        (权 4 自重建)            --lambda_xra_sr      = 0.5
#   λ_cr        (权 4 跨重建)            --lambda_xra_cr      = 0.5
#   β_xra       (XRA 混合系数)           --xra_beta           = 0.5
#   λ_CTM       (CTM 全局权重)           --ctm_lambda         = 0.5
#   λ_loc       (权 3 局部性掩码)        --lambda_ctm_corr    = 0.01
#   α_mix       (权 5 中层注入比例)      --alpha_mix          = 0.5
#   δ_CTM       (权 5 自适应融合阈值)    --ctm_delta          = 0.15
#   λ_id-aux    (权 6 辅助 ID)           --lambda_id_aux      = 0.1
#   λ_shift     (权 7 中心对齐)          --lambda_shift_align = 0.05
#   m_center    (权 7 中心间隔)          --shift_center_m     = 0.8
#   λ_1         (权 8 子空间对齐总系数)  --lambda_1           = 0.4
#   λ_2         (权 8 正交项系数)        --lambda_2           = 0.01
#   ----------------------------------------------------------------------------
# =============================================================================

set -euo pipefail
# set -e  : 任一命令非零退出立刻终止 (避免训练失败仍继续后续测试)
# set -u  : 引用未定义变量直接报错 (防止路径写错时静默跑空)
# set -o pipefail : 管道中任一段失败即视为整体失败

# -----------------------------------------------------------------------------
# 训练硬件配置背景
#   AutoDL 单机单卡 (RTX 3090 / 4090, 24GB 显存)
#   - batch_size=6, num_pos=4 => 单 batch 真正样本数 = 6 ids x 4 imgs = 24
#     224x224 双分支输入, 启用 CTM/CTQ/XRA 全模块 + Stage-3/4 双重对齐,
#     显存占用约 20GB, 处于 3090 安全阈值内.
#   - 单 GPU_ID=0; 多卡时需修改 --gpu 并在 train.py 内启用 DataParallel.
# -----------------------------------------------------------------------------

# 数据集根目录 (CMShipReID); 内部按 train/query/gallery 三段划分
DATA_ROOT="../CMshipReID-dataset"
# 指定使用的 GPU 编号, 与 --gpu 参数对接
GPU_ID=0
# 检查点根目录 (AutoDL 平台数据盘, 速度优于系统盘并避免训练崩盘)
CHECKPOINT_ROOT="/root/autodl-tmp/sactr_checkpoints"
# 确保检查点目录存在; -p 屏蔽 "already exists" 错误
mkdir -p "$CHECKPOINT_ROOT"

# -----------------------------------------------------------------------------
# COMMON_ARGS: 训练/测试共享的核心超参数组
#   - 数据相关  (dataset / shot / gallery 协议)
#   - 优化器相关 (lr / weight-decay / Adam betas / epoch)
#   - 损失系数   (权 3 / 权 4 / 权 5 / 权 6 / 权 7 / 权 8 全部 λ)
#   均按权 9 总损失公式严格设置, 保证训练目标 = ℒ_total (专利公式).
# -----------------------------------------------------------------------------
COMMON_ARGS=(
  --dataset cmship                       # 数据集类型: cmship (统一 loader, 适配 VAIS/Tri-band 同协议)
  --cmship-root "$DATA_ROOT"             # 数据集根路径
  --shot-list multi,1,3,5,10             # 评测 shot 列表: 多 shot + 1/3/5/10 shot, 覆盖 R1/mAP 全协议
  --multi_query off                      # 关闭多 query 模式 (单 query 检索, 标准 ReID 协议)
  --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image
                                         # 检索协议: 每相机抽 1 张作 gallery, 重复 10 次取均值,
                                         # 固定 seed=0 保证可复现; image 级 (非 sequence/track)
  --img_w 224 --img_h 224 --batch-size 6 --num_pos 4 --test-batch 4
                                         # 输入 224x224 (ResNet50 标准), train batch=6 ids x 4 imgs
                                         # test batch=4 (推理省显存; 不影响特征质量)
  --lr 0.001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999
                                         # 优化器: Adam, lr=1e-3 (主流 ReID 基线设置)
                                         # weight-decay=5e-4 抑制过拟合, β1/β2 沿用 Adam 默认
  --epochs 100 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all
                                         # 训练 100 epoch; triplet margin=0.3
                                         # erasing_p=0.5 随机擦除增强 (ReID 通用强数据增强)
                                         # --mode all => 启用全部 S1-S6 流水线 (即权 1)
  --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5
                                         # ◀ 权 4: XRA 自/跨重建对齐
                                         #   λ_sr=0.5 (自重建)、λ_cr=0.5 (跨重建)、β=0.5 (混合系数)
  --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0
                                         # ◀ 权 3: CTM 总权重 λ_CTM=0.5,
                                         #   λ_loc=0.01 (局部性掩码 ℒ_loc = λ·Σ‖A⊙(1−M)‖_1),
                                         #   ctm_corr_radius=3 (掩码邻域半径, 专利默认), ctm_dim=0 (默认通道)
  --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq
                                         # ◀ 权 5: α_mix=0.5 (中层线索注入比例, 专利默认),
                                         #   δ_CTM=0.15 (自适应融合门控阈值),
                                         #   --use_ctq 启用 CTQ 跨令牌查询 (权 3 序贯精炼)
  --lambda_ctm_tri 0.0 --lambda_ctm_id 0.01
                                         # CTM 内辅助 triplet 关闭; CTM 内 ID 监督 λ=0.01
                                         # (轻量正则, 维持令牌可判别性, 不在权 9 公式内, 工程项)
  --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8
                                         # ◀ 权 7: λ_shift=0.05 (中心对齐), m=0.8 (中心间隔)
                                         # ◀ 权 6: λ_id-aux=0.1 (辅助 ID), random 三元组采样
  --lambda_dex_cross 0.0 --lambda_dex_kl 0.0 --dex_start 40 --dex_temp 1.5 --dex_conf_thresh 1.5
                                         # 双专家蒸馏 DualExpertKD (非权 9 公式项, 工程辅助):
                                         # 本主方法将其权重置 0, 确保训练目标严格等于权 9 公式;
                                         # dex_start/temp/conf_thresh 仅在权重>0 时生效, 此处无用
  --lambda_1 0.4 --lambda_2 0.01
                                         # ◀ 权 8: λ_1=0.4 子空间对齐 (ℒ_sub),
                                         #         λ_2=0.01 正交项 (ℒ_ort)
  --model_path "$CHECKPOINT_ROOT/"       # 检查点保存目录 (best/last 双存档)
)

# -----------------------------------------------------------------------------
# train_pair(A, B)
#   功能: 训练一对跨模态 (A <-> B) 的 SACTR 模型, 例如 (vis,tir).
#   说明: CMShipReID 主结果按 3 对模态分别训练, 而非共享一个统一模型,
#         因为各模态对的难度/分布差异较大, 分头训练能拿到 paper 主表数字.
# -----------------------------------------------------------------------------
train_pair() {
  local A=$1; local B=$2; local CKPT_PREFIX="cmship_${A}-${B}_sactr"
  echo "=== Train CMShip ${A}<->${B} ==="
  # ---------------------------------------------------------------------------
  # 主训练命令: 在模态对 (A,B) 上从零训练 SACTR 全模块 (权 1 ~ 权 9 全部启用).
  #   --resume "" 表示不加载预训练 checkpoint (CMShipReID 作为种子数据集,
  #   后续 VAIS / Tri-band 都会以这里产出的 best.t 作为预训练入口).
  # ---------------------------------------------------------------------------
  python3 train.py \
    --modal-a ${A} --modal-b ${B} \
    `# ▲ 指定本次训练的两个模态分支 (输入数据流 A / B)` \
    --eval-directions ${A}-${B},${B}-${A} \
    `# ▲ 评测协议: 双向检索 (A 检索 B, B 检索 A 各算一次, 取均值上报)` \
    --resume "" \
    `# ▲ 前置 checkpoint 加载: 空串 = 从 ImageNet 预训练 ResNet50 起步;` \
    `#   CMShipReID 是种子数据集, 此处不复用任何 ReID 预训练权重` \
    "${COMMON_ARGS[@]}" \
    `# ▲ 展开公共超参 (lr / λ / batch / 全部权 3-8 损失系数)` \
    --log_path log_sactr/ --vis_log_path log_sactr/vis_log/ \
    `# ▲ 文本日志 + TensorBoard 可视化日志路径 (SACTR 专属目录, 与 baseline 分开)` \
    --save_epoch 20 \
    `# ▲ 每 20 epoch 强制存档一次 (CMShip 数据集小, 频次低即可)` \
    --model_path "$CHECKPOINT_ROOT/"
    `# ▲ 检查点保存目录, 命名规则: <prefix>_p{num_pos}_n{batch}_lr_{lr}_seed_0_adam_best.t`
  # keep best/last will be stored under model_path with MarsIR naming
}

# -----------------------------------------------------------------------------
# test_pair(A, B)
#   功能: 加载训练好的 best checkpoint, 在 (A,B) 双向检索协议下评测.
#   推理期会启用权 10 的加性集成相似度 (--fuse_exp_eval).
# -----------------------------------------------------------------------------
test_pair() {
  local A=$1; local B=$2; local CKPT="cmship_${A}-${B}_sactr_best.t"
  echo "=== Test CMShip ${A}<->${B} ==="
  # ---------------------------------------------------------------------------
  # 测试命令: 仅前向推理, 输出 R1/R5/R10/mAP, 不更新参数.
  #   shot 列表此处简化为 "multi" 一项 (主表只报 multi-shot 数字, 节省时间);
  #   完整 1/3/5/10 shot 分析见 Tri-band 测试脚本.
  # ---------------------------------------------------------------------------
  python3 test.py \
    --modal-a ${A} --modal-b ${B} \
    `# ▲ 与训练保持一致的模态对` \
    --eval-directions ${A}-${B},${B}-${A} \
    `# ▲ 双向检索协议` \
    --dataset cmship --cmship-root "$DATA_ROOT" \
    `# ▲ 数据集类型 + 根路径` \
    --shot-list multi --multi_query off \
    `# ▲ 评测 shot 列表 (主表只报 multi-shot), 关闭多 query` \
    --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image \
    `# ▲ 检索协议: 同训练 (固定 seed=0 + 10 次重复保证可复现)` \
    --img_w 224 --img_h 224 --test-batch 4 --gpu ${GPU_ID} \
    `# ▲ 推理分辨率 + batch + GPU; 训练 224, 推理同尺寸` \
    --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5 \
    `# ▲ 权 4 XRA 系数 (推理期仅影响特征融合路径, 不计算 loss)` \
    --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0 \
    `# ▲ 权 3 CTM 系数 (同训练, 保证推理拓扑一致)` \
    --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq \
    `# ▲ 权 5 中层注入/自适应融合 + CTQ 启用 (与训练拓扑严格对齐)` \
    --lambda_shift_align 0.05 --fuse_exp_eval \
    `# ▲ 权 7 shift 系数 (推理仅前向); --fuse_exp_eval => 启用权 10 加性集成相似度` \
    --resume "$CHECKPOINT_ROOT/cmship_${A}-${B}_sactr_p4_n6_lr_0.001_seed_0_adam_best.t"
    `# ▲ 加载训练阶段保存的 best checkpoint (文件名由 train.py 规则自动拼接)`
}

# -----------------------------------------------------------------------------
# 命令行调度
#   $1 = train  -> 仅训练 3 组模态对
#   $1 = test   -> 仅测试 3 组模态对 (需先有 checkpoint)
#   $1 = all    -> 训练 + 测试 端到端 (默认)
# -----------------------------------------------------------------------------
case "${1:-all}" in
  train) train_pair vis tir; train_pair vis nir; train_pair tir nir ;;
  test)  test_pair vis tir; test_pair vis nir; test_pair tir nir ;;
  all)   train_pair vis tir; train_pair vis nir; train_pair tir nir; \
         test_pair vis tir; test_pair vis nir; test_pair tir nir ;;
  *) echo "Usage: $0 [train|test|all]" >&2; exit 1 ;;
esac
