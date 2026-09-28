#!/usr/bin/env bash
# =============================================================================
# 文件名: run_triband_sactr.sh
# -----------------------------------------------------------------------------
# 用途
#   Tri-band Vessel 数据集 (三波段舰船重识别: VIS / SWIR / LWIR) 上 SACTR 主
#   方法的训练 + 测试驱动脚本. 包含 3 组双向跨模态训练对:
#     - (VIS,  SWIR)   可见光 <-> 短波红外
#     - (VIS,  LWIR)   可见光 <-> 长波红外
#     - (SWIR, LWIR)   短波 <-> 长波红外
#   每对训练时均通过 --resume 加载 CMShipReID 上训练好的最相近模态对作为
#   跨数据集预训练 (paper 表 4 主结果).
#
# 数据集
#   Tri-band Vessel (../Tri-band_vessel_dataset)
#     - 模态: VIS / SWIR (短波红外, 1-3μm) / LWIR (长波红外, 8-14μm)
#     - 训练对: 3 对双向跨模态
#     - 图像尺寸: 224x224
#     - 划分模式: --cmship-random-split on (随机划分, 因数据集未预定义 split)
#     - 检索协议: 双向 (A->B 与 B->A) + 全 shot 列表 (multi/1/3/5/10)
#
# 对应专利权利要求
#   权 1 / 权 3 / 权 4 / 权 5 / 权 6 / 权 7 / 权 8 / 权 9 / 权 10 全部启用,
#   语义同 CMShip 主脚本. 因 Tri-band 数据规模/难度更高, 学习率下调至 1e-4
#   (CMShip/VAIS 用 1e-3), 配合 CMShip 跨数据集预训练实现稳态收敛.
#
# 关键超参对照表 (与 CMShip 主方法基本一致, 仅 lr 不同)
#   ----------------------------------------------------------------------------
#   lr                        --lr                              = 1e-4 (▼ CMShip 用 1e-3)
#   λ_sr/λ_cr/β_xra           --lambda_xra_sr/cr / --xra_beta   = 0.5/0.5/0.5
#   λ_CTM / λ_loc             --ctm_lambda / --lambda_ctm_corr  = 0.5 / 0.01
#   α_mix / δ_CTM             --alpha_mix / --ctm_delta         = 0.5 / 0.15
#   λ_id-aux / λ_shift / m    --lambda_id_aux / --lambda_shift_align / --shift_center_m
#                                                               = 0.1 / 0.05 / 0.8
#   λ_1 / λ_2                 --lambda_1 / --lambda_2           = 0.4 / 0.01
#   --cmship-random-split on  Tri-band 专属: 随机划分 train/query/gallery
#   ----------------------------------------------------------------------------
#
# Tri-band <-> CMShip 跨数据集预训练映射
#   (VIS,  SWIR) <-  CMShip (VIS, NIR)  (二者均为可见光<->短波附近红外)
#   (VIS,  LWIR) <-  CMShip (VIS, TIR)  (二者均为可见光<->长波热红外)
#   (SWIR, LWIR) <-  CMShip (TIR, NIR)  (二者均为红外<->红外)
# =============================================================================

set -euo pipefail
# set -e / -u / -o pipefail : 早期失败立即退出, 防止训练中断后继续测试拿到垃圾数字

# -----------------------------------------------------------------------------
# 训练硬件配置背景
#   AutoDL 单机单卡 (RTX 3090 / 4090, 24GB 显存)
#   - 与 CMShip 同样 224x224 分辨率, 显存占用约 20GB.
#   - Tri-band 数据噪声/类内方差更大, lr 由 1e-3 降至 1e-4 防止训练发散.
#   - 必须先跑完 run_cmship_sactr.sh (产出 3 个 *_best.t) 才能跑本脚本的训练.
# -----------------------------------------------------------------------------

DATA_ROOT="../Tri-band_vessel_dataset"     # Tri-band 数据集根
GPU_ID=0                                   # 单卡 GPU 编号
CHECKPOINT_ROOT="/root/autodl-tmp/sactr_checkpoints"  # 与 CMShip/VAIS 共享, 便于 resume CMShip 权重
mkdir -p "$CHECKPOINT_ROOT"                # 幂等创建

# -----------------------------------------------------------------------------
# COMMON_ARGS: 与 CMShip 主脚本主体一致, 关键差异:
#   - lr        1e-3 -> 1e-4 (Tri-band 难度高, 降学习率稳定收敛)
#   - 末尾新增 --cmship-random-split on (Tri-band 无官方 split, 随机划分)
#   其余 λ 系数 (权 3 ~ 权 8) 完全沿用主方法配置, 强调 SACTR 框架"少调参"特性.
# -----------------------------------------------------------------------------
COMMON_ARGS=(
  --dataset cmship                          # 复用 cmship loader (统一数据接口)
  --cmship-root "$DATA_ROOT"                # Tri-band 数据根
  --shot-list multi,1,3,5,10                # 全 shot 协议评测
  --multi_query off                         # 单 query 模式
  --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image
                                            # 检索协议: 每相机 1 shot, 重复 10 次, 固定 seed
  --img_w 224 --img_h 224 --batch-size 6 --num_pos 4 --test-batch 4
                                            # 输入 224x224, train batch=6x4, test batch=4
  --lr 0.0001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999
                                            # ▲ lr=1e-4 (Tri-band 专属: 比 CMShip/VAIS 低 10 倍,
                                            #   配合 CMShip 预训练做 fine-tune 而非 from scratch)
  --epochs 100 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all
                                            # 100 epoch, triplet margin=0.3, RE p=0.5
                                            # --mode all => 权 1 全流水线
  --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5
                                            # ◀ 权 4: XRA (λ_sr=0.5, λ_cr=0.5, β=0.5)
  --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0
                                            # ◀ 权 3: CTM 总权重 λ_CTM=0.5, λ_loc=0.01, r_loc=3 (专利默认)
  --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq
                                            # ◀ 权 5: α_mix=0.5 (专利默认), δ=0.15, CTQ 启用
  --lambda_ctm_tri 0.0 --lambda_ctm_id 0.01
                                            # CTM 内辅助 triplet 关闭; ID 轻量正则=0.01 (非权 9)
  --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8
                                            # ◀ 权 7: λ_shift=0.05, m_center=0.8
                                            # ◀ 权 6: λ_id-aux=0.1, random 三元组
  --lambda_dex_cross 0.0 --lambda_dex_kl 0.0 --dex_start 40 --dex_temp 1.5 --dex_conf_thresh 1.5
                                            # DualExpertKD 工程辅助 (非权 9), 权重置 0
  --lambda_1 0.4 --lambda_2 0.01
                                            # ◀ 权 8: λ_1=0.4 子空间对齐, λ_2=0.01 正交
  --model_path "$CHECKPOINT_ROOT/"          # checkpoint 保存目录
  --cmship-random-split on                  # ▲ Tri-band 专属: 启用随机划分模式;
                                            #   该数据集不附带固定 train/query/gallery 列表,
                                            #   需在线按 id 与 seed=0 随机分配
)

# -----------------------------------------------------------------------------
# train_pair(A, B, PRETRAIN)
#   功能: 训练一对跨模态 (A,B), 以 CMShip 上最相近模态对的 best checkpoint 作
#         为预训练初始化 (PRETRAIN 文件名作为参数显式传入, 调用处见 case 分支).
# -----------------------------------------------------------------------------
train_pair() {
  local A=$1; local B=$2; local PRETRAIN=$3; local CKPT_PREFIX="triband_${A}-${B}_sactr"
  echo "=== Train Tri-band ${A}<->${B} ==="
  # ---------------------------------------------------------------------------
  # 主训练命令: SACTR 全模块 + CMShip 跨数据集预训练 + lr=1e-4 fine-tune.
  # ---------------------------------------------------------------------------
  python3 train.py \
    --modal-a ${A} --modal-b ${B} \
    `# ▲ Tri-band 三模态中的一对 (vis/swir/lwir 两两组合)` \
    --eval-directions ${A}-${B},${B}-${A} \
    `# ▲ 双向检索协议` \
    --resume "${PRETRAIN}" \
    `# ▲ 前置 checkpoint 加载: 来自 CMShipReID 的 best 模型;` \
    `#   3 对模态分别用语义最接近的 CMShip 对 (见文件顶部映射表), 实现迁移` \
    "${COMMON_ARGS[@]}" \
    `# ▲ 展开公共超参 (lr=1e-4 + 全部 λ + random-split)` \
    --log_path log_sactr/ --vis_log_path log_sactr/vis_log/ \
    `# ▲ 日志 + TensorBoard 路径` \
    --model_path "$CHECKPOINT_ROOT/"
    `# ▲ checkpoint 输出目录`
}

# -----------------------------------------------------------------------------
# test_pair(A, B)
#   功能: 加载 Tri-band 上训练得到的 best 模型, 在 (A,B) 双向 + 全 shot 协议
#         下评测. 推理期启用权 10 加性集成相似度.
# -----------------------------------------------------------------------------
test_pair() {
  local A=$1; local B=$2; local CKPT="cmship_triband_${A}-${B}_sactr_p4_n6_lr_0.0001_seed_0_adam_best.t"
  echo "=== Test Tri-band ${A}<->${B} ==="
  python3 test.py \
    --modal-a ${A} --modal-b ${B} \
    `# ▲ 模态对` \
    --eval-directions ${A}-${B},${B}-${A} \
    `# ▲ 双向检索协议` \
    --dataset cmship --cmship-root "$DATA_ROOT" \
    `# ▲ loader 类型 + 数据根 (Tri-band 复用 cmship loader)` \
    --shot-list multi,1,3,5,10 --multi_query off \
    `# ▲ 全 shot 协议 (multi + 1/3/5/10), Tri-band 测试完整报告 (paper 表 4)` \
    --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image \
    `# ▲ 检索协议: 每相机 1 shot, 10 次重复, 固定 seed=0 保证可复现` \
    --img_w 224 --img_h 224 --test-batch 4 --gpu ${GPU_ID} \
    `# ▲ 推理 224x224 (与训练一致)` \
    --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5 \
    `# ▲ 权 4 XRA 系数 (推理仅前向, 系数维持以保证拓扑一致)` \
    --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0 \
    `# ▲ 权 3 CTM 系数 (r_loc=3 专利默认)` \
    --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq \
    `# ▲ 权 5 中层注入/自适应融合 + CTQ` \
    --lambda_shift_align 0.05 --fuse_exp_eval \
    `# ▲ 权 7 shift; --fuse_exp_eval 启用权 10 加性集成相似度 (paper 主表数字)` \
    --resume "$CHECKPOINT_ROOT/${CKPT}"
    `# ▲ 加载 Tri-band 训练得到的 best checkpoint`
}

# -----------------------------------------------------------------------------
# 命令行调度
#   $1 = train  -> 训练 3 组模态对, 每组 resume 不同的 CMShip 预训练 (见映射表)
#   $1 = test   -> 测试 3 组 (需先有 checkpoint)
#   $1 = all    -> 训练 + 测试 端到端 (默认)
# -----------------------------------------------------------------------------
case "${1:-all}" in
  train) train_pair vis swir cmship_vis-nir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t; train_pair vis lwir cmship_vis-tir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t; train_pair swir lwir cmship_tir-nir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t ;;
  test)  test_pair vis swir; test_pair vis lwir; test_pair swir lwir ;;
  all)   train_pair vis swir cmship_vis-nir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t; train_pair vis lwir cmship_vis-tir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t; train_pair swir lwir cmship_tir-nir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t;
         test_pair vis swir; test_pair vis lwir; test_pair swir lwir ;;
  *) echo "Usage: $0 [train|test|all]" >&2; exit 1 ;;
esac
