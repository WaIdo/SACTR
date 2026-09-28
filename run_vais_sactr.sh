#!/usr/bin/env bash
# =============================================================================
# 文件名: run_vais_sactr.sh
# -----------------------------------------------------------------------------
# 用途
#   VAIS (Visible-Infrared Aerial vehicle/ship) 数据集上 SACTR 主方法的训练 +
#   测试驱动脚本. 数据集仅含 (VIS, NIR) 一对模态, 共 1 个跨模态训练任务.
#   本脚本通过 --resume 加载在 CMShipReID 上训练好的 (vis,tir) 模型权重作为
#   跨数据集预训练, 验证 SACTR 框架的跨数据集迁移能力 (paper 主表 VAIS 行).
#   额外提供 train_vais_scratch 函数用于 ablation: 不加载预训练直接训练,
#   以分离 "框架优势" 与 "预训练优势".
#
# 数据集
#   VAIS (../VAISReID-dataset)
#     - 模态: VIS (可见光) + NIR (近红外)
#     - 训练对: (VIS, NIR) 单对
#     - 图像尺寸: 128x128 (VAIS 原图小, 直接采用 128 不放大, 避免插值伪影)
#     - 检索协议: 双向 (VIS->NIR, NIR->VIS)
#
# 对应专利权利要求
#   权 1 / 权 3 / 权 4 / 权 5 / 权 6 / 权 7 / 权 8 / 权 9 / 权 10 全部启用,
#   语义与 run_cmship_sactr.sh 一致, 只是数据规模/分辨率发生改变.
#
# 关键超参对照表 (与 CMShip 完全一致, λ 系数无需调整, 仅 img_w/h 不同)
#   ----------------------------------------------------------------------------
#   λ_sr/λ_cr/β_xra           --lambda_xra_sr/cr / --xra_beta     = 0.5/0.5/0.5
#   λ_CTM / λ_loc             --ctm_lambda / --lambda_ctm_corr    = 0.5 / 0.01
#   α_mix / δ_CTM             --alpha_mix / --ctm_delta           = 0.5 / 0.15
#   λ_id-aux / λ_shift / m    --lambda_id_aux / --lambda_shift_align / --shift_center_m
#                                                                 = 0.1 / 0.05 / 0.8
#   λ_1 / λ_2                 --lambda_1 / --lambda_2             = 0.4 / 0.01
#   ----------------------------------------------------------------------------
# =============================================================================

set -euo pipefail
# set -e / -u / -o pipefail : 同 run_cmship_sactr.sh, 保证早期失败立即退出

# -----------------------------------------------------------------------------
# 训练硬件配置背景
#   AutoDL 单机单卡 (RTX 3090/4090, 24GB)
#   - VAIS 图像 128x128 (远小于 CMShip 的 224), batch=6/num_pos=4 显存压力很低,
#     训练速度比 CMShip 快约 3 倍.
#   - 由于本数据集训练样本不多, 用 CMShipReID 的 (vis,tir) 权重作预训练能
#     显著提升收敛速度与最终精度 (跨数据集迁移).
# -----------------------------------------------------------------------------

DATA_ROOT="../VAISReID-dataset"            # VAIS 数据集根路径
GPU_ID=0                                   # 单卡训练 GPU 编号
CHECKPOINT_ROOT="/root/autodl-tmp/sactr_checkpoints"  # 与 CMShip 共享 checkpoint 目录, 便于 resume
mkdir -p "$CHECKPOINT_ROOT"                # 目录幂等创建

# -----------------------------------------------------------------------------
# COMMON_ARGS: 与 CMShip 主脚本几乎完全一致 (仅 img_w/h 由 224 改为 128).
#   权 3 / 4 / 5 / 6 / 7 / 8 / 9 全部 λ 系数沿用主方法配置, 不针对 VAIS 重新调参,
#   这样能体现 SACTR 框架"无需逐数据集调参"的 robust 特性 (paper 中的卖点之一).
# -----------------------------------------------------------------------------
COMMON_ARGS=(
  --dataset cmship                          # 复用 cmship loader, 兼容 VAIS 数据布局
  --cmship-root "$DATA_ROOT"                # VAIS 数据根
  --shot-list multi,1,3,5,10                # 全 shot 协议评测
  --multi_query off                         # 单 query 模式
  --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image
                                            # 检索协议: 每相机 1 shot, 重复 10 次, 固定 seed
  --img_w 128 --img_h 128 --batch-size 6 --num_pos 4 --test-batch 4
                                            # ▲ 128x128 输入 (VAIS 原图较小, 直接原尺寸)
  --lr 0.001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999
                                            # Adam, lr=1e-3, wd=5e-4 (与 CMShip 一致)
  --epochs 100 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all
                                            # 100 epoch, triplet margin=0.3, RE p=0.5
                                            # --mode all => 权 1 全流水线
  --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5
                                            # ◀ 权 4: XRA (λ_sr=0.5, λ_cr=0.5, β=0.5)
  --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0
                                            # ◀ 权 3: CTM (λ_CTM=0.5, λ_loc=0.01, r_loc=3)
  --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq
                                            # ◀ 权 5: α_mix=0.5 (专利默认), δ=0.15, CTQ 启用
  --lambda_ctm_tri 0.0 --lambda_ctm_id 0.01
                                            # CTM 辅助 triplet 关闭; ID 轻量正则=0.01 (非权 9 项)
  --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8
                                            # ◀ 权 7: λ_shift=0.05, m_center=0.8
                                            # ◀ 权 6: λ_id-aux=0.1, random 三元组
  --lambda_dex_cross 0.0 --lambda_dex_kl 0.0 --dex_start 40 --dex_temp 1.5 --dex_conf_thresh 1.5
                                            # DualExpertKD: 不在权 9 公式内, 权重置 0
  --lambda_1 0.4 --lambda_2 0.01
                                            # ◀ 权 8: λ_1=0.4 (ℒ_sub), λ_2=0.01 (ℒ_ort)
  --model_path "$CHECKPOINT_ROOT/"          # checkpoint 保存目录
)

# -----------------------------------------------------------------------------
# train_vais()
#   功能: 在 VAIS 上训练 SACTR (VIS<->NIR), 以 CMShipReID 的 (vis,tir) best
#         权重作为预训练初始化, 进行跨数据集迁移训练 (paper 主表 VAIS 行).
# -----------------------------------------------------------------------------
train_vais() {
  echo "=== Train VAIS VIS<->NIR ==="
  # ---------------------------------------------------------------------------
  # 主训练命令: 启用 SACTR 全模块, resume CMShip (vis,tir) best checkpoint.
  # ---------------------------------------------------------------------------
  python3 train.py \
    --modal-a vis --modal-b nir \
    `# ▲ VAIS 仅 (VIS, NIR) 一对模态` \
    --eval-directions vis-nir,nir-vis \
    `# ▲ 双向检索协议 (VIS 检索 NIR, NIR 检索 VIS)` \
    --resume "cmship_vis-tir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t" \
    `# ▲ 前置 checkpoint 加载: 来自 CMShipReID 的 (vis,tir) SACTR 最佳模型;` \
    `#   作用 = 跨数据集预训练 (VAIS 训练样本少, 迁移可显著提升 R1/mAP)` \
    "${COMMON_ARGS[@]}" \
    `# ▲ 展开公共超参 (全部 λ 系数 + 优化器配置)` \
    --log_path log_sactr/ --vis_log_path log_sactr/vis_log/ \
    `# ▲ 日志 + TensorBoard 路径` \
    --model_path "$CHECKPOINT_ROOT/"
    `# ▲ checkpoint 输出目录`
}

# -----------------------------------------------------------------------------
# test_vais()
#   功能: 加载 VAIS 上训练好的 SACTR best 模型, 双向检索评测.
#   推理期启用权 10 加性集成相似度 (--fuse_exp_eval).
# -----------------------------------------------------------------------------
test_vais() {
  local CKPT="cmship_vais_vis-nir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t"
  echo "=== Test VAIS VIS<->NIR ==="
  python3 test.py \
    --modal-a vis --modal-b nir \
    `# ▲ 模态对 (VIS, NIR)` \
    --eval-directions vis-nir,nir-vis \
    `# ▲ 双向检索` \
    --dataset cmship --cmship-root "$DATA_ROOT" \
    `# ▲ loader 类型 + 数据根` \
    --shot-list multi --multi_query off \
    `# ▲ 主表只报 multi-shot, 单 query` \
    --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image \
    `# ▲ 检索协议: 同训练 (10 次重复 + 固定 seed)` \
    --img_w 128 --img_h 128 --test-batch 4 --gpu ${GPU_ID} \
    `# ▲ 推理分辨率 128x128 (与训练一致)` \
    --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5 \
    `# ▲ 权 4 XRA 系数 (推理仅前向)` \
    --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0 \
    `# ▲ 权 3 CTM 系数 (r_loc=3 专利默认)` \
    --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq \
    `# ▲ 权 5 中层注入/自适应融合 + CTQ` \
    --lambda_shift_align 0.05 --fuse_exp_eval \
    `# ▲ 权 7 shift; --fuse_exp_eval 启用权 10 加性集成相似度 (paper 主表数字)` \
    --resume "$CHECKPOINT_ROOT/${CKPT}"
    `# ▲ 加载 VAIS 训练得到的 best checkpoint`
}

# -----------------------------------------------------------------------------
# train_vais_scratch()
#   功能: 不加载任何预训练 (--resume ""), 在 VAIS 上从 ImageNet 预训练 ResNet50
#         直接训练 SACTR. 这是消融实验 ablation: 用于分离
#           (a) 框架本身的贡献
#           (b) CMShip 迁移预训练的贡献
#         在 paper 补充材料 / ablation 表中报告.
#   仍属于本专利方法 (权 1 全流水线), 与 baseline 脚本不同 —— baseline 是
#   纯 ResNet50 + 标准 ID/Triplet, 不含 CTM/CTQ/XRA/Shift 任何模块.
# -----------------------------------------------------------------------------
# 无预训练训练一组
train_vais_scratch() {
  echo "=== Train VAIS VIS<->NIR (scratch) ==="
  python3 train.py \
    --modal-a vis --modal-b nir \
    `# ▲ 模态对 (VIS, NIR)` \
    --eval-directions vis-nir,nir-vis \
    `# ▲ 双向检索` \
    --resume "" \
    `# ▲ 前置 checkpoint: 空 = 从 ImageNet ResNet50 起步, 不用 CMShip 迁移;` \
    `#   ablation 专用, 用于评估 "跨数据集预训练" 的增益大小` \
    "${COMMON_ARGS[@]}" \
    `# ▲ 公共超参 (与主方法完全一致, 仅初始化不同)` \
    --log_path log_sactr/ --vis_log_path log_sactr/vis_log/ \
    `# ▲ 日志路径` \
    --model_path "$CHECKPOINT_ROOT/"
    `# ▲ checkpoint 保存目录`
}

# -----------------------------------------------------------------------------
# 命令行调度
#   $1 = train    -> VAIS 主方法训练 (with CMShip 预训练)
#   $1 = test     -> VAIS 测试 (需先有 checkpoint)
#   $1 = scratch  -> ablation: 无预训练训练
#   $1 = all      -> 三步全跑
# -----------------------------------------------------------------------------
case "${1:-all}" in
  train) train_vais ;;
  test)  test_vais ;;
  scratch) train_vais_scratch ;;
  all)   train_vais; test_vais; train_vais_scratch ;;
  *) echo "Usage: $0 [train|test|scratch|all]" >&2; exit 1 ;;
esac
