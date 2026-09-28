#!/usr/bin/env bash
# =============================================================================
# 文件名     : run_all_sactr.sh
# 用途       : SACTR 全实验一键批量入口脚本.
#              一次性串行跑完三大数据集 × 多种模态配对 × 多个 baseline 模式,
#              产出主表 + 消融表所需的全部结果. 是论文/专利投稿前的"总开关".
#
# 涵盖数据集 :
#   1. CMShipReID (../CMshipReID-dataset)   — 三组模态: vis-tir, vis-nir, tir-nir
#   2. VAIS       (../VAISReID-dataset)     — 一组模态: vis-nir
#   3. Tri-band   (../Tri-band_vessel_dataset) — 由 main 函数注释掉, 可按需启用
#
# baseline_mode 含义 (用于消融) :
#   full -> 完整 SACTR (MFA + CTM + XRA + ShiftExpand), 对应权利要求 1 独权完整 6 步流程
#   b0   -> baseline 0  (移除某关键模块的对照, 非权利要求范围, 用于消融对照)
#   b1   -> baseline 1  (非权利要求范围, 用于消融对照)
#   b2   -> baseline 2  (非权利要求范围, 用于消融对照)
#   b3   -> baseline 3  (非权利要求范围, 用于消融对照)
#   b4   -> baseline 4  (非权利要求范围, 用于消融对照)
#   注: b0~b4 的具体语义由 train.py 内 baseline_mode 分支决定 (例如 b0=去 XRA,
#       b1=去 CTM, b2=去 Shift, 等等), 它们 不属于专利权利要求保护范围,
#       仅用于学术对照实验, checkpoint 落盘到 ${CKPT_BASE} 独立目录避免覆盖主模型.
#
# 对应专利权利要求 (按 v19 编号; 仅 baseline_mode=full 路径) :
#   - 权利要求 1          : 独权 — 端到端 6 步跨模态训练框架
#                          (光谱感知双流 Transformer + MFA + CTM + XRA + ShiftExpand + 总损失)
#   - 权利要求 3 (CTM)    : 跨令牌混合器 (含 CTQ + 局部性掩码 + ℒ_loc)
#                          --ctm_lambda / --lambda_ctm_corr / --alpha_mix / --ctm_delta / --use_ctq
#   - 权利要求 4 (XRA)    : 自/跨重建对齐 (含 ℒ_xra)
#                          --lambda_xra_sr / --lambda_xra_cr / --xra_beta
#   - 权利要求 6 (Shift)  : ShiftExpand 邻域扩展 (含 ℒ_shift)
#                          --shift_enable / --lambda_shift_align / --lambda_id_aux / --shift_center_m
#   - 权利要求 9 (总损失) : ℒ_total (8 项加权)
#                          --lambda_1 (λ_ID) / --lambda_2 (λ_TRI ≈ γ_align)
#
# 关键超参对照表 (脚本符号 -> 专利符号 -> 物理含义 -> 所属权项):
#   --lambda_xra_sr      -> λ_SR        XRA 自重建分量权重               -> 权 4
#   --lambda_xra_cr      -> λ_CR        XRA 跨模态重建分量权重           -> 权 4
#   --xra_beta           -> β_XRA       XRA 混合 / 温度系数              -> 权 4
#   --ctm_lambda         -> λ_CTM       CTM 主损失权重                   -> 权 3
#   --lambda_ctm_corr    -> λ_loc       CTM 局部性掩码正则 (ℒ_loc)       -> 权 3
#   --alpha_mix          -> α_mix       跨模态通道 mix-up 强度           -> 权 3
#   --ctm_delta          -> δ_CTM       CTM triplet margin               -> 权 3
#   --use_ctq            -> CTQ         跨模态令牌队列开关               -> 权 3
#   --lambda_shift_align -> λ_SHIFT     ShiftExpand 邻域对齐损失权重     -> 权 6
#   --lambda_id_aux      -> λ_ID_aux    Shift 分支辅助 ID 损失权重       -> 权 6
#   --shift_center_m     -> m_center    ShiftExpand center 间隔          -> 权 6
#   --lambda_1           -> λ_ID        主 ID 交叉熵损失系数             -> 权 9
#   --lambda_2           -> λ_TRI       全局 triplet 损失系数 (≈γ_align) -> 权 9
#
# 训练硬件背景 : 单卡 NVIDIA GPU (AutoDL /root/autodl-tmp 持久卷).
#               预计完整跑完 (6 mode × 3 pair + 6 mode × 1 vais ≈ 24 次训练)
#               需要数十小时, 建议放后台或分批运行.
# =============================================================================

# 严格模式: 任何失败立即终止整个批量运行, 防止 GPU 长时间空转.
set -euo pipefail

# ---- 全局硬件 / 路径配置 ----------------------------------------------------
GPU_ID=0                                                # 训练 GPU 卡号 (单卡)
CKPT_MAIN="/root/autodl-tmp/sactr_checkpoints"          # full 模式 checkpoint 目录 (主实验)
CKPT_BASE="/root/autodl-tmp/sactr_checkpoints_baseline" # b0~b4 baseline checkpoint 目录 (消融对照)
                                                        # 分离目录避免消融模型覆盖主模型权重
mkdir -p "$CKPT_MAIN" "$CKPT_BASE"                      # 防御性创建两个落盘目录

# =============================================================================
# 函数 run_cmship : 在 CMShipReID 数据集上跑一组训练 (224x224 分辨率, 200 epoch).
#   参数: $1 = modal-a, $2 = modal-b, $3 = baseline_mode (full/b0/b1/b2/b3/b4)
#   行为: 根据 mode 选择 checkpoint 落盘目录 (full -> CKPT_MAIN, 否则 -> CKPT_BASE),
#         然后启动 python3 train.py 进行训练 + 双向评测.
# =============================================================================
run_cmship() {
  local A=$1; local B=$2; local MODE=$3
  local MODEL_PATH=$CKPT_MAIN
  # 非 full 模式视为消融实验, checkpoint 落到独立目录 (非权利要求范围)
  if [[ "$MODE" != "full" ]]; then MODEL_PATH=$CKPT_BASE; fi
  echo "=== CMShip ${A}<->${B} (baseline=${MODE}) ==="
  # 启动 CMShip 训练: 全模块 (MODE=full) 或消融变体 (MODE=b*) 由 baseline_mode 控制
  python3 train.py \
    --dataset cmship --cmship-root "../CMshipReID-dataset" \
    --modal-a "${A}" --modal-b "${B}" \
    --eval-directions "${A}-${B},${B}-${A}" \
    --shot-list multi,1,3,5,10 --multi_query off \
    --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image \
    --img_w 224 --img_h 224 --batch-size 6 --num_pos 4 --test-batch 4 \
    --lr 0.001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999 \
    --epochs 200 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all \
    --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5 \
    --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0 \
    --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq \
    --lambda_ctm_tri 0.0 --lambda_ctm_id 0.0 \
    --shift_enable --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8 \
    --lambda_1 0.4 --lambda_2 0.01 \
    --baseline_mode "${MODE}" \
    --model_path "${MODEL_PATH}/" --log_path log_sactr/ --vis_log_path log_sactr/vis_log/
  # ---- 参数说明 (与单独入口脚本含义一致, 此处给出 batch 化关键点) -----------
  #   --dataset cmship --cmship-root ../CMshipReID-dataset : 数据集类型 + 根路径
  #   --modal-a / --modal-b           : 两端模态 (跨模态 dual-stream)
  #   --eval-directions A-B,B-A       : 双向检索协议
  #   --shot-list / --multi_query off : 多 shot 标准 single-query 评测
  #   --gallery_shot_per_cam 1 / --gallery_repeats 10 / --gallery_seed 0 : per-cam 1张, 重复 10 次取均值
  #   --eval_level image              : 图像级 mAP/CMC
  #   --img_w 224 --img_h 224         : CMShip 原图较大, 使用 224x224
  #   --batch-size 6 --num_pos 4      : P=6 / K=4 的 PK 采样, 总 batch tensor 24
  #   --test-batch 4                  : 评测显存控制
  #   --lr 0.001 / --optim adam       : Adam @ 1e-3
  #   --weight-decay 5e-4             : L2 正则
  #   --epochs 200                    : 注意 CMShip batch 跑 200 epoch (主单独脚本是 100,
  #                                     本批量脚本拉长到 200, 给消融充分训练时间)
  #   --margin 0.3 / --erasing_p 0.5  : Triplet margin 0.3 / Random Erasing 0.5
  #   --gpu / --mode all              : 单卡 / 全模态参与训练
  #   --lambda_xra_sr 0.5 / --lambda_xra_cr 0.5 / --xra_beta 0.5  : 【权利要求 4 - XRA 自/跨重建对齐】λ_SR / λ_CR / β_XRA
  #   --ctm_lambda 0.5 / --lambda_ctm_corr 0.01 / --ctm_corr_radius 3 / --ctm_dim 0 : 【权利要求 3 - CTM】 λ_CTM / λ_loc / r_loc=3
  #   --alpha_mix 0.5 / --ctm_delta 0.15 / --use_ctq             : 【权利要求 3 - CTM】 α_mix=0.5 / δ_CTM / 启用 CTQ (权 3 一部分)
  #   --lambda_ctm_tri 0.0 / --lambda_ctm_id 0.0                 : 关闭 CTM 内置 tri/id 子损失 (避免重复)
  #   --shift_enable / --lambda_shift_align 0.05 / --shift_triplet_mode random / --lambda_id_aux 0.1 / --shift_center_m 0.8
  #                                  : 【权利要求 6 - ShiftExpand 邻域扩展 (ℒ_shift)】 启用 + λ_SHIFT / λ_ID_aux / m_center
  #   --lambda_1 0.4 / --lambda_2 0.01 : 【权利要求 9 - 总损失 ℒ_total】 λ_ID / λ_TRI (≈γ_align)
  #   --baseline_mode "${MODE}"      : full=完整模型(权利要求 1 独权), b0~b4=消融对照(非权利要求范围)
  #   --model_path / --log_path / --vis_log_path : 输出目录三件套
}

# =============================================================================
# 函数 run_vais : 在 VAIS 公开数据集上跑一次训练 (128x128 分辨率, 100 epoch),
#                 并以 CMShip vis-tir best checkpoint 作为 --resume 起点.
#   参数: $1 = baseline_mode (full/b0/b1/b2/b3/b4)
# =============================================================================
run_vais() {
  local MODE=$1
  local MODEL_PATH=$CKPT_MAIN
  # 非 full 模式 -> 消融, 落到独立目录
  if [[ "$MODE" != "full" ]]; then MODEL_PATH=$CKPT_BASE; fi
  # 前置 checkpoint: CMShip vis-tir 上训出的 best 权重, 用于 VAIS 微调初始化
  local PRETRAIN="${CKPT_MAIN}/cmship_vis-tir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t"
  echo "=== VAIS vis<->nir (baseline=${MODE}) ==="
  # 启动 VAIS 训练: --resume 加载 CMShip 预训练权重, 在 VAIS 上微调 100 epoch.
  python3 train.py \
    --dataset cmship --cmship-root "../VAISReID-dataset" \
    --modal-a vis --modal-b nir \
    --eval-directions vis-nir,nir-vis \
    --shot-list multi,1,3,5,10 --multi_query off \
    --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image \
    --img_w 128 --img_h 128 --batch-size 6 --num_pos 4 --test-batch 4 \
    --lr 0.001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999 \
    --epochs 100 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all \
    --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5 \
    --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0 \
    --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq \
    --lambda_ctm_tri 0.0 --lambda_ctm_id 0.0 \
    --shift_enable --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8 \
    --lambda_1 0.4 --lambda_2 0.01 \
    --baseline_mode "${MODE}" \
    --resume "${PRETRAIN}" \
    --model_path "${MODEL_PATH}/" --log_path log_sactr/ --vis_log_path log_sactr/vis_log/
  # ---- 关键差异 (相对 run_cmship) -------------------------------------------
  #   --cmship-root "../VAISReID-dataset" : 切换到 VAIS 数据根目录
  #   --modal-a vis --modal-b nir         : VAIS 仅有 vis<->nir
  #   --img_w 128 --img_h 128             : VAIS 原图较小, 用 128x128 节约显存/算力
  #   --epochs 100                        : 微调用 100 epoch (比 CMShip 的 200 短)
  #   --resume "${PRETRAIN}"              : 加载 CMShip vis-tir best 权重做 warm-start,
  #                                          实现跨数据集迁移学习
  #   其他 λ 系数 / XRA / CTM / Shift 设置均与 CMShip 一致 (跨数据集鲁棒性验证)
}

# =============================================================================
# 函数 run_triband : 在 Tri-band Vessel 数据集上跑训练 (224x224, 100 epoch, lr=1e-4).
#                    使用 --cmship-random-split on 启用随机划分协议.
#   参数: $1 = modal-a, $2 = modal-b, $3 = baseline_mode
#   注: 当前 main() 默认 不 调用本函数, 需按需在 main 中添加循环启用.
# =============================================================================
run_triband() {
  local A=$1; local B=$2; local MODE=$3
  local MODEL_PATH=$CKPT_MAIN
  if [[ "$MODE" != "full" ]]; then MODEL_PATH=$CKPT_BASE; fi
  echo "=== Tri-band ${A}<->${B} (baseline=${MODE}) ==="
  # 启动 Tri-band 训练: 注意学习率比 CMShip/VAIS 低 10 倍 (1e-4),
  # 因为 Tri-band 数据量较小且预训练域差距更大, 小 lr 防止破坏特征.
  python3 train.py \
    --dataset cmship --cmship-root "../Tri-band_vessel_dataset" \
    --modal-a "${A}" --modal-b "${B}" \
    --eval-directions "${A}-${B},${B}-${A}" \
    --shot-list multi,1,3,5,10 --multi_query off \
    --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image \
    --img_w 224 --img_h 224 --batch-size 6 --num_pos 4 --test-batch 4 \
    --lr 0.0001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999 \
    --epochs 100 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all \
    --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5 \
    --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0 \
    --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq \
    --lambda_ctm_tri 0.0 --lambda_ctm_id 0.0 \
    --shift_enable --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8 \
    --lambda_1 0.4 --lambda_2 0.01 \
    --cmship-random-split on \
    --baseline_mode "${MODE}" \
    --model_path "${MODEL_PATH}/" --log_path log_sactr/ --vis_log_path log_sactr/vis_log/
  # ---- 关键差异 (相对 run_cmship) -------------------------------------------
  #   --cmship-root "../Tri-band_vessel_dataset" : 切换到 Tri-band 数据根目录
  #   --lr 0.0001                                : 学习率降 10 倍 (域差距大, 防破坏特征)
  #   --epochs 100                               : 100 epoch (相对 CMShip 200 略短)
  #   --cmship-random-split on                   : 启用随机 train/test 划分协议
  #                                                (Tri-band 没有固定官方 split, 用随机划分公平评测)
  #   注: 此函数默认未在 main 中调用, 如需 Tri-band 实验请在 main() 中添加循环.
}

# =============================================================================
# 主流程 main : 串行依次跑 6 种 baseline_mode 在 CMShip 三组配对 + VAIS 上的训练.
#               每个 mode 内: CMShip vis-tir / vis-nir / tir-nir / VAIS vis-nir.
#               总共训练次数 = 6 (modes) × (3 + 1) = 24 次.
# =============================================================================
main() {
  # baseline 模式列表:
  #   full -> 权利要求 1 (独权) 全模块 SACTR (主表数据)
  #   b0~b4 -> 消融变体 (非权利要求范围, 用于消融对照)
  local modes=(full b0 b1 b2 b3 b4)

  # ---- CMShip: 每个 mode 跑 3 组模态配对 -----------------------------------
  for m in "${modes[@]}"; do
    run_cmship vis tir "${m}"   # 可见光 <-> 长波红外
    run_cmship vis nir "${m}"   # 可见光 <-> 近红外
    run_cmship tir nir "${m}"   # 长波红外 <-> 近红外
  done

  # ---- VAIS: 每个 mode 跑 1 次 (仅 vis-nir 模态对) -------------------------
  # 注: VAIS 训练依赖 CMShip vis-tir best checkpoint, 因此必须在 CMShip
  #     full 模式跑完后再启动 VAIS, 否则 --resume 文件不存在会报错.
  for m in "${modes[@]}"; do
    run_vais "${m}"
  done

  # (可选) Tri-band: 如需启用, 取消下方注释 ----------------------------------
  # for m in "${modes[@]}"; do
  #   run_triband vis tir "${m}"
  #   run_triband vis nir "${m}"
  #   run_triband tir nir "${m}"
  # done
}

# 入口: 接受任意命令行参数透传给 main (当前 main 未使用 $@, 仅作扩展占位)
main "$@"
