#!/usr/bin/env bash
# =============================================================================
# 文件名     : run_vais_main.sh
# 用途       : SACTR 在 VAIS (Visible-Aerial Infrared Ship) 公开数据集上的
#              主实验入口脚本 (单次运行, 保存 best checkpoint).
#              迁移策略: 以 CMShipReID 上预训练好的 vis-tir best checkpoint
#              作为 --resume 初始化, 在 VAIS 上做小分辨率 (128x128) 跨模态微调.
#
# 数据集     : VAISReID-dataset (公开 VAIS 船舶可见光/红外 ReID 子集)
#              数据路径: ../VAISReID-dataset (相对当前 sh 所在目录)
#              注意: 这里用 cmship 数据解析器加载 VAIS, 因为两数据集协议一致;
#              模态对仅有 vis<->nir 一种, 因此本脚本只跑一次训练.
#
# 对应专利权利要求 (按 v19 编号) :
#   - 权利要求 1     : 独权 — 端到端 6 步跨模态训练框架 (SACTR 全模块组合).
#   - 权利要求 3 (CTM, 含 CTQ + 局部性掩码 + ℒ_loc) /
#     权利要求 4 (XRA, 含 ℒ_xra) /
#     权利要求 6 (ShiftExpand 邻域扩展, 含 ℒ_shift) :
#     与 CMShip 主实验一致, λ 系数沿用同一组配置, 体现"超参跨数据集鲁棒性".
#   - 权利要求 9     : 总损失 ℒ_total (8 项加权)
#                      ℒ_total = λ1·L_ID + λ2·L_TRI + λ_CTM·L_CTM +
#                                λ_loc·L_loc + λ_XRA·(SR+CR) + λ_SHIFT·L_shift + ...
#   - baseline_mode=full : 完整模型, 对应权利要求 1 独权的完整 6 步流程 (非消融对照).
#
# 关键超参对照表 (与 run_cmship_main.sh 完全一致 — 见该文件 banner):
#   --lambda_xra_sr / --lambda_xra_cr / --xra_beta              -> XRA          权 4
#   --ctm_lambda / --lambda_ctm_corr / --alpha_mix / --ctm_delta / --use_ctq
#                                                               -> CTM (含 CTQ) 权 3
#   --lambda_shift_align / --lambda_id_aux / --shift_center_m   -> ShiftExpand  权 6
#   --lambda_1 / --lambda_2                                     -> 总损失       权 9
#
# 训练硬件背景: 单卡 NVIDIA GPU, 128x128 小分辨率 + bs=6 显存占用更低,
#              支持低端卡或共享集群环境.
# =============================================================================

# 严格模式: 任何命令失败/未定义变量/管道错误均立刻终止脚本.
set -euo pipefail

# ---- 硬件 / 路径配置 --------------------------------------------------------
GPU_ID=0                                            # 训练 GPU 卡号 (单卡)
CKPT_MAIN="/root/autodl-tmp/sactr_checkpoints"      # 复用 CMShip 主实验的 checkpoint 目录
mkdir -p "$CKPT_MAIN"                               # 防御性创建 (即便已存在也不会出错)

# ---- 前置 checkpoint 加载 ---------------------------------------------------
# PRETRAIN 指向 run_cmship_main.sh 训练出的 vis-tir best 权重.
# 文件名编码训练超参: p4 (num_pos=4) / n6 (batch=6) / lr_0.001 / seed_0 / adam.
# 通过 --resume 加载, 实现 "CMShip 大数据集预训练 -> VAIS 小数据集微调" 的迁移.
PRETRAIN="${CKPT_MAIN}/cmship_vis-tir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t"

# ---- 主训练命令 -------------------------------------------------------------
# 启动 SACTR 训练: 加载 PRETRAIN -> 在 VAIS 上继续 100 epoch 微调 ->
# 保存新的 best checkpoint 到 model_path.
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
  --baseline_mode full \
  --resume "${PRETRAIN}" \
  --model_path "${CKPT_MAIN}/" --log_path log_sactr/ --vis_log_path log_sactr/vis_log/
# ---- 参数逐项注释 -----------------------------------------------------------
#   --dataset cmship --cmship-root "../VAISReID-dataset"
#                              : 用 cmship 数据加载器解析 VAIS 子集 (协议兼容)
#   --modal-a vis --modal-b nir : VAIS 仅有 vis<->nir 一对模态
#   --eval-directions vis-nir,nir-vis
#                              : 双向检索协议 (query→gallery 两个方向各算一次 mAP/CMC)
#   --shot-list multi,1,3,5,10 : 评测时分别在 multi-shot / 1/3/5/10-shot 下报告指标
#   --multi_query off          : 标准 single-query 模式 (每个 probe 单图查询)
#   --gallery_shot_per_cam 1   : 每相机 gallery 抽 1 张, 防止同相机泄露
#   --gallery_repeats 10       : gallery 采样重复 10 次取平均, 降低随机抖动
#   --gallery_seed 0           : 固定采样种子, 保证跑分可复现
#   --eval_level image         : 图像级评测 (非 track-level)
#   --img_w 128 --img_h 128    : VAIS 原图较小, 用 128x128 而非 CMShip 的 224x224
#   --batch-size 6 --num_pos 4 : PK 采样 — 每 batch 6 个身份, 每个身份 4 张同 ID 样本
#                                (实际 batch tensor 大小 6*4=24)
#   --test-batch 4             : 评测时小 batch 降低显存
#   --lr 0.001 --optim adam    : Adam 优化器, 基础学习率 1e-3
#   --weight-decay 5e-4        : L2 正则防过拟合
#   --adam-beta1 0.9 --adam-beta2 0.999 : Adam 标准动量
#   --epochs 100               : 微调 100 epoch
#   --margin 0.3               : Triplet loss margin
#   --erasing_p 0.5            : Random Erasing 数据增强概率
#   --gpu 0 --mode all         : 使用 GPU0, mode=all 表示训练阶段使用全部模态数据
#   --lambda_xra_sr 0.5 / --lambda_xra_cr 0.5 / --xra_beta 0.5
#                              : 【权利要求 4 - XRA 自/跨重建对齐】λ_SR / λ_CR / β_XRA
#   --ctm_lambda 0.5           : 【权利要求 3 - CTM】λ_CTM 主损失权重
#   --lambda_ctm_corr 0.01     : 【权利要求 3 - CTM】λ_loc 局部性掩码正则 (ℒ_loc)
#   --ctm_corr_radius 3 --ctm_dim 0
#                              : CTM 局部性掩码半径 r_loc=3 (专利默认) / 通道维操作设置 (权 3)
#   --alpha_mix 0.5            : 【权利要求 3 - CTM】跨模态通道 mix-up 系数 α=0.5 (专利默认)
#   --ctm_delta 0.15           : 【权利要求 3 - CTM】triplet margin δ
#   --use_ctq                  : 【权利要求 3 - CTM】启用 CTQ 跨模态令牌队列 (权 3 一部分)
#   --lambda_ctm_tri 0.0 --lambda_ctm_id 0.0
#                              : 关闭 CTM 内置 tri/id (避免与主损失重复计算)
#   --shift_enable             : 【权利要求 6 - ShiftExpand 邻域扩展】启用邻域扩展分支
#   --lambda_shift_align 0.05  : 【权利要求 6】λ_SHIFT 邻域对齐损失权重 (ℒ_shift)
#   --shift_triplet_mode random : 【权利要求 6】Shift 内 triplet 随机采样模式
#   --lambda_id_aux 0.1        : 【权利要求 6】Shift 分支辅助 ID 损失权重
#   --shift_center_m 0.8       : 【权利要求 6】ShiftExpand center 间隔 m
#   --lambda_1 0.4 --lambda_2 0.01
#                              : 【权利要求 9 - 总损失 ℒ_total】λ_ID 主 ID 系数 / λ_TRI 全局对齐系数
#   --baseline_mode full       : 启用完整模型 (MFA+CTM+XRA+ShiftExpand), 对应权利要求 1 独权
#   --resume "${PRETRAIN}"     : 加载 CMShip 上训练的 vis-tir best 权重作为初始化,
#                                实现迁移学习 (warm-start), 提升 VAIS 小数据集收敛速度
#   --model_path "${CKPT_MAIN}/"
#                              : best checkpoint 保存目录 (与 CMShip 共用)
#   --log_path log_sactr/      : 文本日志路径
#   --vis_log_path log_sactr/vis_log/
#                              : 可视化日志路径 (供 tensorboard 等读取)
