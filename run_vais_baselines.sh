#!/usr/bin/env bash
# =============================================================================
# 文件: run_vais_baselines.sh
# 用途: VAIS 跨模态船舶 ReID 数据集上 SACTR 框架的 baseline 消融实验脚本
#       仅在 vis<->nir 单一模态对上, 串行运行 b0~b4 共 5 个 baseline 配置.
#       与 run_cmship_baselines.sh 的区别:
#         (1) 数据集换为 VAIS (../VAISReID-dataset);
#         (2) 输入分辨率降为 128x128 (VAIS 数据集原图较小);
#         (3) epochs 从 70 减为 60 (数据规模较小, 收敛更快);
#         (4) **加载 CMShip 上预训练好的 SACTR ckpt** 作为 warm-start,
#             即先在 CMShip vis-tir 上学到模态不变特征, 再迁移到 VAIS vis-nir.
#
# 重要声明:
#   本脚本启动的 b0~b4 配置 **不在本专利权利要求保护范围内**,
#   仅用于消融对照 (ablation control).
#   - b0: 完全裸 ResNet-50, 仅 ID + Triplet 损失
#   - b1~b4: 逐步加入对照模块 (具体见 train.py 中 baseline_mode 分支)
#   真正受权利要求保护的完整 SACTR 配置, 由 run_vais_sactr.sh 启动.
#
# 数据集:
#   VAIS (Visible-Infrared Ship dataset, ../VAISReID-dataset)
#   - vis: 可见光 (RGB)
#   - nir: 近红外 (Near IR)
#   该数据集仅含 vis-nir 双模态对, 无 tir 模态.
#   评测协议: gallery_shot_per_cam=1, gallery_repeats=10, image-level.
#
# 对应专利权利要求 (按 v19 编号; 仅作对照, 不被保护):
#   本脚本启动的 b0~b4 不实现以下任何一项权利要求:
#   - 权利要求 4 (XRA 模块, 自/跨重建对齐 ℒ_xra)   : λ_xra^sr / λ_xra^cr / β_xra
#   - 权利要求 3 (CTM 模块, 跨令牌混合 + ℒ_loc)    : λ_ctm / λ_ctm^corr / r_loc / α_mix / δ_ctm
#   - 权利要求 6 (SHIFT 模块, 邻域扩展 ℒ_shift)    : λ_shift^align / λ_id^aux / m_center
#   - 权利要求 3 (CTQ 跨模态令牌队列, 属权 3 一部分): --use_ctq
#
# ---------------------------------------------------------------------------
# 关键超参对照表 (与专利符号对应):
# ---------------------------------------------------------------------------
#   命令行参数              | 专利符号          | 含义
#   ------------------------|------------------|----------------------------------
#   --lambda_xra_sr        | λ_xra^sr         | XRA 自重建损失权重
#   --lambda_xra_cr        | λ_xra^cr         | XRA 跨模态重建损失权重
#   --xra_beta             | β_xra            | XRA mixup 系数 β
#   --ctm_lambda           | λ_ctm            | CTM 主损失权重
#   --lambda_ctm_corr      | λ_ctm^corr       | CTM 相关性正则权重
#   --ctm_corr_radius      | r_corr           | CTM 相关性窗口半径
#   --alpha_mix            | α_mix            | CTM mixup 比例 α
#   --ctm_delta            | δ_ctm            | CTM 边界裕度 δ
#   --lambda_shift_align   | λ_shift^align    | SHIFT 模态对齐权重
#   --lambda_id_aux        | λ_id^aux         | 辅助 ID 损失权重
#   --shift_center_m       | m_center         | SHIFT 中心约束 margin
#   --lambda_1             | λ_1              | 总损失第 1 项权重 (ID)
#   --lambda_2             | λ_2              | 总损失第 2 项权重 (Triplet)
# =============================================================================

# 严格模式: 任一命令失败立即退出 / 未定义变量报错 / 管道中任一失败均退出
set -euo pipefail

# -----------------------------------------------------------------------------
# 训练硬件配置
# -----------------------------------------------------------------------------
# GPU 选择: 单卡运行
# 显存需求: ResNet-50 + batch_size=6 + 128x128 输入 ≈ 5 GB 显存
GPU_ID=0

# baseline 实验 checkpoint 输出根目录 (与 SACTR 主实验目录隔离)
CKPT_BASE="/root/autodl-tmp/sactr_checkpoints_baseline"
mkdir -p "$CKPT_BASE"  # 确保输出目录存在

# -----------------------------------------------------------------------------
# 预训练 checkpoint 路径 (warm-start 来源)
# -----------------------------------------------------------------------------
# 该 ckpt 是 SACTR 完整模型在 CMShip vis-tir 上训练得到的 best 权重,
# 用作 VAIS vis-nir 迁移训练的起点. 即使 baseline_mode 关闭了 SACTR 模块,
# 该 ckpt 提供的 backbone 特征仍能加速 baseline 的收敛 (尤其是 ID 头).
# 文件命名约定: cmship_{modal-pair}_sactr_p{P}_n{K}_lr_{lr}_seed_{s}_{optim}_best.t
#               cmship | vis-tir | sactr | p4(num_pos=4) | n6(batch=6) | lr=0.001 | seed=0 | adam | best
PRETRAIN="/root/autodl-tmp/sactr_checkpoints/cmship_vis-tir_sactr_p4_n6_lr_0.001_seed_0_adam_best.t"

# -----------------------------------------------------------------------------
# 公共训练参数 (所有 baseline 模式共享)
# -----------------------------------------------------------------------------
COMMON_ARGS=(
  --dataset cmship                          # 数据集类型走 cmship 加载逻辑 (VAIS 与 CMShip 共用同一 dataloader)
  --cmship-root "../VAISReID-dataset"       # 数据根目录指向 VAIS (注意虽然 --dataset 为 cmship)
  --modal-a vis --modal-b nir               # VAIS 仅含 vis 与 nir 两种模态
  --eval-directions vis-nir,nir-vis         # 双向评测: vis→nir 与 nir→vis 检索 mAP / CMC
  --shot-list multi,1,3,5,10                # 评测 shot 数: multi (全 gallery), 以及 1/3/5/10-shot
  --multi_query off                         # 单 query 评测模式
  --gallery_shot_per_cam 1                  # 每相机视角下 gallery 抽样 1 张
  --gallery_repeats 10                      # gallery 抽样重复 10 次, 取均值
  --gallery_seed 0                          # 抽样随机种子 (复现性)
  --eval_level image                        # 图像级评测粒度
  --img_w 128 --img_h 128                   # VAIS 原图较小, 使用 128x128 输入
  --batch-size 6                            # batch 中 ID 数 (PK 采样的 P)
  --num_pos 4                               # 每 ID 正样本数 (PK 采样的 K), 实际 batch = 24
  --test-batch 4                            # 测试 batch
  --lr 0.001                                # 学习率 1e-3
  --optim adam                              # Adam 优化器
  --weight-decay 5e-4                       # L2 权重衰减
  --adam-beta1 0.9                          # Adam β1
  --adam-beta2 0.999                        # Adam β2
  --epochs 60                               # 总训练 60 轮 (VAIS 较小, 60 轮足够收敛)
  --margin 0.3                              # Triplet margin
  --erasing_p 0.5                           # Random Erasing 概率
  --gpu ${GPU_ID}                           # GPU 编号
  --mode all                                # 训练 + 评测全流程
  # ----- 以下 SACTR 模块参数在 baseline_mode=b0~b4 下被 train.py 内部强制关闭 -----
  --lambda_xra_sr 0.5                       # 专利符号 λ_xra^sr (baseline 下不生效)
  --lambda_xra_cr 0.5                       # 专利符号 λ_xra^cr (baseline 下不生效)
  --xra_beta 0.5                            # 专利符号 β_xra (baseline 下不生效)
  --ctm_lambda 0.5                          # 专利符号 λ_ctm (baseline 下不生效)
  --lambda_ctm_corr 0.01                    # 专利符号 λ_ctm^corr (baseline 下不生效)
  --ctm_corr_radius 3                       # 专利符号 r_corr=3 (专利默认; baseline 下不生效)
  --ctm_dim 0                               # CTM 投影维度 (0=自动)
  --alpha_mix 0.5                           # 专利符号 α_mix=0.5 (专利默认; baseline 下不生效)
  --ctm_delta 0.15                          # 专利符号 δ_ctm (baseline 下不生效)
  --use_ctq                                 # CTQ 队列开关 (baseline 下不生效)
  --lambda_ctm_tri 0.0                      # CTM 三元组分量权重
  --lambda_ctm_id 0.0                       # CTM ID 分量权重
  --shift_enable                            # SHIFT 开关 (baseline 下不生效)
  --lambda_shift_align 0.05                 # 专利符号 λ_shift^align (baseline 下不生效)
  --shift_triplet_mode random               # SHIFT 三元组采样模式
  --lambda_id_aux 0.1                       # 专利符号 λ_id^aux (baseline 下不生效)
  --shift_center_m 0.8                      # 专利符号 m_center (baseline 下不生效)
  --lambda_1 0.4                            # 专利符号 λ_1: ID 项权重
  --lambda_2 0.01                           # 专利符号 λ_2: Triplet 项权重
  --model_path "${CKPT_BASE}/"              # checkpoint 输出路径
  --log_path log_sactr/                     # 日志目录
  --vis_log_path log_sactr/vis_log/         # TensorBoard 目录
)

# -----------------------------------------------------------------------------
# 主循环: 5 个 baseline 模式串行执行 (单 GPU, 独占显存)
# 每次调用 train.py 时 --resume 指向 CMShip 上预训练的 SACTR best ckpt,
# 实现 backbone 权重 warm-start.
# -----------------------------------------------------------------------------
modes=(b0 b1 b2 b3 b4)
for m in "${modes[@]}"; do
  # 实验标识打印, 便于在串行日志中定位
  echo "=== VAIS baseline ${m} vis<->nir ==="
  # 启动一次 baseline 训练:
  #   --baseline_mode ${m}: 选择 b0~b4 中的某一种消融配置
  #   --resume ${PRETRAIN}: 从 CMShip 预训练 ckpt 加载 backbone 权重 (跨数据集迁移)
  #                        注: --resume 仅加载权重, 不恢复 optimizer / epoch 计数
  python3 train.py --baseline_mode "${m}" --resume "${PRETRAIN}" "${COMMON_ARGS[@]}"
done
