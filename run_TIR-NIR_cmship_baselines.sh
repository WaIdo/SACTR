#!/usr/bin/env bash
# =============================================================================
# 文件: run_TIR-NIR_cmship_baselines.sh
# 用途: CMShip 跨模态船舶 ReID 数据集上, **仅针对 tir<->nir 模态对** 的 baseline
#       消融实验脚本. 与 run_cmship_baselines.sh 的区别仅在于:
#       后者循环跑 vis-tir / vis-nir / tir-nir 三个模态对, 而本脚本只跑 tir-nir
#       (用于补做或单独复现 TIR-NIR 这一最难的模态组合).
#
# 为什么单独脚本只跑 tir-nir?
#   tir (远红外) 与 nir (近红外) 波段相近但成像机理不同,
#   两者之间的模态 gap 比 vis-tir / vis-nir 更微妙, 但样本相关性也最高,
#   论文 Table 中常作为 SACTR 增益最显著的对照场景, 因此独立成脚本便于重复实验.
#
# 重要声明:
#   本脚本启动的 b0~b4 配置 **不在本专利权利要求保护范围内**,
#   仅用于消融对照 (ablation control).
#   - b0: 完全裸 ResNet-50, 仅 ID + Triplet 损失
#   - b1~b4: 逐步加入对照模块 (具体见 train.py 中 baseline_mode 分支)
#   真正受权利要求保护的完整 SACTR 配置, 由 run_*_sactr.sh 启动.
#
# 数据集:
#   CMShip 跨模态船舶 ReID 数据集 (../CMshipReID-dataset)
#   - tir: 远红外 (Thermal IR, 8~14 μm) — 反映物体辐射的热分布
#   - nir: 近红外 (Near IR, 0.7~1.0 μm) — 接近可见光成像, 反射光为主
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
# 显存需求: ResNet-50 + batch_size=6 + 224x224 输入 ≈ 8 GB 显存
GPU_ID=0

# baseline 实验 checkpoint 输出根目录 (与 SACTR 主实验目录隔离)
CKPT_BASE="/root/autodl-tmp/sactr_checkpoints_baseline"
mkdir -p "$CKPT_BASE"  # 确保输出目录存在

# -----------------------------------------------------------------------------
# 公共训练参数 (所有 baseline 模式共享)
# -----------------------------------------------------------------------------
COMMON_ARGS=(
  --dataset cmship                          # CMShip 数据集标识符
  --cmship-root "../CMshipReID-dataset"     # 数据集根目录
  --shot-list multi,1,3,5,10                # 评测 shot 数: multi (全 gallery), 1/3/5/10-shot
  --multi_query off                         # 单 query 评测模式
  --gallery_shot_per_cam 1                  # 每相机视角下 gallery 抽样 1 张
  --gallery_repeats 10                      # gallery 抽样重复 10 次, 取均值
  --gallery_seed 0                          # 抽样随机种子
  --eval_level image                        # 图像级评测
  --img_w 224 --img_h 224                   # 输入图像尺寸 224x224
  --batch-size 6                            # batch 中 ID 数 (PK 采样 P)
  --num_pos 4                               # 每 ID 正样本数 (PK 采样 K), 实际 batch = 24
  --test-batch 4                            # 测试 batch
  --lr 0.001                                # 学习率 1e-3
  --optim adam                              # Adam 优化器
  --weight-decay 5e-4                       # L2 权重衰减
  --adam-beta1 0.9                          # Adam β1
  --adam-beta2 0.999                        # Adam β2
  --epochs 70                               # 总训练 70 轮 (与 CMShip 主实验一致)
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
# 函数: train_pair
# 用途: 对模态对 (A, B) 在指定 baseline_mode 下启动一次 train.py 训练
# 参数: $1=A (源模态), $2=B (目标模态), $3=MODE (b0/b1/b2/b3/b4)
# -----------------------------------------------------------------------------
train_pair() {
  local A=$1; local B=$2; local MODE=$3
  # 打印当前实验标识, 便于在日志中定位
  echo "=== CMShip ${A}<->${B} (baseline=${MODE}) ==="
  # 启动 train.py: 从 ImageNet 预训练权重冷启动 (不传 --resume)
  python3 train.py \
    --modal-a "${A}" --modal-b "${B}" \
    --eval-directions "${A}-${B},${B}-${A}" \
    --baseline_mode "${MODE}" \
    "${COMMON_ARGS[@]}"
    # --modal-a / --modal-b: 训练所用的两个模态分支 (此处恒为 tir / nir)
    # --eval-directions: 双向评测 A→B 与 B→A 的 mAP / CMC
    # --baseline_mode: 选择 b0~b4 中的某一种消融配置
}

# -----------------------------------------------------------------------------
# 函数: main
# 用途: 顶层调度, 仅在 tir-nir 这一个模态对上跑 5 个 baseline (共 5 组实验)
# -----------------------------------------------------------------------------
main() {
  # 5 种 baseline 模式 (消融对照, 均不在权利要求保护范围)
  local modes=(b0 b1 b2 b3 b4)
  # 仅 tir-nir 一个模态对 (与 run_cmship_baselines.sh 区别所在)
  local pairs=("tir nir")
  for pair in "${pairs[@]}"; do
    set -- $pair      # 拆分模态对字符串为 $1=tir, $2=nir
    for m in "${modes[@]}"; do
      train_pair "$1" "$2" "$m"   # 串行执行单次实验
    done
  done
}

# 入口: 透传外层参数
main "$@"
