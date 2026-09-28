#!/usr/bin/env bash
# =============================================================================
# 文件: run_cmship_baselines.sh
# 用途: CMShip 跨模态船舶 ReID 数据集 上 SACTR 框架的 baseline 消融实验脚本
#       依次在 vis<->tir, vis<->nir, tir<->nir 三个模态对上,
#       串行运行 b0/b1/b2/b3/b4 共 5 个 baseline 配置,
#       用于消融实验对照, 不保存主模型 checkpoint (仅占位写到 baseline 目录).
#
# 重要声明:
#   本脚本对应的所有运行配置 (b0~b4) 均 **不在本专利权利要求保护范围内**,
#   仅用于消融对照 (ablation control), 用以量化 SACTR 各创新模块带来的增益.
#   - b0: 完全裸 ResNet-50, 仅 ID + Triplet 损失 (论文中的 "Baseline")
#   - b1: + Cross-modal Triplet (跨模态三元组)
#   - b2: + 简单特征对齐 (无 CTM)
#   - b3: + 基础 mixup (无 SHIFT)
#   - b4: 其他对照配置 (具体见 train.py 中 baseline_mode 分支)
#   真正受权利要求保护的完整 SACTR 配置, 由 run_*_sactr.sh 启动 (见同目录).
#
# 数据集:
#   CMShip 跨模态船舶 ReID 数据集 (../CMshipReID-dataset)
#   - vis: 可见光 (RGB)
#   - tir: 远红外 (Thermal IR, 8~14 μm)
#   - nir: 近红外 (Near IR, 0.7~1.0 μm)
#   评测协议: gallery_shot_per_cam=1, gallery_repeats=10, image-level eval
#
# 对应专利权利要求 (按 v19 编号; 仅作对照, 不被保护):
#   本脚本启动的 b0~b4 不实现以下任何一项权利要求:
#   - 权利要求 4 (XRA 模块, 自/跨重建对齐 ℒ_xra)   : --lambda_xra_sr / --lambda_xra_cr / --xra_beta
#   - 权利要求 3 (CTM 模块, 跨令牌混合 + ℒ_loc)    : --ctm_lambda / --lambda_ctm_corr / --ctm_corr_radius
#   - 权利要求 6 (SHIFT 模块, 邻域扩展 ℒ_shift)    : --shift_enable / --lambda_shift_align
#   - 权利要求 3 (CTQ 跨模态令牌队列, 属权 3 一部分): --use_ctq
#   注: COMMON_ARGS 中虽出现上述参数, 但 baseline_mode=b0~b4 会在 train.py
#       内部强制覆盖 / 关闭对应模块, 故实际运行时这些 λ 不生效.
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
# GPU 选择: 单卡运行 (CUDA_VISIBLE_DEVICES=0); 多卡环境请自行调整
# 显存需求: ResNet-50 + batch_size=6 + 224x224 输入 ≈ 8 GB 显存
GPU_ID=0

# baseline 实验 checkpoint 输出根目录 (与 SACTR 主实验目录隔离, 避免覆盖最优模型)
# 注: baseline 通常不保存中间 ckpt, 该目录仅用于日志和最终轮次模型占位
CKPT_BASE="/root/autodl-tmp/sactr_checkpoints_baseline"
mkdir -p "$CKPT_BASE"  # 确保输出目录存在, 不存在则递归创建

# -----------------------------------------------------------------------------
# 公共训练参数 (所有 baseline 模式共享, 通过 bash 数组拼接传入 train.py)
# 注: 数组形式可避免参数被 word-splitting 破坏, 安全传递含空格路径
# -----------------------------------------------------------------------------
COMMON_ARGS=(
  --dataset cmship                          # 数据集标识符 (cmship: 跨模态船舶 ReID)
  --cmship-root "../CMshipReID-dataset"     # CMShip 数据集根目录 (相对项目根)
  --shot-list multi,1,3,5,10                # 评测 shot 数: multi (全 gallery), 以及 1/3/5/10-shot
  --multi_query off                         # 是否启用 multi-query 评测 (off: 单 query 模式)
  --gallery_shot_per_cam 1                  # 每相机视角下 gallery 抽样数 (检索协议: 1 张/相机)
  --gallery_repeats 10                      # gallery 抽样重复次数, 取平均以稳定指标
  --gallery_seed 0                          # gallery 抽样随机种子 (复现性)
  --eval_level image                        # 评测粒度: image (逐图) / track (轨迹级)
  --img_w 224 --img_h 224                   # 输入图像尺寸 224x224 (ImageNet 预训练标准)
  --batch-size 6                            # 训练 batch 大小 = 6 个 ID
  --num_pos 4                               # 每个 ID 采样的正样本数 (PK 采样: P=6, K=4 → 实际 batch=24)
  --test-batch 4                            # 测试阶段 batch 大小 (显存友好)
  --lr 0.001                                # 初始学习率 1e-3 (Adam 推荐起点)
  --optim adam                              # 优化器: Adam (β1=0.9, β2=0.999)
  --weight-decay 5e-4                       # L2 权重衰减系数 (防过拟合)
  --adam-beta1 0.9                          # Adam 一阶矩衰减
  --adam-beta2 0.999                        # Adam 二阶矩衰减
  --epochs 70                               # 训练总轮数 70 epoch
  --margin 0.3                              # Triplet Loss 间隔 margin = 0.3
  --erasing_p 0.5                           # Random Erasing 数据增广概率 0.5
  --gpu ${GPU_ID}                           # 使用的 GPU 编号 (单卡)
  --mode all                                # 训练模式: all (训练 + 评测全流程)
  # ----- 以下 XRA / CTM / SHIFT λ 参数在 baseline_mode=b0~b4 下被 train.py 强制关闭 -----
  --lambda_xra_sr 0.5                       # 专利符号 λ_xra^sr: XRA 自重建权重 (baseline 下不生效)
  --lambda_xra_cr 0.5                       # 专利符号 λ_xra^cr: XRA 跨模态重建权重 (baseline 下不生效)
  --xra_beta 0.5                            # 专利符号 β_xra: XRA mixup 系数 (baseline 下不生效)
  --ctm_lambda 0.5                          # 专利符号 λ_ctm: CTM 主损失权重 (baseline 下不生效)
  --lambda_ctm_corr 0.01                    # 专利符号 λ_ctm^corr: CTM 相关性正则 (baseline 下不生效)
  --ctm_corr_radius 3                       # 专利符号 r_corr=3 (专利默认): CTM 相关性半径 (baseline 下不生效)
  --ctm_dim 0                               # CTM 投影维度 (0 表示自动从 backbone 推断)
  --alpha_mix 0.5                           # 专利符号 α_mix=0.5 (专利默认): CTM mixup 比例 (baseline 下不生效)
  --ctm_delta 0.15                          # 专利符号 δ_ctm: CTM 边界裕度 (baseline 下不生效)
  --use_ctq                                 # 启用 CTQ 跨模态队列 (baseline 下不生效)
  --lambda_ctm_tri 0.0                      # CTM 三元组分量 (此处禁用, 由 SHIFT 接管三元组)
  --lambda_ctm_id 0.0                       # CTM ID 分量 (此处禁用, 由主 ID 损失接管)
  --shift_enable                            # 启用 SHIFT 跨模态对齐 (baseline 下不生效)
  --lambda_shift_align 0.05                 # 专利符号 λ_shift^align: SHIFT 对齐权重 (baseline 下不生效)
  --shift_triplet_mode random               # SHIFT 三元组采样模式 (随机锚点)
  --lambda_id_aux 0.1                       # 专利符号 λ_id^aux: 辅助 ID 头权重 (baseline 下不生效)
  --shift_center_m 0.8                      # 专利符号 m_center: SHIFT 中心约束 margin (baseline 下不生效)
  --lambda_1 0.4                            # 专利符号 λ_1: 总损失中 ID 项权重
  --lambda_2 0.01                           # 专利符号 λ_2: 总损失中 Triplet 项权重
  --model_path "${CKPT_BASE}/"              # 模型 checkpoint 输出路径
  --log_path log_sactr/                     # 训练日志文本目录
  --vis_log_path log_sactr/vis_log/         # TensorBoard / 可视化日志目录
)

# -----------------------------------------------------------------------------
# 函数: train_pair
# 用途: 对单个模态对 (A, B) 在指定 baseline_mode 下启动一次 train.py 训练
# 参数: $1=A (源模态), $2=B (目标模态), $3=MODE (b0/b1/b2/b3/b4)
# -----------------------------------------------------------------------------
train_pair() {
  local A=$1; local B=$2; local MODE=$3
  # 打印当前实验标识, 便于在日志中定位某次具体运行
  echo "=== CMShip ${A}<->${B} (baseline=${MODE}) ==="
  # 启动 train.py: 训练 + 评测一次 baseline 实验
  # 注意: 此处不传 --resume, 即每次都从 ImageNet 预训练权重冷启动
  python3 train.py \
    --modal-a "${A}" --modal-b "${B}" \
    --eval-directions "${A}-${B},${B}-${A}" \
    --baseline_mode "${MODE}" \
    "${COMMON_ARGS[@]}"
    # --modal-a / --modal-b: 训练所用的两个模态分支
    # --eval-directions: 检索协议方向, 同时评测 A->B 与 B->A (双向 mAP / CMC)
    # --baseline_mode: 关键开关, 选择 b0~b4 中的某一种消融配置
    #                  (b0: 裸 ResNet-50; b1~b4: 逐步加入对照模块)
}

# -----------------------------------------------------------------------------
# 函数: main
# 用途: 顶层调度, 三个模态对 × 五个 baseline 共计 15 组实验串行运行
# -----------------------------------------------------------------------------
main() {
  # 5 种 baseline 模式 (消融对照, 均不在权利要求保护范围)
  local modes=(b0 b1 b2 b3 b4)
  # 3 个模态对: vis-tir, vis-nir, tir-nir (覆盖论文 Table 中所有跨模态组合)
  local pairs=("vis tir" "vis nir" "tir nir")
  for pair in "${pairs[@]}"; do
    set -- $pair      # 利用 bash 位置参数拆分模态对字符串为 $1, $2
    for m in "${modes[@]}"; do
      train_pair "$1" "$2" "$m"   # 串行执行单次实验, 保证显存独占
    done
  done
}

# 入口: 透传外层参数 (虽然本脚本未使用 $@, 但保留可扩展性)
main "$@"
