#!/usr/bin/env bash
# =============================================================================
# 文件名     : run_cmship_main.sh
# 用途       : SACTR (Spectral-Aware Cross-modal Transformer Re-identification)
#              在 CMShipReID (跨模态船舶重识别) 数据集上的主实验入口脚本.
#              一次性跑完三组模态配对: vis<->tir, vis<->nir, tir<->nir,
#              并将训练得到的 best checkpoint 保存到 ${CKPT_MAIN}/, 供 VAIS /
#              Tri-band 数据集做迁移初始化 (resume) 使用.
#
# 数据集     : CMShipReID-dataset (跨模态可见光 / 长波红外 / 近红外船舶 ReID)
#              数据路径: ../CMshipReID-dataset (相对当前 sh 所在目录)
#              评测协议: 多 shot 配置 (multi,1,3,5,10), single-query (multi_query=off),
#                       per-camera shot 划分 (gallery_shot_per_cam=1),
#                       每次评测随机重复 10 次取平均 (gallery_repeats=10).
#
# 对应专利权利要求 (按 v19 编号) :
#   - 权利要求 1     : 独立权利要求 — 端到端 6 步跨模态训练框架
#                      (光谱感知双流 Transformer + MFA + CTM + XRA + ShiftExpand + 总损失)
#   - 权利要求 3     : CTM 模块 — 跨令牌混合器 (Cross-Token Mixer, 含 CTQ + 局部性掩码 + ℒ_loc)
#                      (--ctm_lambda   CTM 主损失权重 λ_CTM,
#                       --lambda_ctm_corr 局部性掩码正则 λ_loc,
#                       --ctm_corr_radius 局部性掩码半径,
#                       --alpha_mix    通道 mix-up 比例 α,
#                       --ctm_delta    margin δ,
#                       --use_ctq      启用 CTQ 跨模态令牌队列, 属于权利要求 3 一部分)
#   - 权利要求 4     : XRA 模块 — 自/跨重建对齐 (含 ℒ_xra)
#                      (--lambda_xra_sr 自重建分量 λ_SR (Self-Reconstruction),
#                       --lambda_xra_cr 跨模态重建分量 λ_CR (Cross-Reconstruction),
#                       --xra_beta     XRA 混合 / 温度系数 β)
#   - 权利要求 6     : ShiftExpand 邻域扩展模块 (含 ℒ_shift)
#                      (--shift_enable             开启邻域扩展分支,
#                       --lambda_shift_align       邻域对齐损失 λ_SHIFT,
#                       --shift_triplet_mode       triplet 采样模式,
#                       --lambda_id_aux            辅助 ID 损失系数,
#                       --shift_center_m           Center loss margin m)
#   - 权利要求 9     : 总损失 ℒ_total (8 项加权求和)
#                      ℒ_total = λ1·L_ID + λ2·L_TRI + λ_CTM·L_CTM +
#                                λ_loc·L_loc + λ_XRA·(SR+CR) + λ_SHIFT·L_shift + ...
#                      (本脚本中 --lambda_1=0.4 对应 λ_ID 系数,
#                       --lambda_2=0.01 对应 λ_TRI 全局加权 (γ_align 在代码内固定))
#   - baseline_mode=full : 启用专利所有模块, 对应权利要求 1 的完整 6 步流程.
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
# 训练硬件背景: 单卡 NVIDIA GPU (AutoDL 平台 /root/autodl-tmp 持久卷).
# =============================================================================

# 开启严格模式: -e 任何命令非零即退出; -u 引用未定义变量即报错;
#              -o pipefail 管道中任何一段失败即视为整体失败.
# 目的是确保训练脚本一旦出错立刻终止, 避免空跑浪费 GPU 时间.
set -euo pipefail

# ---- 硬件 / 路径配置 --------------------------------------------------------
GPU_ID=0                                            # 训练使用的 GPU 卡号 (单卡训练)
CKPT_MAIN="/root/autodl-tmp/sactr_checkpoints"      # 主实验 checkpoint 落盘路径
                                                    # 该目录会被 VAIS / Tri-band 脚本作为 resume 起点
mkdir -p "$CKPT_MAIN"                               # 不存在则递归创建, 防止 torch.save 失败

# ---- 通用训练参数 (三组配对共用) -------------------------------------------
# 注: 使用 bash 数组保存, 后续 "${COMMON_ARGS[@]}" 展开可避免空格转义问题.
COMMON_ARGS=(
  --dataset cmship --cmship-root "../CMshipReID-dataset"      # 数据集类型 + 根目录 (相对路径)
  --shot-list multi,1,3,5,10 --multi_query off                # 评测 shot 协议: multi/1/3/5/10-shot;
                                                              # multi_query=off 表示标准 single-query 检索
  --gallery_shot_per_cam 1 --gallery_repeats 10 --gallery_seed 0 --eval_level image
                                                              # gallery 构造: 每相机抽 1 张, 重复 10 次取均值,
                                                              # 固定种子 0 保证可复现; eval_level=image 即图像级 mAP/CMC
  --img_w 224 --img_h 224 --batch-size 6 --num_pos 4 --test-batch 4
                                                              # 输入分辨率 224x224 (ImageNet 风格);
                                                              # batch_size=6 (P x K 采样, P=6 身份 / K=num_pos=4 同身份样本),
                                                              # 实际每 step 有 24 张图; test-batch=4 控制评测显存
  --lr 0.001 --optim adam --weight-decay 5e-4 --adam-beta1 0.9 --adam-beta2 0.999
                                                              # 优化器: Adam, 基础学习率 1e-3, weight_decay=5e-4 防过拟合
  --epochs 100 --margin 0.3 --erasing_p 0.5 --gpu ${GPU_ID} --mode all
                                                              # 训练 100 epoch; triplet margin=0.3;
                                                              # 随机擦除概率 0.5 (Random Erasing 数据增强);
                                                              # mode=all 表示 query+gallery 全模态参与训练
  --lambda_xra_sr 0.5 --lambda_xra_cr 0.5 --xra_beta 0.5      # 【权利要求 4 - XRA 自/跨重建对齐】
                                                              #   λ_SR  = 0.5 自重建分量 (Self-Reconstruction)
                                                              #   λ_CR  = 0.5 跨模态重建分量 (Cross-Reconstruction)
                                                              #   β_XRA = 0.5 XRA 混合 / 温度系数
  --ctm_lambda 0.5 --lambda_ctm_corr 0.01 --ctm_corr_radius 3 --ctm_dim 0
                                                              # 【权利要求 3 - CTM 跨令牌混合器 (含局部性掩码 ℒ_loc)】
                                                              #   λ_CTM = 0.5  CTM 主损失权重
                                                              #   λ_loc = 0.01 局部性掩码正则 (ℒ_loc)
                                                              #   ctm_corr_radius = 3 局部性掩码半径 (邻域窗, 专利默认)
                                                              #   ctm_dim = 0 表示沿通道维操作
  --alpha_mix 0.5 --ctm_delta 0.15 --use_ctq                  # 【权利要求 3 - CTM 续】
                                                              #   α_mix = 0.5  通道 mix-up 强度 (专利默认)
                                                              #   δ_CTM = 0.15 CTM triplet margin
                                                              #   --use_ctq    启用 CTQ 跨模态令牌队列 (权 3 一部分)
  --lambda_ctm_tri 0.0 --lambda_ctm_id 0.0                    # 关闭 CTM 内部 triplet / ID 子损失
                                                              # (主版本里这两项由主 triplet/ID 承担, 避免重复加权)
  --shift_enable --lambda_shift_align 0.05 --shift_triplet_mode random --lambda_id_aux 0.1 --shift_center_m 0.8
                                                              # 【权利要求 6 - ShiftExpand 邻域扩展 (含 ℒ_shift)】
                                                              #   --shift_enable 开启邻域扩展分支
                                                              #   λ_SHIFT  = 0.05 邻域对齐损失权重
                                                              #   shift_triplet_mode=random 随机正负采样
                                                              #   λ_ID_aux = 0.1  辅助 ID 损失
                                                              #   m_center = 0.8  ShiftExpand center 间隔
  --lambda_1 0.4 --lambda_2 0.01                              # 【权利要求 9 - 总损失 ℒ_total (8 项)】
                                                              #   λ1 = 0.4  主 ID 损失系数 (L_ID)
                                                              #   λ2 = 0.01 全局 triplet / 对齐损失系数 (≈γ_align)
  --baseline_mode full                                        # 启用完整模型 (MFA+CTM+XRA+ShiftExpand),
                                                              # 对应权利要求 1 独权的完整 6 步流程 (非消融)
  --model_path "${CKPT_MAIN}/" --log_path log_sactr/ --vis_log_path log_sactr/vis_log/
                                                              # checkpoint / 文本日志 / 可视化日志输出路径
)

# ---- 训练单组模态配对的函数封装 --------------------------------------------
# 参数: $1 = modal-a (query 端模态), $2 = modal-b (gallery 端模态)
# 行为: 启动 python3 train.py 训练 100 epoch, 同时评测两个方向 (A->B, B->A).
train_pair() {
  local A=$1; local B=$2
  echo "=== CMShip main ${A}<->${B} ==="
  # 启动主训练程序: train.py 内部会加载 SACTR 模型 (model.py + sactr_blocks.py)
  # 并按 COMMON_ARGS 中指定的全模块组合优化总损失 L.
  python3 train.py \
    --modal-a "${A}" --modal-b "${B}" \
    --eval-directions "${A}-${B},${B}-${A}" \
    "${COMMON_ARGS[@]}"
  #   --modal-a / --modal-b   : 指定本次训练涉及的两种模态 (会触发 dual-stream backbone)
  #   --eval-directions       : 评测时同时计算 A→B 和 B→A 两个检索方向的 mAP / Rank-1,
  #                             体现跨模态 ReID 的双向对称协议
  #   "${COMMON_ARGS[@]}"     : 展开上面定义的通用超参数组
}

# ---- 主流程: 依次训练 3 组模态配对 -----------------------------------------
# 顺序: vis-tir -> vis-nir -> tir-nir.
# vis-tir 训出的 best checkpoint 也会被 VAIS / Tri-band 实验脚本作为 --resume 起点使用.
train_pair vis tir    # 可见光 <-> 长波红外
train_pair vis nir    # 可见光 <-> 近红外
train_pair tir nir    # 长波红外 <-> 近红外
