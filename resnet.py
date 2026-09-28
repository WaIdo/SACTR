# ============================================================================
# 文件: resnet.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: ResNet 骨干网络定义 (基础 BasicBlock / Bottleneck + ResNet18/34/50/101/152)
#
# 与专利对应:
#   - resnet50 在 visible_module / thermal_module / base_resnet 中各被实例化一次
#     用于实现专利权 1/权 3 中的「模态特定初始编码层 + 共享 ResNet-50 骨干」
#     的双流骨干结构.
#   - 注意: 二者共享 ResNet-50 的 layer1-layer4 (即 base_resnet), 而 conv1+bn1+
#     relu+maxpool (stem) 在 visible_module / thermal_module 中独立, 实现「模态
#     特定 stem + 共享主体」的设计.
#
# 实现说明:
#   - 本文件基本沿用 torchvision 标准 ResNet 实现, 但允许调用方通过
#     last_conv_stride / last_conv_dilation 修改 layer4 的下采样行为,
#     便于在 ReID 场景下获得更高分辨率的特征图 (常用于细粒度任务).
#   - remove_fc 用于剥离 ImageNet 预训练权重中的 1000 类分类头, 使预训练
#     权重可被部分加载到不含 fc 的骨干 (本工程的 fc 由上层模块自定义).
# ============================================================================

import torch.nn as nn                       # PyTorch 神经网络模块, 提供卷积/BN/激活等基础层
import math                                 # 数学函数, 用于卷积权重的 Kaiming He 初始化标准差计算
import torch.utils.model_zoo as model_zoo   # PyTorch 模型权重远程下载工具, 用于加载 ImageNet 预训练参数

# 对外公开符号列表 (from resnet import * 时仅暴露这些名称)
__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152']

# 各深度 ResNet 在 PyTorch 官方下载源的 ImageNet 预训练权重 URL
# 文件名末尾的哈希为该权重二进制的校验前缀, 确保下载完整性
model_urls = {
  'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
  'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
  'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
  'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
  'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


def conv3x3(in_planes, out_planes, stride=1, dilation=1):
  """3x3 带零填充的卷积辅助构造器.

  这是 ResNet 中最常用的卷积形态: kernel=3, 用 padding=dilation 保持空间尺寸
  (在 stride=1 且 dilation=1 时输出尺寸与输入一致). 通过设置 dilation 可以
  无参数地扩大感受野 (常用于分割/检测), 在本工程中默认 dilation=1.

  Args:
      in_planes (int): 输入通道数 C_in.
      out_planes (int): 输出通道数 C_out.
      stride (int): 卷积步长, =1 时保持空间分辨率, =2 时下采样一半.
      dilation (int): 空洞卷积扩张率, =1 即普通卷积.

  Returns:
      nn.Conv2d: 输入 [B, C_in, H, W] -> 输出 [B, C_out, H/stride, W/stride] 的卷积层
                 (bias=False 因为后面会接 BatchNorm, 偏置会被 BN 的均值项吸收).
  """
  # 原始 padding 为 1, 原始 dilation 为 1; 这里使用 padding=dilation 是为了
  # 在 dilation>1 时仍能保持空间分辨率不变 (公式: 输出尺寸 = floor((H+2p-d(k-1)-1)/s)+1)
  return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                   padding=dilation, bias=False, dilation=dilation)


class BasicBlock(nn.Module):
  """ResNet 基础残差块 (用于 ResNet-18 / ResNet-34).

  结构: 两个 3x3 卷积 + BN + 残差连接.
    x -> conv3x3 -> bn -> relu -> conv3x3 -> bn -> (+ residual) -> relu

  通道扩张系数 expansion=1 表示该 block 的输出通道数 = planes * 1 = planes,
  即输出通道与中间通道一致, 与 Bottleneck 的 4 倍扩张相对.
  """

  # 残差块输出通道相对 planes 的扩张系数 (BasicBlock 不扩张)
  expansion = 1

  def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
    """初始化基础残差块.

    Args:
        inplanes (int): 输入通道数 C_in.
        planes (int): 中间/输出通道数基数, 实际输出通道 = planes*expansion.
        stride (int): 第一卷积步长, =2 时该 block 同时承担下采样.
        downsample (nn.Module | None): 当输入输出 shape 不匹配时, 用于对 residual
                                       进行 1x1 conv + BN 的旁路下采样模块.
        dilation (int): 第一卷积的空洞率, 用于扩大感受野.
    """
    super(BasicBlock, self).__init__()
    # 第一卷积: 通道 C_in -> planes, 空间尺寸按 stride 下采样
    self.conv1 = conv3x3(inplanes, planes, stride, dilation)
    self.bn1 = nn.BatchNorm2d(planes)         # 归一化, 加速收敛、稳定训练
    self.relu = nn.ReLU(inplace=True)         # inplace=True 节省显存 (直接覆盖输入张量)
    # 第二卷积: 通道 planes -> planes, 不再下采样 (stride=1)
    self.conv2 = conv3x3(planes, planes)
    self.bn2 = nn.BatchNorm2d(planes)
    self.downsample = downsample              # residual 分支的可选下采样模块
    self.stride = stride

  def forward(self, x):
    """前向传播: 实现 F(x) + x 的残差结构.

    Args:
        x (Tensor): 输入特征图, shape [B, inplanes, H, W].

    Returns:
        Tensor: 输出特征图, shape [B, planes, H/stride, W/stride].
    """
    residual = x                              # 保存恒等映射的输入用于残差相加 [B, C_in, H, W]

    # 主路径第 1 层: [B, C_in, H, W] -> [B, planes, H/stride, W/stride]
    out = self.conv1(x)
    out = self.bn1(out)                       # BN: 形状不变
    out = self.relu(out)                      # 激活: 形状不变

    # 主路径第 2 层: [B, planes, H', W'] -> [B, planes, H', W']
    out = self.conv2(out)
    out = self.bn2(out)

    # 若主路径下采样了或通道不匹配, 则同样对 residual 做下采样使形状对齐
    if self.downsample is not None:
      residual = self.downsample(x)           # [B, C_in, H, W] -> [B, planes, H', W']

    # 残差相加: 主路径输出 + 恒等(或下采样)路径
    out += residual                           # 形状: [B, planes, H', W']
    out = self.relu(out)                      # 加和后再激活 (post-activation)

    return out


class Bottleneck(nn.Module):
  """ResNet 瓶颈残差块 (用于 ResNet-50 / 101 / 152).

  结构: 1x1 降维 -> 3x3 卷积 -> 1x1 升维 (4x 扩张) + 残差连接.
    x -> 1x1 conv (C_in -> planes)
       -> 3x3 conv (planes -> planes, 可能 stride>1)
       -> 1x1 conv (planes -> planes*4)
       -> (+ residual) -> relu

  通过先 1x1 降维再 3x3 卷积, 显著减少了 3x3 卷积的参数与计算量
  (相比 BasicBlock 两个 3x3 卷积, 同样深度下参数更少). expansion=4 表示
  最终输出通道是 planes 的 4 倍.
  """

  # 残差块输出通道相对 planes 的扩张系数 (Bottleneck 升维 4 倍)
  expansion = 4

  def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
    """初始化瓶颈残差块.

    Args:
        inplanes (int): 输入通道数 C_in.
        planes (int): 中间瓶颈通道数, 实际输出通道 = planes * 4.
        stride (int): 中间 3x3 卷积的步长, =2 时该 block 同时承担下采样.
        downsample (nn.Module | None): 当输入输出 shape 不匹配时使用的旁路下采样模块.
        dilation (int): 中间 3x3 卷积的空洞率.
    """
    super(Bottleneck, self).__init__()
    # 1x1 卷积进行通道降维: C_in -> planes (减小后续 3x3 卷积的计算量)
    self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
    self.bn1 = nn.BatchNorm2d(planes)
    # 3x3 卷积承担主要的空间感受野扩张和下采样, 原始 padding=1, 原始 dilation=1
    # 这里同样令 padding=dilation 以在空洞情况下保持空间尺寸
    self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=dilation, bias=False, dilation=dilation)
    self.bn2 = nn.BatchNorm2d(planes)
    # 1x1 卷积进行通道升维: planes -> planes*4 (恢复并扩张通道, 配合残差相加)
    self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
    self.bn3 = nn.BatchNorm2d(planes * 4)
    self.relu = nn.ReLU(inplace=True)
    self.downsample = downsample
    self.stride = stride

  def forward(self, x):
    """前向传播: 实现 1x1-3x3-1x1 三段式残差结构.

    Args:
        x (Tensor): 输入特征图, shape [B, inplanes, H, W].

    Returns:
        Tensor: 输出特征图, shape [B, planes*4, H/stride, W/stride].
    """
    residual = x                              # 保存恒等映射输入 [B, C_in, H, W]

    # 1x1 降维: [B, C_in, H, W] -> [B, planes, H, W]
    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    # 3x3 主卷积 (可能含下采样): [B, planes, H, W] -> [B, planes, H/stride, W/stride]
    out = self.conv2(out)
    out = self.bn2(out)
    out = self.relu(out)

    # 1x1 升维: [B, planes, H', W'] -> [B, planes*4, H', W']
    out = self.conv3(out)
    out = self.bn3(out)

    # 若主路径下采样或通道扩张, 对 residual 同步做形状对齐
    if self.downsample is not None:
      residual = self.downsample(x)           # [B, C_in, H, W] -> [B, planes*4, H', W']

    # 残差相加 + 激活 (post-activation)
    out += residual                           # [B, planes*4, H', W']
    out = self.relu(out)

    return out


class ResNet(nn.Module):
  """ResNet 骨干网络主类 (不含分类 fc 层).

  组成 (按前向顺序):
    1. stem: conv1 (7x7, stride=2) + bn1 + relu + maxpool (3x3, stride=2)
       将输入 [B,3,H,W] 下采样为 [B,64,H/4,W/4].
    2. layer1: 不下采样, 输出 [B, 64*expansion, H/4,  W/4 ].
    3. layer2: 下采样 2 倍, 输出 [B, 128*expansion, H/8,  W/8 ].
    4. layer3: 下采样 2 倍, 输出 [B, 256*expansion, H/16, W/16].
    5. layer4: 下采样由 last_conv_stride 控制 (默认 2), 输出 [B, 512*expansion, ...].

  在本专利工程中:
    - last_conv_stride 可设为 1 (常见 ReID 技巧), 以保留更高分辨率的特征图,
      增强细粒度区分能力.
    - 本类不包含 avgpool 和 fc, 上层模块自行决定如何聚合空间特征 (例如
      可见光-红外舰船 ReID 中用 part-based pooling 或 GAP + classifier).
  """

  def __init__(self, block, layers, last_conv_stride=2, last_conv_dilation=1):
    """构造 ResNet 主体.

    Args:
        block (nn.Module): 残差块类, BasicBlock 或 Bottleneck.
        layers (list[int]): 长度 4 的列表, 表示 layer1~layer4 内残差块的数量,
                            例如 ResNet-50 为 [3, 4, 6, 3].
        last_conv_stride (int): layer4 第一块的步长. 默认 2 (标准 ResNet),
                                在 ReID 中常设 1 以保留更高空间分辨率.
        last_conv_dilation (int): layer4 第一块 3x3 卷积的空洞率, 用于在
                                  不增加参数的情况下扩大感受野.
    """

    self.inplanes = 64                        # _make_layer 内部维护的当前通道数游标, 初始为 stem 输出的 64
    super(ResNet, self).__init__()
    # stem: 7x7 卷积大感受野 + stride=2 下采样
    # 输入 [B, 3, H, W] -> [B, 64, H/2, W/2]
    self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                           bias=False)
    self.bn1 = nn.BatchNorm2d(64)
    self.relu = nn.ReLU(inplace=True)
    # 3x3 最大池化进一步下采样: [B, 64, H/2, W/2] -> [B, 64, H/4, W/4]
    self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    # 四个 stage: 通道数按 64 -> 128 -> 256 -> 512 递增, 空间逐级下采样
    self.layer1 = self._make_layer(block, 64, layers[0])
    self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
    self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
    # 最后一层允许外部覆盖 stride 与 dilation, 服务于 ReID/分割等高分辨率特征需求
    self.layer4 = self._make_layer(block, 512, layers[3], stride=last_conv_stride, dilation=last_conv_dilation)

    # ------------------------------------------------------------------
    # 参数初始化: 遵循 He 等人 (2015) 的 Kaiming Normal 初始化思想
    #   - 卷积层: w ~ N(0, sqrt(2/fan_out)), fan_out = k_h * k_w * C_out
    #     对应 ReLU 激活下的方差守恒, 防止梯度消失或爆炸.
    #   - BN 层: weight (gamma) 全 1, bias (beta) 全 0, 即初始等价恒等映射.
    # ------------------------------------------------------------------
    for m in self.modules():
      if isinstance(m, nn.Conv2d):
        n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels  # fan_out 计算
        m.weight.data.normal_(0, math.sqrt(2. / n))               # N(0, sqrt(2/n)) 初始化
      elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)                                    # gamma=1
        m.bias.data.zero_()                                       # beta=0

  def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
    """构建一个 stage, 由若干同类残差块顺序串联.

    第 1 个 block 可能改变通道数和空间分辨率, 因此可能需要 downsample 旁路;
    后续 block 输入输出形状一致, 仅做特征精炼.

    Args:
        block (nn.Module): BasicBlock 或 Bottleneck.
        planes (int): 该 stage 的中间通道数, 实际输出通道 = planes*block.expansion.
        blocks (int): 该 stage 包含的残差块数量.
        stride (int): 第 1 个 block 的步长.
        dilation (int): 第 1 个 block 的空洞率.

    Returns:
        nn.Sequential: 由若干 block 顺序组成的 stage.
    """
    downsample = None
    # 当 stride!=1 (空间下采样) 或通道数发生变化时, residual 需要做投影对齐
    if stride != 1 or self.inplanes != planes * block.expansion:
      downsample = nn.Sequential(
        # 1x1 卷积同时完成通道升维和空间下采样
        nn.Conv2d(self.inplanes, planes * block.expansion,
                  kernel_size=1, stride=stride, bias=False),
        nn.BatchNorm2d(planes * block.expansion),
      )

    layers = []
    # 首块: 承担 stage 的通道升维和下采样, 持有 downsample 旁路
    layers.append(block(self.inplanes, planes, stride, downsample, dilation))
    # 更新通道游标, 使后续 block 的 inplanes 与首块输出匹配
    self.inplanes = planes * block.expansion
    # 其余 block: 输入输出通道一致, 不做下采样
    for i in range(1, blocks):
      layers.append(block(self.inplanes, planes))

    return nn.Sequential(*layers)

  def forward(self, x):
    """前向传播, 抽取多分辨率层次特征 (本类返回最后一层 layer4 的输出).

    Args:
        x (Tensor): 输入图像批, shape [B, 3, H, W] (通常 H=W=256 或 384).

    Returns:
        Tensor: layer4 输出特征图, shape [B, 512*expansion, H', W'].
                例如 ResNet-50, last_conv_stride=2, 输入 [B,3,256,128] 时
                输出形状约为 [B, 2048, 8, 4].
    """
    # ----------------- stem -----------------
    x = self.conv1(x)                         # [B, 3, H, W]      -> [B, 64, H/2, W/2]
    x = self.bn1(x)
    x = self.relu(x)
    x = self.maxpool(x)                       # [B, 64, H/2, W/2] -> [B, 64, H/4, W/4]

    # ----------------- 四个 stage -----------------
    x = self.layer1(x)                        # [B, 64,  H/4,  W/4 ] -> [B, 64*E,  H/4,  W/4 ]
    x = self.layer2(x)                        # [B, 64*E,H/4,  W/4 ] -> [B, 128*E, H/8,  W/8 ]
    x = self.layer3(x)                        # [B, 128*E,H/8, W/8 ] -> [B, 256*E, H/16, W/16]
    x = self.layer4(x)                        # [B, 256*E,H/16,W/16] -> [B, 512*E, H/32, W/32] (默认 stride=2)
                                              # 注: E = block.expansion (BasicBlock=1, Bottleneck=4)

    return x


def remove_fc(state_dict):
  """从 state_dict 中移除 fc.* 参数.

  ImageNet 预训练权重包含 1000 类全连接层 (fc.weight / fc.bias),
  而本工程的 ResNet 不含 fc 层 (分类头由上层模块自定义), 故在加载预训练
  权重前需先剔除这些键, 避免 load_state_dict 报错 (strict=True 时).

  Args:
      state_dict (OrderedDict): 包含模型所有参数的字典.

  Returns:
      OrderedDict: 剔除掉 fc.* 键后的同一字典 (原地修改).
  """
  # 用 list(state_dict.items()) 拷贝一份 key 列表, 避免在迭代时修改原字典抛错
  # (原注释保留: # for key, value in state_dict.items() 是错误写法)
  for key, value in list(state_dict.items()):
    if key.startswith('fc.'):                 # 命中以 'fc.' 开头的全连接层参数
      del state_dict[key]                     # 原地删除
  return state_dict


def resnet18(pretrained=False, **kwargs):
  """构造 ResNet-18 模型.

  结构: 使用 BasicBlock, 各 stage 块数 [2,2,2,2], 总残差块 8 个, 参数约 11.7M.

  Args:
      pretrained (bool): True 时加载 ImageNet 预训练权重 (剔除 fc).
      **kwargs: 透传给 ResNet 构造器, 如 last_conv_stride / last_conv_dilation.

  Returns:
      ResNet: ResNet-18 实例.
  """
  model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
  if pretrained:
    # 在线下载预训练权重 -> 剔除 fc -> 加载到模型
    model.load_state_dict(remove_fc(model_zoo.load_url(model_urls['resnet18'])))
  return model


def resnet34(pretrained=False, **kwargs):
  """构造 ResNet-34 模型.

  结构: 使用 BasicBlock, 各 stage 块数 [3,4,6,3], 总残差块 16 个, 参数约 21.8M.

  Args:
      pretrained (bool): True 时加载 ImageNet 预训练权重 (剔除 fc).
      **kwargs: 透传给 ResNet 构造器.

  Returns:
      ResNet: ResNet-34 实例.
  """
  model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
  if pretrained:
    model.load_state_dict(remove_fc(model_zoo.load_url(model_urls['resnet34'])))
  return model


def resnet50(pretrained=False, **kwargs):
  """构造 ResNet-50 模型.

  结构: 使用 Bottleneck (4x 扩张), 各 stage 块数 [3,4,6,3], 总残差块 16 个,
  最终输出通道 2048, 参数约 25.6M.

  本专利方法的默认骨干: visible_module / thermal_module / base_resnet 均
  调用本函数构造 ResNet-50, 其中 base_resnet 加载预训练权重共享 layer1-4.

  Args:
      pretrained (bool): True 时加载 ImageNet 预训练权重 (剔除 fc).
      **kwargs: 透传给 ResNet 构造器, 通常会传 last_conv_stride=1 以保留更高
                空间分辨率特征 (常见的 ReID 配置).

  Returns:
      ResNet: ResNet-50 实例.
  """
  model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
  if pretrained:
    # 注: 注释行为旧实现 (二者等价), 保留以便审计
    # model.load_state_dict(remove_fc(model_zoo.load_url(model_urls['resnet50'])))
    model.load_state_dict(remove_fc(model_zoo.load_url(model_urls['resnet50'])))
  return model


def resnet101(pretrained=False, **kwargs):
  """构造 ResNet-101 模型.

  结构: 使用 Bottleneck, 各 stage 块数 [3,4,23,3], 总残差块 33 个,
  参数约 44.5M, 在 layer3 中显著加深以增强中层特征表达.

  Args:
      pretrained (bool): True 时加载 ImageNet 预训练权重 (剔除 fc).
      **kwargs: 透传给 ResNet 构造器.

  Returns:
      ResNet: ResNet-101 实例.
  """
  model = ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
  if pretrained:
    model.load_state_dict(
      remove_fc(model_zoo.load_url(model_urls['resnet101'])))
  return model


def resnet152(pretrained=False, **kwargs):
  """构造 ResNet-152 模型.

  结构: 使用 Bottleneck, 各 stage 块数 [3,8,36,3], 总残差块 50 个,
  参数约 60.2M, 是标准 ResNet 系列中最深的版本.

  Args:
      pretrained (bool): True 时加载 ImageNet 预训练权重 (剔除 fc).
      **kwargs: 透传给 ResNet 构造器.

  Returns:
      ResNet: ResNet-152 实例.
  """
  model = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
  if pretrained:
    model.load_state_dict(
      remove_fc(model_zoo.load_url(model_urls['resnet152'])))
  return model
