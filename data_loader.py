# ============================================================================
# 文件: data_loader.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」
# 内容: CMShipReID 数据集 PyTorch DataLoader 封装
#   - CMShipData : 训练用双模态 (可见光 + 红外) 数据集类, 输出 (vis_img, ir_img, vis_label, ir_label)
#   - TestData   : 测试用单模态数据集类, 输出 (img, label)
#
# 数据流对应专利权 1 中输入图像 x^V, x^IR 的预处理.
# ----------------------------------------------------------------------------
# 设计说明:
#   1) CMShipData 内部维护两条并行索引 (cIndex / tIndex), 由外部采样器
#      (IdentitySampler) 提前生成, 使每个 batch 内可见光-红外样本身份对齐,
#      满足专利中跨模态对比学习的输入要求.
#   2) TestData / TestDataOld 用于评测阶段, 单独读取单模态查询/图库图像,
#      直接将图像缩放到固定输入分辨率 (W, H) = (144, 384) 并转为 numpy.
#   3) load_data 提供一种从纯文本清单 (path label) 解析数据列表的工具.
# ============================================================================

import numpy as np  # 数值计算: 用于将 PIL 图像转 numpy 数组并堆叠
from PIL import Image  # 图像读取与缩放
import torch.utils.data as data  # PyTorch Dataset 基类


# ---------------------------------------------------------------------------
# 兼容性处理: Pillow >=9.1 将重采样常量迁移到 Image.Resampling 命名空间,
# 旧版本则直接在 Image 下. 此处优先取新版本枚举, 失败则回退到旧 API.
# LANCZOS 在缩放舰船图像时能较好保留边缘细节, 优于 BILINEAR.
# ---------------------------------------------------------------------------
try:
    RESAMPLE = Image.Resampling.LANCZOS  # 新版 Pillow (>=9.1) 推荐写法
except AttributeError:
    RESAMPLE = Image.LANCZOS  # 旧版 Pillow 回退


# ---------------------------------------------------------------------------
# 从 cmship_dataset 模块导入数据集解析辅助函数:
#   - filter_ids_with_both_modalities: 过滤出在两个模态目录下都存在样本的 ID
#   - load_modal_records             : 加载指定模态全部图像及其标签到内存
#   - resolve_modality               : 将字符串模态名规范化 (例如 'vis'->可见光)
#   - build_pid_mappings             : 构建 pid <-> 连续标签 的双向映射字典
# ---------------------------------------------------------------------------
from cmship_dataset import (
    filter_ids_with_both_modalities,
    load_modal_records,
    resolve_modality,
    build_pid_mappings,
)


class CMShipData(data.Dataset):
    """CMShipReID 训练用双模态数据集.

    该类同时维护可见光 (modal_a) 与红外 (modal_b) 两个模态的样本池,
    按照外部传入的 cIndex / tIndex 进行索引, 一次 __getitem__ 返回
    一个 4 元组 (vis_img, ir_img, vis_label, ir_label), 对应专利方法中
    "双流网络" 输入 (x^V, x^IR) 及其身份标签.

    Args:
        image_root  (str): CMShipReID 根目录, 内部按模态分子目录组织.
        modal_a     (str): 模态 A 名称 (一般为可见光), 会被 resolve_modality 规范化.
        modal_b     (str): 模态 B 名称 (一般为红外).
        train_ids (list) : 参与训练的身份 ID 列表.
        transform        : torchvision transforms 组合, 应用于每张图像.
        colorIndex      : 可见光样本的索引序列 (由 IdentitySampler 生成).
        thermalIndex    : 红外样本的索引序列 (与 colorIndex 一一对应身份).

    Returns (in __getitem__):
        img1   : Tensor[3, H, W]  -- 可见光图像
        img2   : Tensor[3, H, W]  -- 红外图像
        target1: int              -- 可见光样本身份标签
        target2: int              -- 红外样本身份标签 (与 target1 在配对位置上身份一致)
    """

    def __init__(self,
                 image_root,
                 modal_a,
                 modal_b,
                 train_ids,
                 transform=None,
                 colorIndex=None,
                 thermalIndex=None):
        # -------------------- 参数初始化段 --------------------
        # 保存数据根路径与图像变换, 供 __getitem__ 使用
        self.image_root = image_root
        # 模态名规范化, 避免不同书写 (VIS / vis / visible) 导致目录错配
        self.modal_a = resolve_modality(modal_a)
        self.modal_b = resolve_modality(modal_b)
        self.transform = transform
        # cIndex / tIndex 为身份对齐的采样索引, 长度相同
        # (由 IdentitySampler 在每个 epoch 开始时刷新)
        self.cIndex = colorIndex
        self.tIndex = thermalIndex

        # -------------------- 身份过滤 --------------------
        # 仅保留在 modal_a 和 modal_b 两个模态目录下都存在样本的身份 ID,
        # 否则无法构建跨模态正样本对, 训练时会缺失监督信号.
        valid_ids = filter_ids_with_both_modalities(self.image_root, self.modal_a, self.modal_b, train_ids)
        if not valid_ids:
            # 若两模态无交集身份, 直接抛错, 提示数据划分异常
            raise ValueError(f'No overlapping identities found for modalities {self.modal_a}/{self.modal_b}.')

        # -------------------- 标签映射 --------------------
        # 将原始 pid (可能不连续, 如 [3, 7, 12, ...]) 映射为连续整数 [0, N-1],
        # 便于交叉熵分类头的 num_classes 设置.
        self.pid2label, self.label2pid = build_pid_mappings(valid_ids)

        # -------------------- 加载两模态全部样本 --------------------
        # 训练阶段一次性把图像 + 标签读入内存 (numpy array), 避免 I/O 瓶颈.
        # train_color_image  : List[np.ndarray(H, W, 3)]    可见光图像
        # train_color_label  : List[int]                    对应身份标签
        # train_thermal_*    : 同结构, 仅模态不同
        self.train_color_image, self.train_color_label = load_modal_records(
            self.image_root, self.modal_a, valid_ids, self.pid2label)
        self.train_thermal_image, self.train_thermal_label = load_modal_records(
            self.image_root, self.modal_b, valid_ids, self.pid2label)

    def __getitem__(self, index):
        """按外部索引返回一对身份对齐的 (可见光, 红外) 样本.

        index 不直接索引原始样本, 而是先通过 cIndex / tIndex 进行二次映射,
        从而保证当前 batch 内 i 号位置的可见光与红外样本身份相同,
        实现专利中跨模态对比学习所需的正样本对构造.

        Args:
            index (int): 采样器给出的位置索引.

        Returns:
            img1, img2, target1, target2:
              img1, img2  -- Tensor[3, H, W] (经 transform 后)
              target1, 2  -- int 身份标签
        """
        # 二次映射: 取出当前位置对应的真实样本索引
        img1_idx = self.cIndex[index]
        img2_idx = self.tIndex[index]
        # 从内存池中取出 numpy 图像及标签
        # img1: np.ndarray, shape = (H, W, 3), dtype=uint8
        # img2: np.ndarray, shape = (H, W, 3), dtype=uint8
        img1, target1 = self.train_color_image[img1_idx], self.train_color_label[img1_idx]
        img2, target2 = self.train_thermal_image[img2_idx], self.train_thermal_label[img2_idx]

        # 张量化与数据增强:
        # transform 通常包含 ToTensor + Normalize + RandomCrop + RandomErasing 等,
        # 形状变化: (H, W, 3) uint8 numpy -> (3, H, W) float Tensor.
        img1 = self.transform(img1)  # shape: (H, W, 3) -> (3, H, W)
        img2 = self.transform(img2)  # shape: (H, W, 3) -> (3, H, W)
        return img1, img2, target1, target2

    def __len__(self):
        """数据集长度以可见光样本数为准.

        IdentitySampler 会保证 cIndex / tIndex 长度一致, 因此返回任一模态长度均可.
        """
        return len(self.train_color_label)


class TestData(data.Dataset):
    """CMShipReID 测试用单模态数据集 (新版接口).

    评测阶段查询集 (query) 与图库 (gallery) 分别构造一份 TestData,
    每次 __getitem__ 仅返回单张图像及其身份标签.

    Args:
        test_img_file (list[str]): 完整文件路径列表 (区别于 TestDataOld 需拼接 data_dir).
        test_label    (list[int]): 与 test_img_file 一一对应的身份标签.
        transform               : 测试时的 transforms (一般仅 Resize + ToTensor + Normalize).
        img_size  (tuple[int])  : 网络输入分辨率, 默认 (W, H) = (144, 384), 与训练保持一致.
    """

    def __init__(self, test_img_file, test_label, transform=None, img_size = (144,384)):

        # -------------------- 预读取所有测试图像 --------------------
        # 评测阶段为加快推理, 提前把图像解码并缩放到固定尺寸缓存在内存中.
        test_image = []
        for i in range(len(test_img_file)):
            # 读图并强制转 RGB (兼容灰度红外图三通道复制)
            img = Image.open(test_img_file[i]).convert('RGB')
            # 缩放到模型输入分辨率, 使用 LANCZOS 保留细节
            # img_size = (W, H) = (144, 384)
            img = img.resize((img_size[0], img_size[1]), RESAMPLE)
            # PIL Image -> numpy.ndarray, shape = (H, W, 3) = (384, 144, 3), dtype=uint8
            pix_array = np.array(img)
            test_image.append(pix_array)
        # 堆叠成 4D 数组, shape = (N, H, W, 3) = (N, 384, 144, 3)
        test_image = np.array(test_image)
        self.test_image = test_image
        self.test_label = test_label
        self.transform = transform

    def __getitem__(self, index):
        """返回单张测试图像与其身份标签 (用于检索特征提取).

        Returns:
            img1   : Tensor[3, H, W]
            target1: int
        """
        # 取出 numpy 图像与标签
        # img1: shape = (H, W, 3) uint8
        img1,  target1 = self.test_image[index],  self.test_label[index]
        # 应用 transform: (H, W, 3) numpy -> (3, H, W) Tensor
        img1 = self.transform(img1)
        return img1, target1

    def __len__(self):
        """测试集样本总数."""
        return len(self.test_image)

class TestDataOld(data.Dataset):
    """CMShipReID 测试用单模态数据集 (旧版接口, 保留以兼容历史脚本).

    与 TestData 的唯一差异在于: 文件路径需要由 (data_dir + test_img_file[i])
    拼接得到, 即 test_img_file 中存的是相对路径.

    Args:
        data_dir      (str)      : 测试图像根目录.
        test_img_file (list[str]): 相对路径列表.
        test_label    (list[int]): 身份标签.
        transform               : 测试时的 transforms.
        img_size  (tuple[int])  : 网络输入分辨率, 默认 (144, 384).
    """

    def __init__(self, data_dir, test_img_file, test_label, transform=None, img_size = (144,384)):

        # 预读取流程与 TestData 完全一致, 仅路径拼接方式不同
        test_image = []
        for i in range(len(test_img_file)):
            # 路径拼接: data_dir + 相对路径
            img = Image.open(data_dir + test_img_file[i]).convert('RGB')
            # 缩放: img_size = (W, H) = (144, 384)
            img = img.resize((img_size[0], img_size[1]), RESAMPLE)
            # PIL -> numpy, shape = (H, W, 3)
            pix_array = np.array(img)
            test_image.append(pix_array)
        # 堆叠: (N, H, W, 3)
        test_image = np.array(test_image)
        self.test_image = test_image
        self.test_label = test_label
        self.transform = transform

    def __getitem__(self, index):
        """返回单张测试图像及标签, 接口与 TestData 一致."""
        # img1: (H, W, 3) uint8
        img1,  target1 = self.test_image[index],  self.test_label[index]
        # transform 后形状: (3, H, W)
        img1 = self.transform(img1)
        return img1, target1

    def __len__(self):
        """测试集样本总数."""
        return len(self.test_image)


def load_data(input_data_path):
    """从纯文本清单文件解析图像路径与标签.

    文件格式: 每行 "<image_path> <label>", 以空格分隔.
    用于 SYSU-MM01 / RegDB 等基线数据集的索引读取, 在 CMShipReID 上一般不使用.

    Args:
        input_data_path (str): 索引清单文件路径.

    Returns:
        file_image (list[str]): 图像路径列表.
        file_label (list[int]): 整型身份标签列表.
    """
    with open(input_data_path) as f:
        # 二次打开为文本模式按行读取; splitlines 去除换行符
        data_file_list = open(input_data_path, 'rt').read().splitlines()
        # Get full list of image and labels
        # 解析每一行的第 0 个字段为路径
        file_image = [s.split(' ')[0] for s in data_file_list]
        # 解析每一行的第 1 个字段为整数标签
        file_label = [int(s.split(' ')[1]) for s in data_file_list]

    return file_image, file_label
