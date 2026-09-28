# ============================================================================
# 文件: cmship_dataset.py
# 对应专利:「一种岸基海事监控用可见光-红外舰船重识别方法」(实验数据集 CMShipReID)
# 内容: CMShipReID 数据集解析工具
#   - 模态字段解析 (VIS / NIR / TIR / SAR)
#   - 身份 ID 文件读取
#   - shot list 解析 (multi-shot 检索协议)
#   - 拍摄方向 token 解析 (用于 cross-direction 检索评估)
#   - 查询 / 库样本子集构造 (process_query_cmship / process_gallery_cmship)
#
# 说明: 本文件全部为「数据集解析 / 评估协议构造」基础设施代码,
#       与专利权利要求 (训练流程 / 网络结构 / 损失函数) 无直接对应关系,
#       仅作为训练和推理时的数据加载支撑.
# ============================================================================

# ----------------------------------------------------------------------------
# 模块依赖
# ----------------------------------------------------------------------------
import os                                            # 文件系统路径操作
from collections import OrderedDict, defaultdict     # 有序字典 (保留 shot 顺序) / 默认字典 (按 pid 分组索引)
from typing import Dict, List, Sequence, Tuple       # 类型注解, 提升代码可读性

import numpy as np                                   # 标签/索引数组使用 numpy
from PIL import Image                                # 图像读取 (RGB 转换)

# ----------------------------------------------------------------------------
# 模态名称归一化映射表 (Modality Alias -> Canonical Name)
# 输入: 用户传入的多模态字符串 (大小写不限, 含别名)
# 输出: 标准化的目录名 (VIS / NIR / TIR / SWIR / LWIR / SAR)
# 说明: 兼容多种用户书写习惯, 例如 'rgb' / 'optical' / 'visible' 均映射为 'VIS'
# ----------------------------------------------------------------------------
# Mapping from user input to canonical directory names
CM_MODALITIES = {
    'vis': 'VIS',          # 可见光别名 1
    'visible': 'VIS',      # 可见光别名 2
    'optical': 'VIS',      # 可见光别名 3 (光学)
    'rgb': 'VIS',          # 可见光别名 4 (RGB 三通道)
    'v': 'VIS',            # 可见光缩写
    'nir': 'NIR',          # 近红外 (Near Infrared)
    'ir': 'NIR',           # 红外别名 (在本数据集中默认归为 NIR)
    'tir': 'TIR',          # 热红外 (Thermal Infrared)
    'thermal': 'TIR',      # 热红外别名
    't': 'TIR',            # 热红外缩写
    'swir': 'SWIR',        # 短波红外 (Short-Wave Infrared)
    'shortwave': 'SWIR',   # 短波红外别名
    'lw': 'LWIR',          # 长波红外缩写
    'lwir': 'LWIR',        # 长波红外 (Long-Wave Infrared)
    'longwave': 'LWIR',    # 长波红外别名
    'sar': 'SAR',          # 合成孔径雷达 (Synthetic Aperture Radar)
    'radar': 'SAR',        # SAR 别名
}

# ----------------------------------------------------------------------------
# 全局常量
# ----------------------------------------------------------------------------
# 已知模态目录集合 (用于探测某路径下是否包含模态子文件夹)
# 仅用于路径定位 (resolve_image_root / _has_modal_dirs)
MODALITY_DIRS = {'VIS', 'NIR', 'TIR', 'SWIR', 'LWIR', 'SAR'}

# 支持的图像文件扩展名 (用于过滤模态文件夹下的有效图片)
# 大小写不敏感, 使用前需 .lower()
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')


def resolve_modality(name: str) -> str:
    """将用户输入的模态字符串归一化为标准目录名.

    参数:
        name: 用户输入的模态名 (大小写不敏感), 例如 'vis' / 'RGB' / 'thermal'.

    返回:
        标准化模态目录名 (如 'VIS' / 'NIR' / 'TIR' / 'SAR').

    异常:
        ValueError: 当输入模态不在 CM_MODALITIES 表内时抛出.

    专利对应: 数据加载辅助, 非权利要求范围.
    """
    # 统一转小写后查表 (CM_MODALITIES 键均为小写)
    key = name.lower()
    # 未命中别名表时报错, 避免后续访问 None 路径引发更隐蔽的 bug
    if key not in CM_MODALITIES:
        # 提示用户合法输入列表 (sorted 保证错误信息可复现)
        raise ValueError(f'Unsupported modality "{name}". Expected one of {sorted(set(CM_MODALITIES.keys()))}.')
    # 返回标准化大写目录名 (例如 'VIS')
    return CM_MODALITIES[key]


def read_id_file(exp_root: str, split: str) -> List[int]:
    """读取 CMShipReID 数据集的身份 ID 列表文件.

    参数:
        exp_root: 实验配置根目录, 内含 'train_id.txt' / 'test_id.txt' 等划分文件.
        split: 子集名称 (如 'train' / 'test' / 'val').

    返回:
        身份 ID 整数列表 (例如 [1, 2, 5, 12, ...]).

    异常:
        FileNotFoundError: 当对应 split 的 ID 文件不存在时抛出.

    专利对应: 数据集划分辅助, 非权利要求范围.
    """
    # 拼接 ID 文件名 (规约: {split}_id.txt, 例如 'train_id.txt')
    filename = f'{split}_id.txt'
    # 与实验配置根目录拼接为完整路径
    path = os.path.join(exp_root, filename)
    # 文件缺失时立刻抛错, 避免后续静默返回空列表导致训练异常
    if not os.path.isfile(path):
        raise FileNotFoundError(f'CMShipReID id file not found: {path}')
    # 读入文件全部内容, 去掉首尾空白 (BOM / 末尾换行均会被剥离)
    with open(path, 'r') as f:
        content = f.read().strip()
    # 兼容跨行 + 逗号分隔: 先去换行, 再按逗号切分
    # 例如文件内容 '1, 2,\n3,4' 会被规约为 ['1', ' 2', '3', '4']
    tokens = content.replace('\n', '').split(',')
    # 累积解析结果
    ids = []
    for token in tokens:
        # 去除单个 token 两侧空格
        token = token.strip()
        if not token:
            # 跳过空 token (例如尾部多余逗号 / 双逗号)
            continue
        # 显式 int 转换, 让格式异常 (非数字) 立刻暴露
        ids.append(int(token))
    return ids


def _collect_image_paths(image_root: str, modality: str, pid: int) -> List[str]:
    """收集指定 (模态, 身份) 下所有图像文件路径.

    参数:
        image_root: 数据集根目录 (内含 VIS / NIR / TIR 等模态子目录).
        modality: 标准模态名 (大写, 如 'VIS').
        pid: 身份 ID 整数.

    返回:
        排序后的图像绝对路径列表; 若目录不存在或无图片则返回空列表.

    说明: 目录约定为 {image_root}/{modality}/{pid:03d}/*.{jpg,png,...}
    """
    # 身份 ID 三位零填充, 与数据集目录命名约定一致 (如 '001', '012', '128')
    pid_str = f'{pid:03d}'
    # 目标目录: {image_root}/{modality}/{pid_str}/
    modal_dir = os.path.join(image_root, modality, pid_str)
    # 目录不存在时返回空列表 (而非异常), 便于上层做 has_modality 判断
    if not os.path.isdir(modal_dir):
        return []
    # 过滤合法图片后缀, 按文件名排序以确保结果稳定 (跨平台 / 不同 FS 顺序不同)
    files = [
        os.path.join(modal_dir, fname)                   # 拼接为绝对路径
        for fname in sorted(os.listdir(modal_dir))       # 文件名排序保证可复现
        if fname.lower().endswith(IMAGE_EXTENSIONS)      # 仅保留图像文件
    ]
    return files


def collect_records(image_root: str, modality: str, ids: Sequence[int]) -> List[Tuple[str, int]]:
    """收集所有 (图像路径, 身份 ID) 元组, 作为后续 dataset 索引输入.

    参数:
        image_root: 数据集根目录.
        modality: 标准模态名.
        ids: 待收集的身份 ID 列表.

    返回:
        (path, pid) 二元组列表, 按 pid 升序排列.
    """
    # 初始化累积容器
    records = []
    # 按 pid 升序, 保证后续标签映射的可复现性
    for pid in sorted(ids):
        # 同一 pid 下可能有多张图像 (multi-shot)
        for path in _collect_image_paths(image_root, modality, pid):
            # 每个样本表示为 (图像绝对路径, 原始 pid)
            records.append((path, pid))
    return records


def filter_ids_by_modality(image_root: str, modality: str, ids: Sequence[int]) -> List[int]:
    """筛选出在指定模态下存在样本的身份 ID.

    参数:
        image_root: 数据集根目录.
        modality: 标准模态名.
        ids: 待筛选的身份 ID 列表.

    返回:
        仅保留在该模态下至少有一张图像的 ID 列表 (升序).

    用途: 训练前剔除该模态缺失的身份, 防止空 batch.
    """
    # 累积满足条件的 pid
    keep = []
    # 按 pid 升序遍历, 保证返回结果稳定
    for pid in sorted(ids):
        # 只要该 (模态, pid) 下能找到 >=1 张图, 即保留
        if _collect_image_paths(image_root, modality, pid):
            keep.append(pid)
    return keep


def filter_ids_with_both_modalities(image_root: str,
                                    modality_a: str,
                                    modality_b: str,
                                    ids: Sequence[int]) -> List[int]:
    """筛选出同时在两种模态下都存在样本的身份 ID (跨模态对齐前提).

    参数:
        image_root: 数据集根目录.
        modality_a: 第一个模态 (例如 query 端).
        modality_b: 第二个模态 (例如 gallery 端).
        ids: 候选身份 ID 列表.

    返回:
        在两种模态下均存在至少一张图的 ID 列表 (升序).

    用途: 跨模态 ReID 训练 / 评估必备前提条件,
          否则跨模态 anchor-positive 对无法构造.
    """
    # 累积同时拥有两种模态样本的 pid
    valid_ids = []
    # 按 pid 升序遍历, 保持结果稳定可复现
    for pid in sorted(ids):
        # 双模态分别探测是否存在样本 (空列表 -> False)
        has_a = bool(_collect_image_paths(image_root, modality_a, pid))
        has_b = bool(_collect_image_paths(image_root, modality_b, pid))
        # 任一缺失即剔除, 防止 anchor / positive 缺失
        if has_a and has_b:
            valid_ids.append(pid)
    return valid_ids


def load_image(path: str) -> np.ndarray:
    """从磁盘读取单张图像并转换为 RGB ndarray.

    参数:
        path: 图像绝对路径.

    返回:
        np.ndarray, shape=(H, W, 3), dtype=uint8, 通道顺序 RGB.

    说明: 使用 `with` 管理文件句柄, 避免大批量加载时句柄泄漏.
    """
    # 以 with 打开 PIL Image, 保证文件句柄及时释放
    with Image.open(path) as img:
        # 统一转 RGB 三通道 (灰度/单通道图也会被广播为三通道)
        # np.array 输出形状 (H, W, 3), dtype=uint8
        return np.array(img.convert('RGB'))


def load_modal_records(image_root: str,
                       modality: str,
                       ids: Sequence[int],
                       pid2label: Dict[int, int]) -> Tuple[List[np.ndarray], np.ndarray]:
    """批量加载指定模态下所有图像与对应连续标签.

    参数:
        image_root: 数据集根目录.
        modality: 标准模态名.
        ids: 身份 ID 列表.
        pid2label: 原始 pid -> 连续训练标签的映射字典.

    返回:
        images: 图像 ndarray 列表, 每个元素形状 (H, W, 3).
        labels: 连续训练标签数组, shape=(N,), dtype=int64.

    说明: 训练所需的连续标签由 build_pid_mappings 预先生成,
          这里只负责按 ID 顺序展开为样本级标签.
    """
    # 累积图像与样本级标签
    images = []
    labels = []
    # 遍历每个 pid, 将其下所有图像与同一连续标签关联
    for pid in sorted(ids):
        # 查表得到该 pid 对应的连续训练标签 (0..N-1)
        label = pid2label[pid]
        # 同一 pid 下所有图像共享相同 label
        for path in _collect_image_paths(image_root, modality, pid):
            # 读图为 (H, W, 3) RGB ndarray
            images.append(load_image(path))
            # 标签按图像逐一追加 (与 images 一一对应)
            labels.append(label)
    # labels 转 ndarray, 便于后续 torch.tensor 转换 (int64 与 nn.CrossEntropyLoss 对齐)
    return images, np.array(labels, dtype=np.int64)


def build_pid_mappings(ids: Sequence[int]) -> Tuple[Dict[int, int], Dict[int, int]]:
    """构造 原始pid <-> 连续训练标签 的双向映射.

    参数:
        ids: 原始身份 ID 列表 (可乱序).

    返回:
        pid2label: 字典 {原始pid: 连续训练标签[0..N-1]}.
        label2pid: 字典 {连续训练标签: 原始pid}, 用于评估阶段恢复.

    说明: 训练时分类头输出维度通常为 [0, num_classes), 需将稀疏 pid 重映射.
    """
    # 正向映射: 原始 pid -> 连续训练标签
    pid2label = {}
    # 反向映射: 连续训练标签 -> 原始 pid
    label2pid = {}
    # 按 pid 升序遍历, 索引即为连续标签 (确保任意运行下映射一致)
    for idx, pid in enumerate(sorted(ids)):
        pid2label[pid] = idx     # 训练时分类头使用 idx
        label2pid[idx] = pid     # 评估输出时可还原为原始 pid
    return pid2label, label2pid


def modality_to_cam_id(modality: str) -> int:
    """Assign a deterministic cam_id per modality for evaluation.

    将模态名映射到一个确定的 cam_id (用于评估时 cross-camera 约束).

    参数:
        modality: 任意支持的模态字符串 (会被 resolve_modality 归一化).

    返回:
        模态对应的整型 cam_id (VIS=1, NIR=2, TIR=3, SWIR=4, LWIR=5, SAR=6); 未知模态返回 0.

    说明: ReID 评估时通常要求 query 与 gallery 来自不同 camera, 借用 cam_id 区分模态.
    """
    # 先归一化模态名 (兼容用户多种输入, 例如 'rgb' -> 'VIS')
    modal = resolve_modality(modality)
    # 模态 -> cam_id 固定映射 (保证可复现, 不随运行顺序变化)
    mapping = {'VIS': 1, 'NIR': 2, 'TIR': 3, 'SWIR': 4, 'LWIR': 5, 'SAR': 6}
    # 未知模态返回 0 作为默认 cam_id (理论上经过 resolve_modality 不会进入此分支)
    return mapping.get(modal, 0)


def process_query_cmship(image_root: str, modality: str, ids: Sequence[int]):
    """构造 CMShipReID 评估协议的 query 样本集.

    参数:
        image_root: 数据集根目录.
        modality: query 模态字符串 (会被归一化).
        ids: 参与 query 的身份 ID 列表.

    返回:
        query_img: 图像路径列表, 长度 N.
        query_id : 身份 ID 数组, shape=(N,), dtype=int32.
        query_cam: 摄像头/模态标识数组, shape=(N,), dtype=int32, 全部为该模态对应 cam_id.

    专利对应: 仅为评估流程数据准备, 非权利要求范围.
    """
    # 模态归一化 (用户输入 -> 标准目录名)
    modal = resolve_modality(modality)
    # 收集所有 (path, pid) 二元组 (按 pid 升序)
    records = collect_records(image_root, modal, ids)
    # 该模态统一 cam_id (用于 ReID 评估 cross-camera 约束)
    cam_id = modality_to_cam_id(modal)
    # 拆分为三个并行数组 (与原 ReID benchmark 评估接口对齐)
    # query_img: List[str], 长度 N, 评估时再延迟加载图像
    query_img = [path for path, _ in records]
    # query_id: int32 数组, shape=(N,) — 与历史 benchmark 接口保持类型一致
    query_id = np.array([pid for _, pid in records], dtype=np.int32)
    # 同一模态所有样本共享同一 cam_id, 用 np.full 一次性生成, shape=(N,)
    query_cam = np.full(len(records), cam_id, dtype=np.int32)
    return query_img, query_id, query_cam


def process_gallery_cmship(image_root: str, modality: str, ids: Sequence[int]):
    """构造 CMShipReID 评估协议的 gallery 样本集.

    参数与返回值: 与 process_query_cmship 完全一致.

    说明: 与 query 端构造逻辑对称, 直接复用 process_query_cmship.
    """
    return process_query_cmship(image_root, modality, ids)


def build_cmship_shot_subsets(labels: np.ndarray, shots: Sequence[str]):
    """封装函数, 复用 build_gallery_subsets 生成 multi-shot 评估子集.

    参数:
        labels: gallery 样本的 pid 数组, shape=(N,).
        shots : shot 配置列表 (例如 ['multi', '1', '3', '5']).

    返回:
        OrderedDict, 键为 shot 名称, 值为对应索引数组.
    """
    return build_gallery_subsets(labels, shots)


# ----------------------------------------------------------------------------
# 注意: 下方 modality_to_cam_id 为重复定义 (与上方函数同名),
# 实际生效的是这里 (后定义覆盖前定义). 但因逻辑等价, 不影响运行结果.
# 标注: 工程辅助 / 死代码, 非权利要求范围. 保留以维持原行为.
# ----------------------------------------------------------------------------
def modality_to_cam_id(modality: str) -> int:
    """模态 -> cam_id 的简化版本 (不做归一化, 直接 upper).

    参数:
        modality: 模态字符串 (期望已经为大写或可 .upper() 后命中).

    返回:
        cam_id 整数, 未命中映射时返回 0.

    说明: 此为上方同名函数的覆盖版本, 二者输出在标准模态名下等价.
    """
    # 与上方版本同样的固定映射表 (VIS=1, NIR=2, TIR=3, SWIR=4, LWIR=5, SAR=6)
    mapping = {'VIS': 1, 'NIR': 2, 'TIR': 3, 'SWIR': 4, 'LWIR': 5, 'SAR': 6}
    # 直接对输入做 .upper() (不调用 resolve_modality, 仅简单大写比对)
    return mapping.get(modality.upper(), 0)


def _has_modal_dirs(path: str) -> bool:
    """判断给定路径下是否直接包含模态子目录 (VIS/NIR/TIR/...).

    参数:
        path: 待探测的目录路径.

    返回:
        True 表示该路径直接挂载有模态子文件夹, 可作为 image_root 使用.

    用途: 辅助 resolve_image_root 自动定位数据集真实根目录.
    """
    # 不是目录直接返回 False (例如传入文件路径或不存在的路径)
    if not os.path.isdir(path):
        return False
    # 只要发现任意一个模态目录, 即认为命中, 提前返回
    for entry in os.listdir(path):
        full = os.path.join(path, entry)
        # 必须是子目录, 且大写后命中 MODALITY_DIRS 集合
        if os.path.isdir(full) and entry.upper() in MODALITY_DIRS:
            return True
    # 全部子项扫描完仍未命中, 返回 False
    return False


def resolve_image_root(base_root: str) -> str:
    """
    Returns the directory that directly contains modality folders.
    Accepts either the modality root itself or a parent folder that
    nests the data under a named subdirectory (e.g., CMShipReID, Tri-band_vessel).

    自动定位数据集真实根目录 (内含 VIS / NIR / TIR 等模态文件夹).

    参数:
        base_root: 用户传入的数据集根 (可能为真实根, 也可能为其父级目录).

    返回:
        真实的 image_root 路径 (直接含模态子目录).

    异常:
        FileNotFoundError: 在 base_root 及其一级子目录下均未找到模态目录时抛出.

    专利对应: 工程辅助, 非权利要求范围.
    """
    # ------------------------------------------------------------------
    # 情况 1: base_root 本身就是真实根 (直接含模态目录)
    # ------------------------------------------------------------------
    if _has_modal_dirs(base_root):
        return base_root

    # ------------------------------------------------------------------
    # 情况 2: base_root 为父目录, 在已知的若干常用名下挨个尝试
    # 这些名字对应不同时期 / 不同分支的命名习惯
    # ------------------------------------------------------------------
    preferred_names = ['CMShipReID', 'CMshipReID', 'Tri-band_vessel']
    for name in preferred_names:
        # 拼接候选路径
        candidate = os.path.join(base_root, name)
        # 命中即返回, 优先级按 preferred_names 顺序
        if _has_modal_dirs(candidate):
            return candidate

    # ------------------------------------------------------------------
    # 情况 3: 兜底, 遍历 base_root 下所有一级子目录, 找到首个含模态目录者
    # ------------------------------------------------------------------
    if os.path.isdir(base_root):
        # 排序保证多平台下定位结果一致
        for entry in sorted(os.listdir(base_root)):
            candidate = os.path.join(base_root, entry)
            # 首个匹配的子目录即视为真实根
            if _has_modal_dirs(candidate):
                return candidate

    # 全部失败, 抛错并提示期望目录结构 (帮助用户排查路径问题)
    raise FileNotFoundError(
        f'Unable to locate modality folders under "{base_root}". '
        f'Expected directories containing any of: {sorted(MODALITY_DIRS)}'
    )


def build_gallery_subsets(labels: Sequence[int],
                          shots: Sequence[str]) -> OrderedDict:
    """根据 labels 构造 multi-shot 评估子集索引.

    参数:
        labels: gallery 全集的 pid 数组, shape=(N,).
        shots : shot 配置列表, 元素可为 'multi' 或正整数 / 数字字符串.

    返回:
        OrderedDict:
            - 'multi'  -> np.ndarray, gallery 全集索引, shape=(N,)
            - 'k-shot' -> np.ndarray, 每个 pid 取前 k 张样本的索引子集

    专利对应: multi-shot 评估协议构造, 实验评测辅助, 非权利要求范围.
    """
    # 构造 pid -> 该 pid 在 labels 中出现的所有索引位置
    # 用 defaultdict 避免显式判断 key 是否存在
    label_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, pid in enumerate(labels):
        # int(pid) 转 Python int, 避免 numpy 标量做 dict key 时的兼容问题
        label_to_indices[int(pid)].append(idx)

    # 输出有序字典, 保持 shot 顺序与用户配置一致
    subsets = OrderedDict()

    # ------------------------------------------------------------------
    # 归一化 shot 配置:
    #   - int -> 直接保留
    #   - 'multi' (大小写不敏感) -> 字符串 'multi'
    #   - 其他数字字符串 -> int
    # ------------------------------------------------------------------
    normalized_shots = []
    for shot in shots:
        # 已是 int 直接保留
        if isinstance(shot, int):
            normalized_shots.append(shot)
        else:
            # 字符串归一: 去空白 + 转小写
            token = str(shot).strip().lower()
            # 'multi' 关键字保留为字符串
            if token == 'multi':
                normalized_shots.append('multi')
            else:
                # 其余视为整数 k-shot
                normalized_shots.append(int(token))

    # 'multi' 总是默认包含 gallery 全集 (索引 0..N-1)
    subsets['multi'] = np.arange(len(labels))

    # 对每个 k-shot 配置, 按 pid 升序取前 k 张样本索引
    for shot in normalized_shots:
        if shot == 'multi':
            # multi 已在上方处理, 跳过避免重复
            continue
        # 子集名称, 形如 '1-shot' / '3-shot' / '5-shot'
        name = f'{shot}-shot'
        # 累积该 shot 配置下的全部索引
        chosen_indices = []
        # pid 升序遍历, 保证可复现
        for pid in sorted(label_to_indices.keys()):
            # 该 pid 在 gallery 全集中的所有索引位置
            idxs = label_to_indices[pid]
            # 不足 k 张时取全部 (min 兜底, 避免越界)
            count = min(shot, len(idxs))
            # 取前 count 张索引 (顺序已由 collect_records 排序确定)
            chosen_indices.extend(idxs[:count])
        # 转为 np.ndarray, dtype 与 labels 索引兼容
        subsets[name] = np.array(chosen_indices, dtype=np.int64)
    return subsets


def format_direction(mod_query: str, mod_gallery: str) -> str:
    """格式化跨模态检索方向字符串, 用于日志输出 / 结果表头.

    参数:
        mod_query  : query 端模态名.
        mod_gallery: gallery 端模态名.

    返回:
        形如 'VIS→NIR' 的方向字符串 (使用 Unicode 单向箭头).
    """
    # 使用 Unicode '→' 单向箭头, 便于在日志中直观区分 query / gallery 端
    return f'{mod_query}→{mod_gallery}'


def parse_shot_list(raw: str) -> List[str]:
    """解析命令行 shot 配置字符串.

    参数:
        raw: 原始字符串, 形如 'multi,1,3,5,10'; 若为空则使用默认配置.

    返回:
        shot 元素列表, 形如 ['multi', 1, 3, 5, 10].
        - 'multi' (字符串) 表示使用 gallery 全集
        - 整数表示每个身份取前 k 张

    说明:
        - 空字符串返回默认配置 ['multi', '1', '3', '5', '10'].
        - 若用户未显式声明 'multi', 会自动在首位补齐, 保证至少包含全集评估.
    """
    # 空输入 -> 返回默认 shot 配置 (含 multi-shot + 1/3/5/10-shot)
    if not raw:
        return ['multi', '1', '3', '5', '10']
    # 累积解析结果
    shots = []
    for token in raw.split(','):
        # 单 token 去空白
        token = token.strip()
        if not token:
            # 跳过逗号间空 token (例如 ',1,,3,')
            continue
        # 小写归一化用于关键字比较
        lower = token.lower()
        if lower == 'multi':
            # 关键字 'multi' 保持为字符串
            shots.append('multi')
        else:
            # 其他全部视为整数 shot (k-shot), 解析失败会抛 ValueError
            shots.append(int(token))
    # 若用户未显式包含 'multi', 在首位补齐 (保证默认评估包含 gallery 全集)
    if 'multi' not in [s if isinstance(s, str) else str(s) for s in shots]:
        shots.insert(0, 'multi')
    return shots


def parse_direction_tokens(raw: str, modal_a: str, modal_b: str) -> List[Tuple[str, str]]:
    """解析命令行检索方向配置字符串.

    参数:
        raw    : 原始字符串, 形如 'forward,backward' 或 'vis-nir,nir->tir'.
        modal_a: 主模态 A (用于 forward 方向起点).
        modal_b: 主模态 B (用于 forward 方向终点).

    返回:
        去重后的 (query模态, gallery模态) 元组列表, 顺序保持用户输入.

    支持 token:
        - 'forward' / 'a2b' / 'ab' / 'main' : 使用 (A, B)
        - 'backward' / 'b2a' / 'ba'        : 使用 (B, A)
        - 'both' / 'bi' / 'dual'           : 同时添加 (A, B) 和 (B, A)
        - 显式模态对 (含 '->', '-', 'to')  : 例如 'vis-nir' / 'nir->tir'

    专利对应: 跨模态评估方向控制, 实验配置辅助, 非权利要求范围.
    """
    # 预设两个候选方向元组 (避免在循环里重复构造)
    default_pairs = []
    forward = (modal_a, modal_b)    # 主方向: A -> B
    backward = (modal_b, modal_a)   # 反方向: B -> A
    # 空输入时, 默认双向评估
    if not raw:
        return [forward, backward]
    for token in raw.split(','):
        # 单 token 去空白 + 小写归一化
        key = token.strip().lower()
        if not key:
            # 跳过空 token (例如尾部多余逗号)
            continue
        # 别名匹配: forward 系列 -> A->B
        if key in ('forward', 'a2b', 'ab', 'main'):
            default_pairs.append(forward)
        # 别名匹配: backward 系列 -> B->A
        elif key in ('backward', 'b2a', 'ba'):
            default_pairs.append(backward)
        # 别名匹配: both 系列 -> 同时双向 (A->B 和 B->A)
        elif key in ('both', 'bi', 'dual'):
            default_pairs.extend([forward, backward])
        else:
            # allow explicit modality pair declarations: vis-nir, nir->tir, etc.
            # 显式模态对: 兼容 'to', '-', '->' 三种分隔写法
            # 先把 'to' / '-' 全部统一替换为 '->'
            cleaned = key.replace('to', '->').replace('-', '->')
            if '->' in cleaned:
                # 取分隔后前两段并归一化为标准模态名
                # 例如 'vis->nir' -> ('VIS', 'NIR')
                src, dst = [resolve_modality(part) for part in cleaned.split('->')[:2]]
                default_pairs.append((src, dst))
    # 若用户输入完全无效 (全部 token 没匹配上), 兜底为双向
    if not default_pairs:
        default_pairs = [forward, backward]
    # 顺序保持的去重 (不能直接用 set, 会丢失顺序)
    seen = []        # 已出现过的 pair (用于查重)
    deduped = []     # 最终输出列表 (保持顺序)
    for pair in default_pairs:
        if pair not in seen:
            seen.append(pair)
            deduped.append(pair)
    return deduped
