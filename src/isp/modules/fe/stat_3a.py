"""3A 统计模块（Auto Exposure / Auto White Balance / Auto Focus Statistics）.

功能说明：
- 3A（自动曝光 AE、自动白平衡 AWB、自动对焦 AF）是 ISP 的核心控制算法
- 3A 算法需要统计图像的亮度、色温、锐度等信息
- 本模块负责从 RAW 图像中提取这些统计信息

AE 统计：
- 计算亮度直方图（256 bin）
- 分区统计（8×8 网格的亮度均值）
- 用于 AE 算法判断当前场景亮度，决定曝光参数

WB 统计：
- 分区计算 R/G、B/G 的比率
- 用于 AWB 算法判断光源色温，决定白平衡增益

AF 统计：
- 计算图像边缘锐度（梯度幅值）
- 用于 AF 算法判断对焦状态，决定对焦位置

注意：
- 统计在 FE 阶段完成，是纯计算不改变图像数据
- 统计结果供上层 3A 算法使用
"""

import numpy as np


class AEStat:
    """自动曝光统计（Auto Exposure Statistics）.

    从 RAW 图像中提取亮度信息，用于 AE 算法判断。

    Attributes:
        zones: 分区网格大小，默认 8×8
        bin_count: 直方图 bin 数量，默认 256
    """

    def __init__(self, zones=8, bin_count=256):
        """初始化 AE 统计模块.

        Args:
            zones: 分区网格大小，zones×zones
            bin_count: 直方图 bin 数量
        """
        self.zones = zones
        self.bin_count = bin_count

    def __call__(self, raw):
        """计算 AE 统计信息.

        Args:
            raw: RAW 图像 (H, W)，dtype 为 uint8/uint16

        Returns:
            dict: 包含 histogram 和 zone_avg
        """
        # 计算亮度（对于 Bayer 图像，用 G 通道或平均值作为亮度）
        brightness = raw.astype(np.float32)

        # 计算全局直方图
        # 对于 Bayer 图像，取 G1 通道（亮度代表）
        H, W = brightness.shape

        # 分区：将图像分成 zones×zones 块（向量化）
        # 裁剪到能整除的尺寸
        zone_h = H // self.zones
        zone_w = W // self.zones
        crop_h = zone_h * self.zones
        crop_w = zone_w * self.zones
        brightness_crop = brightness[:crop_h, :crop_w]
        blocks = brightness_crop.reshape(self.zones, zone_h, self.zones, zone_w)
        zone_avg = blocks.mean(axis=(1, 3))

        # 计算直方图
        if raw.dtype == np.uint16:
            max_val = float(np.max(raw)) if np.max(raw) > 0 else 255.0
        else:
            max_val = 255.0

        histogram, _ = np.histogram(brightness.flatten(), bins=self.bin_count,
                                     range=(0, max_val))

        return {
            "histogram": histogram,
            "zone_avg": zone_avg,
            "global_avg": np.mean(brightness),
            "zones": self.zones
        }


class WBStat:
    """自动白平衡统计（Auto White Balance Statistics）.

    从 RAW 图像中提取 RGB 通道统计信息，用于 AWB 算法判断。

    算法：白点检测（White Patch）法
    - 假设图像中存在白色或灰色物体
    - 找到 R≈G≈B 的区域（白点候选）
    - 计算这些区域的 R/G/B 均值，得到白平衡增益

    注意：本模块只输出统计信息，实际 AWB 增益由算法计算
    """

    def __init__(self, zones=8):
        """初始化 WB 统计模块.

        Args:
            zones: 分区网格大小，zones×zones
        """
        self.zones = zones

    def __call__(self, raw, pattern="RGGB"):
        """计算 WB 统计信息.

        Args:
            raw: Bayer RAW 图像 (H, W)
            pattern: Bayer 排列模式

        Returns:
            dict: 包含每通道的分区和全局统计
        """
        H, W = raw.shape

        # 根据 pattern 确定 4 个通道的位置索引
        # (R_row, R_col, G1_row, G1_col, G2_row, G2_col, B_row, B_col)
        patterns = {
            "RGGB": (0, 0, 0, 1, 1, 0, 1, 1),
            "GRBG": (0, 1, 0, 0, 1, 1, 1, 0),
            "GBRG": (1, 0, 0, 0, 1, 1, 0, 1),
            "BGGR": (1, 1, 0, 1, 1, 0, 0, 0),
        }
        idx = patterns.get(pattern.upper())
        if idx is None:
            raise ValueError(f"Unsupported pattern: {pattern}")
        r_r, r_c, g1_r, g1_c, g2_r, g2_c, b_r, b_c = idx

        R = raw[r_r::2, r_c::2].astype(np.float32)
        G1 = raw[g1_r::2, g1_c::2].astype(np.float32)
        G2 = raw[g2_r::2, g2_c::2].astype(np.float32)
        B = raw[b_r::2, b_c::2].astype(np.float32)

        # G 通道平均
        G = (G1 + G2) / 2.0

        # 分区统计（向量化）
        zone_h = R.shape[0] // self.zones
        zone_w = R.shape[1] // self.zones
        crop_h = zone_h * self.zones
        crop_w = zone_w * self.zones

        result = {}
        for ch, data in [("R", R), ("G", G), ("B", B)]:
            data_crop = data[:crop_h, :crop_w]
            blocks = data_crop.reshape(self.zones, zone_h, self.zones, zone_w)
            result[f"zone_{ch}_avg"] = blocks.mean(axis=(1, 3))

        # 全局统计
        result["global_R"] = np.mean(R)
        result["global_G"] = np.mean(G)
        result["global_B"] = np.mean(B)
        result["zones"] = self.zones
        return result


class AFStat:
    """自动对焦统计（Auto Focus Statistics）.

    从 RAW 图像中提取边缘锐度信息，用于 AF 算法判断对焦状态。

    算法：计算Sobel梯度幅值的均值
    - 清晰图像边缘锐利，梯度幅值大
    - 模糊图像边缘平滑，梯度幅值小
    """

    def __init__(self, zones=10):
        """初始化 AF 统计模块.

        Args:
            zones: 分区网格大小，zones×zones
        """
        self.zones = zones

    def __call__(self, raw):
        """计算 AF 统计信息（边缘锐度）.

        Args:
            raw: RAW 图像 (H, W)

        Returns:
            dict: 包含分区锐度矩阵
        """
        # 转换为 float
        img = raw.astype(np.float32)

        # Sobel 算子计算梯度
        # Gx = [[-1,0,1],[-2,0,2],[-1,0,1]]
        # Gy = [[-1,-2,-1],[0,0,0],[1,2,1]]

        H, W = img.shape

        # 边缘填充
        padded = np.pad(img, ((1, 1), (1, 1)), mode='edge')

        # 计算 Sobel 梯度（正确索引）
        Gx = padded[1:-1, 2:] - padded[1:-1, :-2]
        Gy = padded[2:, 1:-1] - padded[:-2, 1:-1]

        # 梯度幅值（HxW）
        magnitude = np.sqrt(Gx ** 2 + Gy ** 2)

        # 分区统计（向量化）
        zone_h = H // self.zones
        zone_w = W // self.zones
        crop_h = zone_h * self.zones
        crop_w = zone_w * self.zones
        magnitude_crop = magnitude[:crop_h, :crop_w]
        blocks = magnitude_crop.reshape(self.zones, zone_h, self.zones, zone_w)
        sharpness = blocks.mean(axis=(1, 3))

        # 计算对比度（中心区域 vs 边缘区域，用于判断对焦位置）
        center_sharpness = sharpness[2:8, 2:8].mean() if self.zones >= 10 else sharpness.mean()

        return {
            "sharpness": sharpness,
            "global_sharpness": np.mean(magnitude),
            "center_sharpness": center_sharpness,
            "zones": self.zones
        }


class A3AStat:
    """3A 统计综合模块.

    整合 AE、AWB、AF 统计功能，一次处理输出所有 3A 统计信息。

    使用方法：
        stat = A3AStat()
        result = stat(raw, pattern="RGGB")
        ae_result = result["ae"]
        wb_result = result["wb"]
        af_result = result["af"]
    """

    def __init__(self, zones=8):
        """初始化 3A 统计模块.

        Args:
            zones: 分区网格大小
        """
        self.ae_stat = AEStat(zones=zones)
        self.wb_stat = WBStat(zones=zones)
        self.af_stat = AFStat(zones=zones if zones <= 10 else 10)

    def __call__(self, raw, pattern="RGGB"):
        """计算所有 3A 统计信息.

        Args:
            raw: Bayer RAW 图像 (H, W)
            pattern: Bayer 排列模式

        Returns:
            dict: 包含 ae、wb、af 三个子模块的统计结果
        """
        return {
            "ae": self.ae_stat(raw),
            "wb": self.wb_stat(raw, pattern=pattern),
            "af": self.af_stat(raw)
        }