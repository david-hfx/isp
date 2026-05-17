"""Bayer 工具模块 - 处理 Bayer 格式 RAW 图像的辅助函数.

功能说明：
- 手机 camera sensor 采用 Bayer 格式排列感光元件
- 每个像素只能感受 R（红）、G（绿）或 B（蓝）一种颜色
- 常见的 Bayer 排列有 4 种：RGGB、GRBG、GBRG、BGGR

Bayer 排列示意图（以 RGGB 为例）：

位置：  (0,0)  (0,1)  (1,0)  (1,1)  ...
RGGB:    R      G     G      B     ...

其他排列：
GRBG:    G      R     B      G     ...
GBRG:    G      B     R      G     ...
BGGR:    B      G     G      R     ...

4 通道表示：
- Bayer 图可以转换为 4 通道表示：R、G1、G2、B
- R: 红色像素
- G1: 第一行的绿色像素
- G2: 第二行的绿色像素
- B: 蓝色像素

用途：
- 某些 ISP 算法需要在 4 通道上分别处理
- 用于分析 Bayer 分布、检查坏点等
"""

import numpy as np
import cv2

# 支持的 Bayer 排列模式列表
BAYER_PATTERNS = ["RGGB", "GRBG", "GBRG", "BGGR"]

# OpenCV Bayer 转换码表：用于去马赛克
# 格式：(Bayer模式, 目标色彩) -> cv2 转换码
CV_BAYER_CVT_CODES = {
    ("RGGB", "RGB"): cv2.COLOR_BAYER_RG2RGB,
    ("RGGB", "BGR"): cv2.COLOR_BAYER_RG2BGR,
    ("GRBG", "RGB"): cv2.COLOR_BAYER_GR2RGB,
    ("GRBG", "BGR"): cv2.COLOR_BAYER_GR2BGR,
    ("GBRG", "RGB"): cv2.COLOR_BAYER_GB2RGB,
    ("GBRG", "BGR"): cv2.COLOR_BAYER_GB2BGR,
    ("BGGR", "RGB"): cv2.COLOR_BAYER_BG2RGB,
    ("BGGR", "BGR"): cv2.COLOR_BAYER_BG2BGR,
}


class BayerConverter:
    """Bayer 格式转换工具类.

    提供 Bayer 与 4 通道之间的转换功能。

    使用方法：
        # 将 Bayer RAW 转换为 4 通道
        img_4ch = BayerConverter.to_4ch(raw, pattern="RGGB")

        # 将 4 通道还原为 Bayer RAW
        raw = BayerConverter.from_4ch(img_4ch, pattern="RGGB")
    """

    @staticmethod
    def to_4ch(raw, pattern="RGGB"):
        """将 Bayer RAW 转换为 4 通道表示.

        Args:
            raw: Bayer RAW 图像，形状 (H, W)
            pattern: Bayer 排列模式，默认 "RGGB"

        Returns:
            4 通道图像，形状 (H/2, W/2, 4)
            通道顺序：R, G1, G2, B

        注意：
            - 输入图像尺寸必须是偶数
            - 输出图像尺寸是输入的一半
        """
        H, W = raw.shape

        # 检查尺寸是否为偶数
        if H % 2 != 0 or W % 2 != 0:
            raise ValueError(f"RAW 尺寸必须是偶数，当前为 {H}x{W}")

        if pattern == "RGGB":
            R = raw[0::2, 0::2]    # 偶行偶列 -> R
            G1 = raw[0::2, 1::2]   # 偶行奇列 -> G1
            G2 = raw[1::2, 0::2]   # 奇行偶列 -> G2
            B = raw[1::2, 1::2]    # 奇行奇列 -> B
        elif pattern == "GRBG":
            G1 = raw[0::2, 0::2]
            R = raw[0::2, 1::2]
            B = raw[1::2, 0::2]
            G2 = raw[1::2, 1::2]
        elif pattern == "GBRG":
            G1 = raw[0::2, 0::2]
            B = raw[0::2, 1::2]
            R = raw[1::2, 0::2]
            G2 = raw[1::2, 1::2]
        elif pattern == "BGGR":
            B = raw[0::2, 0::2]
            G1 = raw[0::2, 1::2]
            G2 = raw[1::2, 0::2]
            R = raw[1::2, 1::2]
        else:
            raise ValueError(f"不支持的 Bayer 模式: {pattern}")

        # 堆叠成 4 通道
        return np.stack([R, G1, G2, B], axis=-1)

    @staticmethod
    def from_4ch(img_4ch, pattern="RGGB"):
        """将 4 通道表示还原为 Bayer RAW.

        Args:
            img_4ch: 4 通道图像，形状 (H/2, W/2, 4)
            pattern: Bayer 排列模式，默认 "RGGB"

        Returns:
            Bayer RAW 图像，形状 (H, W)
        """
        H, W, _ = img_4ch.shape
        R, G1, G2, B = img_4ch[..., 0], img_4ch[..., 1], img_4ch[..., 2], img_4ch[..., 3]

        # 创建空白图像放大 2 倍
        raw = np.zeros((H * 2, W * 2), dtype=img_4ch.dtype)

        if pattern == "RGGB":
            raw[0::2, 0::2] = R
            raw[0::2, 1::2] = G1
            raw[1::2, 0::2] = G2
            raw[1::2, 1::2] = B
        elif pattern == "GRBG":
            raw[0::2, 0::2] = G1
            raw[0::2, 1::2] = R
            raw[1::2, 0::2] = B
            raw[1::2, 1::2] = G2
        elif pattern == "GBRG":
            raw[0::2, 0::2] = G1
            raw[0::2, 1::2] = B
            raw[1::2, 0::2] = R
            raw[1::2, 1::2] = G2
        elif pattern == "BGGR":
            raw[0::2, 0::2] = B
            raw[0::2, 1::2] = G1
            raw[1::2, 0::2] = G2
            raw[1::2, 1::2] = R
        else:
            raise ValueError(f"不支持的 Bayer 模式: {pattern}")

        return raw

    @staticmethod
    def demosaic(raw, pattern="RGGB", target="RGB"):
        """使用 OpenCV 进行去马赛克.

        Args:
            raw: Bayer RAW 图像，形状 (H, W)
            pattern: Bayer 排列模式
            target: 输出色彩空间，"RGB" 或 "BGR"

        Returns:
            去马赛克后的彩色图像，形状 (H, W, 3)
        """
        key = (pattern, target.upper())
        if key not in CV_BAYER_CVT_CODES:
            raise ValueError(f"不支持的转换: {pattern} -> {target}")

        code = CV_BAYER_CVT_CODES[key]
        return cv2.cvtColor(raw.astype(np.uint8), code)
