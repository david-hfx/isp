"""BLC (Black Level Correction) 黑电平校正模块.

功能说明：
- 相机 sensor 在没有光线照射时，由于暗电流的影响，输出的值不是 0
- 黑电平校正（Black Level Correction）就是减去这个偏移量
- 例如：10bit 模式下，sensor 暗电流输出约 64，需要减去 64 才能得到真正的黑

原理：
output = max(0, input - black_level)
然后用 max_value 裁剪，确保不超过数据范围
"""

import numpy as np


class BLC:
    """黑电平校正（Black Level Correction）.

    负责从 RAW 图像中减去 sensor 的暗电流偏移值。

    Attributes:
        black_level: 黑色电平值（要减去的偏移量）
        bit_depth: 数据位深（影响最大值计算）
        max_value: 允许的最大像素值 (2^bit_depth - 1)
    """

    def __init__(self, black_level=64, bit_depth=10):
        """初始化 BLC 模块.

        Args:
            black_level: 黑色电平值，默认 64（适用于 10bit 相机）
            bit_depth: 位深度，默认 10（常见手机相机为 10/12/14bit）
        """
        self.black_level = black_level
        self.bit_depth = bit_depth
        self.max_value = (1 << bit_depth) - 1  # 计算最大值，如 10bit 则为 1023

    def __call__(self, raw):
        """执行黑电平校正.

        Args:
            raw: RAW 原始图像，形状为 (H, W)
                 数据类型可以是 uint8、uint16 或 float32

        Returns:
           校正后的 RAW 图像，形状不变，数据类型不变
            像素值范围：[0, max_value]
        """
        # 核心公式：pixel = max(0, pixel - black_level)
        # 然后用 max_value 裁剪，确保不超过允许范围
        result = raw.astype(np.float32) - self.black_level
        return np.clip(result, 0, self.max_value).astype(raw.dtype)
