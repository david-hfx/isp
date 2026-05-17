"""LSC (Lens Shading Correction) 镜头阴影校正模块.

功能说明：
- 镜头边缘的光线需要穿过更厚的镜片，且入射角更大，导致边缘亮度衰减
- Lens Shading Correction 通过增益图（Gain Map）补偿这种亮度不均匀
- 通常分为两步：1）标定得到 gain_map；2）应用 gain_map 校正

原理：
output = input * gain_map
其中 gain_map 是一个与图像同大小的 2D 数组，中心值为 1.0，边缘 > 1.0
"""

import numpy as np


class LSC:
    """镜头阴影校正（Lens Shading Correction）.

    通过乘以增益图（Gain Map）来补偿镜头边缘亮度衰减。

    Attributes:
        gain_map: 增益图，形状为 (H, W)，类型为 float32
                 中心区域值为 1.0，边缘区域值 > 1.0
                 如果为 None，则不进行校正（直通）
    """

    def __init__(self, gain_map=None):
        """初始化 LSC 模块.

        Args:
            gain_map: 增益图，形状 (H, W)，类型 float32
                     值为 1.0 表示不校正，> 1.0 表示增强亮度
                     传入 None 表示跳过此步骤（直通）
        """
        self.gain_map = gain_map

    def __call__(self, raw):
        """执行镜头阴影校正.

        Args:
            raw: RAW 图像，形状 (H, W)

        Returns:
            校正后的 RAW 图像，形状不变

        注意：
            - 如果 gain_map 为 None，直接返回原图（直通）
            - 如果有 gain_map，将每个像素乘以对应的增益值
        """
        if self.gain_map is None:
            return raw  # 直通，不校正
        return np.clip(raw * self.gain_map, 0, raw.max()).astype(raw.dtype)
