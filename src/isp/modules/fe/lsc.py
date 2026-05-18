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
import cv2


class LSC:
    """镜头阴影校正（Lens Shading Correction）.

    通过乘以增益图（Gain Map）来补偿镜头边缘亮度衰减。

    Attributes:
        gain_map: 增益图，形状为 (H, W)，类型为 float32
                 中心区域值为 1.0，边缘区域值 > 1.0
                 如果为 None，则不进行校正（直通）
    """

    _PATTERNS = {
        "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
        "GRBG": {"R": (0, 1), "G1": (0, 0), "G2": (1, 1), "B": (1, 0)},
        "GBRG": {"R": (1, 0), "G1": (1, 1), "G2": (0, 0), "B": (0, 1)},
        "BGGR": {"R": (1, 1), "G1": (1, 0), "G2": (0, 1), "B": (0, 0)},
    }

    def __init__(self, gain_map=None, pattern="RGGB", bit_depth=10):
        """初始化 LSC 模块.

        Args:
            gain_map: 增益图，形状 (H, W)，类型 float32
                     值为 1.0 表示不校正，> 1.0 表示增强亮度
                     传入 None 表示跳过此步骤（直通）
        """
        self.gain_map = None if gain_map is None else np.asarray(gain_map, dtype=np.float32)
        self.pattern = pattern.upper()
        self.max_value = (1 << bit_depth) - 1
        if self.pattern not in self._PATTERNS:
            raise ValueError(f"Unsupported Bayer pattern: {pattern}")

    def _resize_gain(self, gain, shape):
        if gain.shape == shape:
            return gain.astype(np.float32, copy=False)
        return cv2.resize(gain.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)

    def _full_gain_map(self, raw_shape):
        gain = self.gain_map
        if gain is None:
            return None
        if gain.ndim == 2:
            return self._resize_gain(gain, raw_shape)
        if gain.ndim != 3 or gain.shape[-1] not in (3, 4):
            raise ValueError("gain_map must be 2D, RGB 3-channel, or Bayer 4-channel")

        H, W = raw_shape
        full_gain = np.ones((H, W), dtype=np.float32)
        pat = self._PATTERNS[self.pattern]
        channel_names = ("R", "G1", "G2", "B") if gain.shape[-1] == 4 else ("R", "G1", "B")
        for idx, name in enumerate(channel_names):
            if name == "B" and gain.shape[-1] == 3:
                r, c = pat["B"]
            else:
                r, c = pat[name]
            channel_gain = self._resize_gain(gain[:, :, idx], full_gain[r::2, c::2].shape)
            full_gain[r::2, c::2] = channel_gain
        if gain.shape[-1] == 3:
            r, c = pat["G2"]
            full_gain[r::2, c::2] = self._resize_gain(gain[:, :, 1], full_gain[r::2, c::2].shape)
        return full_gain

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
        gain_map = self._full_gain_map(raw.shape)
        if gain_map is None:
            return raw  # 直通，不校正
        return np.clip(raw.astype(np.float32) * gain_map, 0, self.max_value).astype(raw.dtype)
