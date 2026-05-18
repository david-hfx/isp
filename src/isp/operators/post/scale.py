"""Scale（图像缩放）模块.

功能说明：
- 预览/视频模式下，通常不需要全分辨率输出
- 需要将图像缩放到目标分辨率（如 1080p、720p）
- 缩放同时可能需要做后处理（如二次锐化）

算法说明：
1. 最近邻插值（Nearest Neighbor）：速度快，质量差，有锯齿
2. 双线性插值（Bilinear）：速度和质量均衡
3. 双立方插值（Bicubic）：质量好，速度慢
4. Lanczos 插值：高质量，用于超分辨率

输出：
- 输入：RGB (H_in, W_in, 3)
- 输出：RGB (H_out, W_out, 3)
"""

import numpy as np
import cv2


class Scale:
    """图像缩放（Downscaling）模块.

    支持多种缩放算法和质量级别。

    Attributes:
        algo: 缩放算法
              - "nearest": 最近邻
              - "bilinear": 双线性（默认）
              - "bicubic": 双立方
              - "lanczos": Lanczos
        interpolation: OpenCV 插值标志
    """

    ALGO_MAP = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4
    }

    def __init__(self, algo="bilinear"):
        """初始化 Scale 模块.

        Args:
            algo: 缩放算法
        """
        self.algo = algo
        self.interpolation = self.ALGO_MAP.get(algo, cv2.INTER_LINEAR)

    def __call__(self, img, target_size=None, scale_factor=None):
        """执行图像缩放.

        Args:
            img: 输入图像 (H, W, 3)，float32，值范围 [0, 1]
            target_size: 目标尺寸 (H_out, W_out)，优先级高于 scale_factor
            scale_factor: 缩放因子，如 0.5 表示缩小到一半

        Returns:
            缩放后的图像 (H_out, W_out, 3)
        """
        H, W = img.shape[:2]

        if target_size is not None:
            H_out, W_out = target_size
        elif scale_factor is not None:
            H_out = int(H * scale_factor)
            W_out = int(W * scale_factor)
        else:
            raise ValueError("Must specify either target_size or scale_factor")

        # 确保尺寸为偶数（某些处理需要）
        H_out = H_out if H_out % 2 == 0 else H_out + 1
        W_out = W_out if W_out % 2 == 0 else W_out + 1

        # 转换到 uint8 以便 OpenCV 处理
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        # 缩放
        scaled = cv2.resize(img_uint8, (W_out, H_out), interpolation=self.interpolation)

        # 转换回 float32
        result = scaled.astype(np.float32) / 255.0

        return result