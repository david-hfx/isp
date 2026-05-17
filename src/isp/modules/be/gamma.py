"""Gamma 伽马校正模块.

功能说明：
- 人眼对暗部变化比亮部更敏感（韦伯-费希纳定律）
- 相机 sensor 是线性的，但显示器的亮度响应也是非线性的
- Gamma 校正调整图像亮度，使其既符合人眼视觉，又能在显示器上正确显示

原理：
output = input^(1/gamma)

其中 gamma 通常取 2.2（显示器标准）
- gamma > 1：暗部提亮更多（整体变亮）
- gamma < 1：亮部压暗更多（整体变暗）

实际应用：
- 相机端：先进行 gamma 校正再输出
- 显示器端：每个像素的亮度 = (pixel/255)^(1/2.2) * 255
- 所以相机端的 gamma 值通常也是 2.2，用于"预校正"输出
"""

import numpy as np


class GammaCorrection:
    """伽马校正（Gamma Correction）.

    通过幂函数调整图像亮度响应曲线。

    Attributes:
        gamma: 伽马值，默认 2.2（标准显示器 gamma）
    """

    def __init__(self, gamma=2.2):
        """初始化 Gamma 模块.

        Args:
            gamma: 伽马值，默认 2.2
                  - 值越大（如 2.2），暗部提亮越多，图像整体变亮
                  - 值越小（如 1.0），亮部压暗越多，图像整体变暗
        """
        self.gamma = gamma

    def __call__(self, img):
        """执行伽马校正.

        Args:
            img: RGB 图像，形状 (H, W, 3)，float32，值范围 [0, 1]

        Returns:
            校正后的 RGB 图像，形状类型不变

        公式：output = input^(1/gamma)
            即 input 的 (1/gamma) 次方
            当 gamma=2.2 时，output = input^(1/2.2)
        """
        clipped = np.clip(img, 0, 1)
        if self.gamma == 2.2:
            return np.where(clipped <= 0.0031308,
                            12.92 * clipped,
                            1.055 * np.power(clipped, 1.0 / 2.4) - 0.055)
        return np.power(clipped, 1.0 / self.gamma)
