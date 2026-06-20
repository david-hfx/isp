"""Sharpen 锐化模块.

功能说明：
- 图像经过降噪等处理后，边缘会变得模糊
- 锐化通过增强边缘对比度，使图像看起来更清晰
- 注意：锐化会放大噪声，所以通常在降噪之后进行

算法说明：

1. Convolution（卷积锐化）：
   - 使用锐化卷积核进行卷积运算
   - 锐化核：[[-1,-1,-1], [-1,9,-1], [-1,-1,-1]]
   - 原理：中心像素 = 中心像素 * 9 - 周围8像素之和
   - 优点：计算简单
   - 缺点：噪声也会被放大

2. USM（Unsharp Mask，反锐化遮罩）：
   - 步骤：
     1) 对原图进行高斯模糊得到模糊版本
     2) 边缘细节 = 原图 - 模糊版本
     3) 输出 = 原图 + 强度 * 边缘细节
   - 优点：边缘增强效果好，噪声抑制较好
   - 缺点：参数调优复杂
"""

import numpy as np
import cv2


def _gaussian_kernel1d(ksize, sigma):
    coords = np.arange(ksize, dtype=np.float32) - (ksize - 1) / 2.0
    kernel = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _gaussian_blur2d_parity(img, ksize=5, sigma=1.0):
    """Separable Gaussian blur with reflect padding, matching Torch _gaussian_blur2d.

    Uses scipy.ndimage.correlate1d for vectorized performance.
    """
    from scipy.ndimage import correlate1d

    if ksize % 2 == 0:
        ksize += 1
    kernel_1d = _gaussian_kernel1d(ksize, sigma).astype(np.float32)

    if len(img.shape) == 2:
        result = correlate1d(img.astype(np.float64), kernel_1d, axis=1, mode="reflect")
        result = correlate1d(result, kernel_1d, axis=0, mode="reflect")
        return result.astype(np.float32)
    else:
        result = correlate1d(img.astype(np.float64), kernel_1d, axis=1, mode="reflect")
        result = correlate1d(result, kernel_1d, axis=0, mode="reflect")
        return result.astype(np.float32)


class Sharpen:
    """图像锐化（Sharpening）.

    增强图像边缘，使画面更清晰。

    Attributes:
        algo: 锐化算法，"conv"（卷积）或 "usm"（反锐化遮罩）
        strength: 锐化强度，值越大边缘越明显
    """

    KERNEL = np.array([[-1, -1, -1],
                        [-1,  9, -1],
                        [-1, -1, -1]], dtype=np.float32)

    def __init__(self, algo="conv", strength=1.0, iso=100, noise_adaptive=True,
                 parity_mode=False):
        self.algo = algo
        self.strength = strength
        self.iso = iso
        self.noise_adaptive = noise_adaptive
        self.parity_mode = parity_mode

    def __call__(self, img):
        effective_strength = self.strength / (1.0 + self.iso / 6400.0) if self.noise_adaptive else self.strength
        if self.algo == "conv":
            return self._conv(img, effective_strength)
        elif self.algo == "usm":
            return self._usm(img, effective_strength)
        else:
            raise ValueError(f"不支持的算法: {self.algo}")

    def _conv(self, img, effective_strength):
        kernel = self.KERNEL * effective_strength
        if self.parity_mode:
            padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="reflect")
            result = cv2.filter2D(padded, -1, kernel)[1:-1, 1:-1]
            return np.clip(result, 0, 1)
        return np.clip(cv2.filter2D(img, -1, kernel), 0, 1)

    def _usm(self, img, effective_strength):
        if self.parity_mode:
            blurred = _gaussian_blur2d_parity(img, ksize=5, sigma=1.0)
        else:
            blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
        return np.clip(img + effective_strength * (img - blurred), 0, 1)
