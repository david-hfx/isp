"""YUV 域降噪模块 (YUV Domain Denoise).

功能说明：
- 在 Demosaic 之后对 RGB/YUV 图像进行时域降噪
- 利用视频中相邻帧的时间相关性进行降噪
- 带有运动检测，避免运动拖影

时域降噪原理：
- 视频中相邻帧的背景通常是静止的
- 噪声是随机的，通过多帧平均可以有效抑制
- 但如果物体运动，多帧平均会导致运动拖影
- 所以需要运动检测来权衡：静止区用多帧平均，运动区用当前帧
"""

import numpy as np
import cv2


class YUVDenoise:
    """YUV 域时域降噪模块.

    利用多帧时间相关性进行降噪，带运动检测避免拖影。

    Attributes:
        temporal_window: 时域降噪的帧缓冲窗口大小
        _frame_buffer: 内部状态，存储历史帧用于时域降噪
    """

    def __init__(self, temporal_window=3):
        """初始化 YUV 域降噪模块.

        Args:
            temporal_window: 时域降噪的窗口大小
                           值为 3 表示使用当前帧 + 前 2 帧
        """
        self.temporal_window = temporal_window
        self._frame_buffer = []

    def __call__(self, img, frame_idx=0):
        """执行 YUV 域时域降噪.

        Args:
            img: RGB 图像，形状 (H, W, 3)，float32，值范围 [0, 1]
            frame_idx: 当前帧索引（用于调试，当前未使用）

        Returns:
            降噪后的 RGB 图像
        """
        return self._denoise_temporal(img)

    def _denoise_temporal(self, img):
        """时域降噪（Temporal Denoising）+ 运动检测.

        原理：利用视频中相邻帧的时间相关性
        - 背景区域在多帧中基本不变，多帧平均可以降低噪声
        - 运动区域变化大，直接使用当前帧，避免运动拖影

        实现（带运动检测的时域降噪）：
        1. 计算当前帧与参考帧的差值（帧差法）
        2. 差值小于阈值 → 静止区域 → 使用多帧平均
        3. 差值大于阈值 → 运动区域 → 使用当前帧
        4. 阈值化后的掩膜经过高斯模糊平滑过渡
        """
        self._frame_buffer.append(img.copy())

        if len(self._frame_buffer) > self.temporal_window:
            self._frame_buffer.pop(0)

        if len(self._frame_buffer) >= 2:
            reference_frame = self._frame_buffer[0]

            frame_diff = np.abs(img - reference_frame)
            diff_magnitude = np.mean(frame_diff, axis=2)

            threshold = np.mean(diff_magnitude) + 1.5 * np.std(diff_magnitude)
            threshold = max(threshold, 0.01)

            motion_mask = (diff_magnitude > threshold).astype(np.float32)
            motion_mask = cv2.GaussianBlur(motion_mask, (5, 5), 1.0)
            motion_mask = np.expand_dims(motion_mask, axis=2)

            mean_frame = np.mean(self._frame_buffer, axis=0)
            denoised = img * motion_mask + mean_frame * (1 - motion_mask)

            return denoised

        return img

    def reset(self):
        """重置帧缓冲区.

        在新的视频场景开始时调用，清空历史帧缓冲。
        """
        self._frame_buffer = []