"""MFNRC（Multi-Frame Noise Reduction）多帧降噪模块.

功能说明：
- 视频或连拍中，相邻帧的背景通常静止
- 噪声是随机的，多帧平均可以有效降低随机噪声
- 但运动物体在多帧平均时会产生拖影

算法说明：时域-空域联合降噪

步骤：
1. 帧间对齐（可选）：如果有陀螺仪数据，可以用它对齐帧
2. 时域滤波：多帧加权平均
3. 空域滤波：保留细节同时降噪

特点：
- 结合时域和空域信息
- 运动检测避免拖影
- 计算量比单帧降噪大，但效果好

输出：
- 输入：多帧 RGB (N, H, W, 3)
- 输出：降噪后的单帧 (H, W, 3)
"""

import numpy as np
import cv2


class MFNRC:
    """多帧降噪（Multi-Frame Noise Reduction with temporal-spatial filtering）.

    结合时域和空域滤波的多帧降噪算法。

    Attributes:
        buffer_size: 帧缓冲大小
        spatial_strength: 空域降噪强度
        motion_threshold: 运动检测阈值
    """

    def __init__(self, buffer_size=3, spatial_strength=10, motion_threshold=0.02):
        """初始化 MFNRC 模块.

        Args:
            buffer_size: 帧缓冲大小（用于时域平均的帧数）
            spatial_strength: 空域降噪强度（用于 NLM）
            motion_threshold: 运动检测阈值（差值 > 阈值视为运动）
        """
        self.buffer_size = buffer_size
        self.spatial_strength = spatial_strength
        self.motion_threshold = motion_threshold
        self._frame_buffer = []

    def reset(self):
        """重置帧缓冲区."""
        self._frame_buffer = []

    def _detect_motion(self, current_frame, reference_frame):
        """检测两帧之间的运动区域.

        Args:
            current_frame: 当前帧 (H, W, 3)
            reference_frame: 参考帧 (H, W, 3)

        Returns:
            motion_mask: 运动掩膜 (H, W)，运动区域为 1，静止区域为 0
        """
        # 计算帧差
        diff = np.abs(current_frame - reference_frame)

        # 取 RGB 通道平均
        diff_magnitude = np.mean(diff, axis=2)

        # 运动掩膜
        motion_mask = (diff_magnitude > self.motion_threshold).astype(np.float32)

        # 高斯模糊平滑边缘
        motion_mask = cv2.GaussianBlur(motion_mask, (5, 5), 1.0)

        return motion_mask

    def _temporal_denoise(self, frames):
        """时域降噪：加权平均多帧.

        Args:
            frames: list of frames

        Returns:
            时域降噪结果
        """
        if len(frames) == 0:
            return None

        if len(frames) == 1:
            return frames[0]

        # 时域平均
        # 参考帧是第一帧（最老的）
        reference = frames[0]

        # 计算每帧的权重
        weights = []
        for i, frame in enumerate(frames):
            if i == 0:
                # 参考帧权重稍低
                w = 0.8
            else:
                # 其他帧根据与参考帧的差异调整
                diff = np.mean(np.abs(frame - reference))
                if diff < self.motion_threshold:
                    w = 1.0
                else:
                    # 运动区域权重降低
                    w = 1.0 - min(diff * 5, 0.5)
            weights.append(w)

        # 归一化权重
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]

        # 加权平均
        result = np.zeros_like(frames[0])
        for frame, w in zip(frames, weights):
            result += frame * w

        return result

    def _spatial_denoise(self, frame):
        """空域降噪：NLM.

        Args:
            frame: 单帧 (H, W, 3)

        Returns:
            空域降噪结果
        """
        # 转换为 uint8
        frame_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)

        denoised_channels = []
        for c in range(3):
            # NLM 降噪
            # h: 滤波强度
            # templateWindowSize: 7
            # searchWindowSize: 21
            d = cv2.fastNlMeansDenoising(frame_uint8[:, :, c], None, self.spatial_strength, 7, 21)
            denoised_channels.append(d)

        result = np.stack(denoised_channels, axis=2).astype(np.float32) / 255.0
        return result

    def __call__(self, frame, use_temporal=True):
        """执行多帧降噪.

        Args:
            frame: 当前帧 (H, W, 3)，float32，值范围 [0, 1]
            use_temporal: 是否使用时域降噪

        Returns:
            降噪后的帧
        """
        # 加入帧缓冲
        self._frame_buffer.append(frame.copy())

        # 保持缓冲在指定大小
        if len(self._frame_buffer) > self.buffer_size:
            self._frame_buffer.pop(0)

        if not use_temporal or len(self._frame_buffer) < 2:
            # 只有一帧或不使用时域，只能做空域降噪
            return self._spatial_denoise(frame)

        # 时域降噪
        temporal_result = self._temporal_denoise(self._frame_buffer)

        # 如果有运动检测，保留运动区域的原始细节
        if len(self._frame_buffer) >= 2:
            reference = self._frame_buffer[0]
            motion_mask = self._detect_motion(frame, reference)

            # 运动区域使用当前帧，非运动区域使用时域结果
            motion_mask_expanded = np.expand_dims(motion_mask, axis=2)
            result = frame * motion_mask_expanded + temporal_result * (1 - motion_mask_expanded)
        else:
            result = temporal_result

        return result