"""HDR（High Dynamic Range）多帧融合模块.

功能说明：
- 相机 sensor 的动态范围有限，单帧无法同时捕获亮部和暗部细节
- HDR 通过拍摄多帧（欠曝、正常、过曝），融合后得到高动态范围图像
- 欠曝帧：亮部细节好，暗部可能全黑
- 正常帧：整体曝光适中
- 过曝帧：暗部细节好，亮部可能过曝

算法说明：直方图分析融合

步骤：
1. 对每帧计算亮度直方图
2. 分析直方图分布，判断每帧在亮部和暗部的表现
3. 对图像分区，每区根据局部统计选择最佳来源帧
4. 融合得到 HDR 图像

特点：
- 基于直方图分析，而非简单的阈值切割
- 可以处理复杂场景（背光、逆光等）
- 计算量适中，适合实时处理

输出：
- 输入：3帧（欠曝/正常/过曝），RGB 或 YUV
- 输出：HDR 融合后的单帧
"""

import numpy as np
import cv2


class HDRFusion:
    """HDR 多帧融合（基于直方图分析）.

    通过分析每帧的直方图分布，智能选择每区域的最佳来源帧。

    Attributes:
        exposure_frames: 曝光帧数，默认 3（欠曝/正常/过曝）
        blend_width: 融合边缘宽度（像素）
    """

    def __init__(self, exposure_frames=3):
        """初始化 HDR 融合模块.

        Args:
            exposure_frames: 曝光帧数，默认 3
        """
        self.exposure_frames = exposure_frames

    def analyze_histogram(self, img):
        """分析图像亮度直方图.

        Args:
            img: RGB 图像 (H, W, 3) 或单通道 (H, W)

        Returns:
            dict: 包含 histogram, brightness, dark_ratio, bright_ratio
        """
        if len(img.shape) == 3:
            # 转为灰度
            gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        else:
            gray = img.astype(np.float32)

        # 计算直方图
        hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 1))

        # 计算亮度统计
        brightness = np.mean(gray)
        total_pixels = gray.size

        # 暗部比例（亮度 < 0.2）
        dark_ratio = np.sum(hist[:51]) / total_pixels

        # 亮部比例（亮度 > 0.8）
        bright_ratio = np.sum(hist[204:]) / total_pixels

        return {
            "histogram": hist,
            "brightness": brightness,
            "dark_ratio": dark_ratio,
            "bright_ratio": bright_ratio
        }

    def local_blend(self, frames, exposure_weights=None):
        """分块融合，减少接缝.

        将图像分成小块，每块根据局部统计选择权重。

        Args:
            frames: list of RGB 图像

        Returns:
            融合结果
        """
        H, W, C = frames[0].shape
        merged = np.zeros_like(frames[0])
        exposure_weights = exposure_weights or [1.0 / len(frames)] * len(frames)

        # 分成 4x4 块
        block_h, block_w = H // 4, W // 4

        for bi in range(4):
            for bj in range(4):
                h_s = bi * block_h
                h_e = (bi + 1) * block_h if bi < 3 else H
                w_s = bj * block_w
                w_e = (bj + 1) * block_w if bj < 3 else W

                # 收集每帧的块
                block_frames = [frame[h_s:h_e, w_s:w_e] for frame in frames]

                # 分析每块直方图，决定局部权重
                block_weights = []
                for bf in block_frames:
                    stat = self.analyze_histogram(bf)
                    w = 1.0
                    if stat["brightness"] < 0.3:
                        w = 1.5  # 欠曝帧在暗区更好
                    elif stat["brightness"] > 0.7:
                        w = 0.5  # 过曝帧在亮区差
                    block_weights.append(w * exposure_weights[len(block_weights)])

                # 归一化权重
                total = sum(block_weights)
                block_weights = [w / total for w in block_weights]

                # 融合：每通道分别加权平均
                for c in range(C):
                    block_data = [bf[:, :, c] for bf in block_frames]
                    blended = sum(d * w for d, w in zip(block_data, block_weights))
                    merged[h_s:h_e, w_s:w_e, c] = blended

        return merged

    def __call__(self, frames):
        """执行 HDR 融合.

        Args:
            frames: list of RGB 图像
                   建议顺序：[欠曝帧, 正常帧, 过曝帧]
                   每帧 dtype 为 float32，值范围 [0, 1]

        Returns:
            HDR 融合后的图像
        """
        if len(frames) != self.exposure_frames:
            raise ValueError(f"Expected {self.exposure_frames} frames, got {len(frames)}")

        # 简单全局权重融合（基于亮度分析）
        stats = [self.analyze_histogram(f) for f in frames]
        weights = []
        for i, stat in enumerate(stats):
            if i == 0:
                w = 1.0 + (1.0 - stat["brightness"]) * 0.5
            elif i == 1:
                w = 1.0 + (1.0 - abs(stat["brightness"] - 0.5)) * 0.3
            else:
                w = 1.0 - stat["bright_ratio"] * 0.5
            weights.append(w)
        total = sum(weights)
        weights = [w / total for w in weights]

        # 使用分块融合减少接缝
        merged = self.local_blend(frames, weights)
        return np.clip(merged, 0, 1)
