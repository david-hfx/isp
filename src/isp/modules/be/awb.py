"""AWB (Auto White Balance) 自动白平衡模块.

功能说明：
- 不同光源（日光、白炽灯、荧光灯等）有不同的色温
- 同一白色物体在不同光源下，人眼看起来都是白色，但相机拍出来颜色不同
- AWB 通过调整 R/G/B 三通道的增益，使白色物体在相机输出中也是白色

算法说明：
1. 灰度世界法（Grey World）：假设场景中所有颜色的平均值是灰色
   - 计算 R、G、B 通道的均值
   - R_gain = G_mean / R_mean, B_gain = G_mean / B_mean

2. 白点检测法（White Patch）：假设场景中存在白色或灰色物体
   - 找到 R≈G≈B 的区域（白点候选）
   - 计算这些区域的 R/G/B 均值
   - R_gain = G_mean / R_mean, B_gain = G_mean / B_mean

本模块使用白点检测法（White Patch），因为它对标准光源效果更好

使用方式：
    awb = AWB(gain=(1.2, 1.0, 0.9))  # 固定增益
    或者
    awb = AWB(mode="auto")  # 自动计算增益
"""

import numpy as np


class AWB:
    """自动白平衡（Auto White Balance）.

    通过调整 R/G/B 三通道的增益，消除光源色偏，使白色物体呈现白色。

    Attributes:
        mode: 模式，"fixed"（固定增益）或 "auto"（自动计算）
        gain: 三通道增益数组，形状 (3,)，类型 float32
        threshold: 白点检测阈值，默认 0.1（R/G 和 B/G 在 1±threshold 内视为白点）
    """

    def __init__(self, gain=(1.0, 1.0, 1.0), mode="fixed", threshold=0.1, gain_clip=(0.5, 3.0)):
        """初始化 AWB 模块.

        Args:
            gain: 三通道增益元组，mode="fixed" 时使用
                 默认 (1.0, 1.0, 1.0) 表示不做调整
            mode: "fixed" 或 "auto"
                 - "fixed": 使用固定的 gain
                 - "auto": 根据 WB 统计信息自动计算 gain
            threshold: 白点检测阈值，默认 0.1
                      R/G 和 B/G 在 [1-threshold, 1+threshold] 内视为白点
        """
        self.mode = mode
        self.gain = np.array(gain, dtype=np.float32)
        self.threshold = threshold
        self.gain_clip = gain_clip
        self.fine_tune = True

    def compute_gain_from_stat(self, wb_stat):
        """根据 WB 统计信息计算白平衡增益（白点检测法）.

        算法：
        1. 遍历每个分区，计算 R/G 和 B/G 的比率
        2. 找到比率接近 1.0 的分区（R/G ≈ 1, B/G ≈ 1），这些是白点候选
        3. 对所有白点候选取平均，得到更准确的 R、G、B 均值
        4. 计算增益：R_gain = G_mean / R_mean, B_gain = G_mean / B_mean

        Args:
            wb_stat: WBStat 模块输出的统计信息
                   包含 zone_R_avg, zone_G_avg, zone_B_avg

        Returns:
            np.ndarray: 三通道增益 (R_gain, G_gain=1.0, B_gain)
        """
        zone_R = wb_stat["zone_R_avg"]
        zone_G = wb_stat["zone_G_avg"]
        zone_B = wb_stat["zone_B_avg"]

        # 计算 R/G 和 B/G 比率
        # 避免除零
        eps = 1e-6
        R_over_G = zone_R / (zone_G + eps)
        B_over_G = zone_B / (zone_G + eps)

        # 白点检测：找到 R/G 和 B/G 都在 [1-threshold, 1+threshold] 内的区域
        mask = (np.abs(R_over_G - 1.0) < self.threshold) & (np.abs(B_over_G - 1.0) < self.threshold)

        if np.sum(mask) > 0:
            # 使用白点区域的均值计算增益
            white_R = np.mean(zone_R[mask])
            white_G = np.mean(zone_G[mask])
            white_B = np.mean(zone_B[mask])

            # 计算增益
            R_gain = white_G / (white_R + eps)
            G_gain = 1.0
            B_gain = white_G / (white_B + eps)
        else:
            # 没有找到白点，使用全局均值
            global_R = wb_stat["global_R"]
            global_G = wb_stat["global_G"]
            global_B = wb_stat["global_B"]

            R_gain = global_G / (global_R + eps)
            B_gain = global_G / (global_B + eps)

        # 限制增益范围，避免过大或过小
        gain_min, gain_max = self.gain_clip
        R_gain = np.clip(R_gain, gain_min, gain_max)
        B_gain = np.clip(B_gain, gain_min, gain_max)

        return np.array([R_gain, 1.0, B_gain], dtype=np.float32)

    def update_gain(self, wb_stat):
        """根据统计信息更新增益（用于连续处理）.

        Args:
            wb_stat: WBStat 模块输出的统计信息
        """
        if self.mode == "auto":
            self.gain = self.compute_gain_from_stat(wb_stat)

    def __call__(self, img, wb_stat=None):
        """执行白平衡校正.

        Args:
            img: RGB 图像，形状 (H, W, 3)，float32，值范围 [0, 1]
            wb_stat: 可选，WBStat 模块输出的统计信息
                    如果 mode="auto" 且提供了 wb_stat，会自动计算增益

        Returns:
            校正后的 RGB 图像，形状和类型不变
        """
        if self.mode == "auto" and wb_stat is not None:
            self.gain = self.compute_gain_from_stat(wb_stat)

        return img * self.gain
