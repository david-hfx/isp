"""带宽模型（Bandwidth Model）- 统计每个模块的数据传输量.

功能说明：
- ISP 处理过程中，每个模块都需要读写图像数据
- 带宽（Bandwidth）指每秒读写的数据量（bytes/s）
- 这是评估 ISP 功耗和性能的重要指标

公式：
带宽 = 帧大小 × 每像素字节数 × 内存读写次数

其中：
- 帧大小 = H × W（图像分辨率）
- 每像素字节数 = bit_depth / 8（10bit 约 2 字节）
- 内存读写次数：每个模块可能需要多次读写（如降噪模块可能读写多次）

用途：
- 用于功耗计算
- 用于评估 ISP vs NPU offload 的数据搬运开销
- 用于识别带宽瓶颈模块
"""

import numpy as np


class BandwidthModel:
    """带宽统计模型.

    记录 ISP 流水线中每个模块的数据传输量。

    Attributes:
        bit_depth: 位深度，影响每像素字节数计算
        bytes_per_pixel: 每像素字节数
        stats: 字典，存储每个模块的带宽统计
    """

    # 位深度到每像素字节数的映射（简化，实际可能有细微差别）
    BYTES_PER_PIXEL = {10: 2, 12: 2, 14: 2}

    def __init__(self, bit_depth=10):
        """初始化带宽模型.

        Args:
            bit_depth: 位深度，默认 10
        """
        self.bit_depth = bit_depth
        self.bytes_per_pixel = self.BYTES_PER_PIXEL.get(bit_depth, 2)
        self.stats = {}  # 模块名 -> 带宽（bytes/帧）

    def add(self, module, H, W, passes=1):
        """记录模块的带宽使用.

        Args:
            module: 模块名称（字符串）
            H: 图像高度（像素）
            W: 图像宽度（像素）
            passes: 内存读写次数（默认 1）
                  - 某些模块可能需要多次读写，如降噪可能读写多次

        Returns:
            该模块的带宽（bytes/帧）

        计算公式：
            帧大小 = H × W
            单帧带宽 = 帧大小 × 每像素字节数 × passes
        """
        frame_size = H * W
        # 计算当前模块的带宽
        bw = frame_size * self.bytes_per_pixel * passes
        self.stats[module] = self.stats.get(module, 0) + bw
        return bw

    def total(self):
        """计算总带宽.

        Returns:
            所有模块带宽之和（bytes/帧）
        """
        return sum(self.stats.values())

    def reset(self):
        """重置统计，清空所有模块的带宽记录."""
        self.stats = {}

    def report(self):
        """生成带宽报告.

        Returns:
            格式化的字符串，包含每个模块的带宽和总带宽
        """
        lines = [f"{m}: {b:,} bytes ({b/1024:.1f} KB)" for m, b in self.stats.items()]
        lines.append(f"TOTAL: {self.total():,} bytes ({self.total()/1024:.1f} KB)")
        return "\n".join(lines)
