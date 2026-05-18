"""功耗模型（Power Model）- 估算每个模块的功耗消耗.

功能说明：
- ISP 中每个模块都需要计算（算力）和数据读写（带宽）
- 功耗 ≈ 计算功耗 + 数据传输功耗

公式：
功耗 = α × OPS + β × Bandwidth

其中：
- α（alpha）: 计算功耗系数，与工艺和频率相关
- β（beta）: 带宽功耗系数，与内存带宽相关
- OPS: 每秒运算次数（Operations Per Second）
- Bandwidth: 带宽使用（bytes/s）

MODULE_OPS 说明：
每个模块的 MAC（乘加）运算次数估算（简化模型）：
- BLC/LSC: 每个像素 1 次（只是加减乘）
- Demosaic: 每个像素 ~10 次（插值运算）
- Denoise: 每个像素 ~50 次（NLM 搜索）
- AWB: 每个像素 3 次（乘法）
- CCM: 每个像素 9 次（3x3 矩阵乘法）
- Gamma: 每个像素 3 次（幂运算）
- Sharpen: 每个像素 27 次（卷积核）

用途：
- 评估 ISP 整体功耗
- 识别功耗热点模块
- 辅助算法 vs NPU offload 决策
"""

import numpy as np


class PowerModel:
    """功耗估算模型.

    基于 OPS（运算量）和带宽估算各模块功耗。

    Attributes:
        alpha: 计算功耗系数，默认 1e-6
        beta: 带宽功耗系数，默认 1e-9
        stats: 字典，存储每个模块的功耗统计
    """

    # 每个模块的 MAC 运算次数估算（每像素）
    # 格式：模块名 -> lambda H, W: 运算次数
    MODULE_OPS = {
        "blc": lambda H, W: H * W * 1,
        "dpc": lambda H, W: H * W * 5,
        "lsc": lambda H, W: H * W * 1,
        "raw_awb": lambda H, W: H * W * 2,
        "denoise": lambda H, W: H * W * 50,
        "rawnr": lambda H, W: H * W * 50,
        "demosaic": lambda H, W: H * W * 10,
        "false_color": lambda H, W: H * W * 15,
        "awb": lambda H, W: H * W * 3,
        "ccm": lambda H, W: H * W * 9,
        "dg": lambda H, W: H * W * 3,
        "gamma": lambda H, W: H * W * 3,
        "chroma_denoise": lambda H, W: H * W * 30,
        "sharpen": lambda H, W: H * W * 27,
        "tone_mapping": lambda H, W: H * W * 20,
        "yuv_denoise": lambda H, W: H * W * 20,
        "hdr": lambda H, W: H * W * 12,
        "mfnrc": lambda H, W: H * W * 60,
        "scale": lambda H, W: H * W * 4,
        "output": lambda H, W: H * W * 4,
    }

    def __init__(self, alpha=1e-6, beta=1e-9):
        """初始化功耗模型.

        Args:
            alpha: 计算功耗系数（mW per OPS）
            beta: 带宽功耗系数（mW per MB/s）
        """
        self.alpha = alpha
        self.beta = beta
        self.stats = {}  # 模块名 -> 功耗（mW）

    def calc_ops(self, module, H, W):
        """计算模块的 MAC 运算量.

        Args:
            module: 模块名称
            H: 图像高度
            W: 图像宽度

        Returns:
            总运算次数（OPS per frame）
        """
        func = self.MODULE_OPS.get(module, lambda H, W: 0)
        return func(H, W)

    def calc_power(self, module, H, W, bandwidth):
        """计算模块功耗.

        Args:
            module: 模块名称
            H: 图像高度
            W: 图像宽度
            bandwidth: 带宽（bytes/帧）

        Returns:
            功耗（mW）

        公式：
            power = alpha × ops + beta × bandwidth × 1e6
            （乘以 1e6 是将 bytes 转换为 MB）
        """
        ops = self.calc_ops(module, H, W)
        power = self.alpha * ops + self.beta * bandwidth * 1e6
        self.stats[module] = self.stats.get(module, 0.0) + power
        return power

    def total_power(self):
        """计算总功耗.

        Returns:
            所有模块功耗之和（mW）
        """
        return sum(self.stats.values())

    def reset(self):
        """重置统计."""
        self.stats = {}

    def report(self):
        """生成功耗报告.

        Returns:
            格式化字符串，包含每个模块功耗和总功耗
        """
        lines = [f"{m}: {p:.2f} mW" for m, p in self.stats.items()]
        lines.append(f"TOTAL: {self.total_power():.2f} mW")
        return "\n".join(lines)
