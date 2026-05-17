"""热模型（Thermal Model）- 模拟芯片温度随时间变化.

功能说明：
- ISP 工作时消耗功率，转化为热量
- 芯片温度过高会导致降频（DVFS）甚至过热保护
- 热模型用于预测温度变化，辅助散热设计和 DVFS 策略

热阻-热容模型（RC 模型）：
芯片散热可以简化为电阻-电容电路：
- 功耗 (P) 相当于电流源
- 热阻 (Rth) 相当于电阻，阻止热量散到环境
- 温度变化需要时间，由热容 (Cth) 决定
- 环境温度 (T_ambient) 相当于参考地

公式：
T(t) = T_ambient + P × Rth × (1 - e^(-t/τ))

其中 τ = Rth × Cth 是热时间常数

参数说明：
- T_ambient: 环境温度，通常 25°C
- Rth: 热阻（°C/W），表示每瓦功耗导致的温升
- tau: 热时间常数（s），温度变化的快慢
- T_threshold: 温度阈值，超过此温度触发 DVFS 降频

DVFS（Dynamic Voltage and Frequency Scaling）：
- 温度过高时，降低芯片频率和电压，减少功耗和发热
- "performance" 模式：正常频率
- "low_power" 模式：降低频率和电压
"""

import numpy as np


class ThermalModel:
    """热响应模型.

    模拟芯片温度随时间的变化，基于简化的 RC 热阻模型。

    Attributes:
        T_ambient: 环境温度（°C）
        Rth: 热阻（°C/W）
        tau: 热时间常数（s）
        T_threshold: 温度阈值（°C），超过此值触发 DVFS
        T_current: 当前温度（°C）
        _history: 温度历史记录列表
    """

    def __init__(self, T_ambient=25.0, Rth=10.0, tau=60.0, T_threshold=45.0):
        """初始化热模型.

        Args:
            T_ambient: 环境温度，默认 25°C
            Rth: 热阻，默认 10°C/W
            tau: 热时间常数，默认 60s
            T_threshold: 降频阈值，默认 45°C
        """
        self.T_ambient = T_ambient
        self.Rth = Rth
        self.tau = tau
        self.T_threshold = T_threshold
        self.T_current = T_ambient  # 初始温度 = 环境温度
        self._history = []           # 存储温度历史

    def step(self, power_mw, dt):
        """模拟一步热响应.

        使用指数平滑公式更新温度：
        T_new = T_infinity - (T_infinity - T_current) × α
        其中：
        - T_infinity = T_ambient + P × Rth（最终平衡温度）
        - α = exp(-dt/tau)

        Args:
            power_mw: 功耗（mW）
            dt: 时间步长（s），通常为帧时间（如 1/30s）

        Returns:
            更新后的温度（°C）
        """
        # 转换功耗单位：mW -> W
        power_w = power_mw / 1000.0

        # 最终平衡温度 = 环境温度 + 功耗 × 热阻
        T_infinity = self.T_ambient + power_w * self.Rth

        # 指数平滑系数
        alpha = np.exp(-dt / self.tau)

        # 更新当前温度
        self.T_current = T_infinity - (T_infinity - self.T_current) * alpha

        # 记录历史
        self._history.append(self.T_current)

        return self.T_current

    def get_temperature(self):
        """获取当前温度.

        Returns:
            当前温度（°C）
        """
        return self.T_current

    def get_dvfs_target(self):
        """获取 DVFS 目标模式.

        根据当前温度判断应该使用什么频率模式。

        Returns:
            "low_power" 如果温度 > 阈值
            "performance" 如果温度 <= 阈值
        """
        if self.T_current > self.T_threshold:
            return "low_power"
        return "performance"

    def get_history(self):
        """获取温度历史记录.

        Returns:
            温度列表的拷贝
        """
        return self._history.copy()

    def reset(self):
        """重置温度到环境温度，清空历史."""
        self.T_current = self.T_ambient
        self._history = []
