"""RC thermal model with DVFS hysteresis.

热模型解决的是“功耗随时间如何变成温度”的问题。单帧峰值功耗并不等于温度；
持续平均功耗才会让温度慢慢爬升。
"""

import numpy as np


class ThermalModel:
    """Simple RC thermal response model.

    `T_high` / `T_low` 是 hysteresis：
    - 温度超过 `T_high` 才进入 low_power。
    - 温度降到 `T_low` 以下才恢复 performance。

    这样可以避免温度在单一阈值附近来回抖动。
    ``T_threshold`` is retained as a compatibility alias for ``T_high``.
    """

    def __init__(
        self,
        T_ambient=25.0,
        Rth=10.0,
        tau=60.0,
        T_threshold=45.0,
        T_high=None,
        T_low=None,
    ):
        self.T_ambient = float(T_ambient)
        self.Rth = float(Rth)
        self.tau = float(tau)
        self.T_high = float(T_high if T_high is not None else T_threshold)
        self.T_low = float(T_low if T_low is not None else self.T_high - 2.0)
        self.T_threshold = self.T_high
        self.T_current = self.T_ambient
        self._dvfs = "low_power" if self.T_current > self.T_high else "performance"
        self._history = []
        self._power_history = []

    def _update_dvfs(self):
        if self._dvfs == "performance" and self.T_current > self.T_high:
            self._dvfs = "low_power"
        elif self._dvfs == "low_power" and self.T_current < self.T_low:
            self._dvfs = "performance"

    def step(self, power_mw, dt):
        """Advance the thermal state by dt seconds under average power.

        `power_mw` 应该是一个时间窗口内的平均功耗。pipeline 中这个窗口就是
        一个输出帧周期 `1 / fps`。
        """
        power_w = max(float(power_mw), 0.0) / 1000.0
        dt = max(float(dt), 0.0)
        tau = max(self.tau, 1e-9)
        T_infinity = self.T_ambient + power_w * self.Rth
        alpha = np.exp(-dt / tau)
        self.T_current = T_infinity - (T_infinity - self.T_current) * alpha
        self._update_dvfs()
        self._history.append(self.T_current)
        self._power_history.append(power_mw)
        return self.T_current

    def step_idle(self, dt):
        return self.step(0.0, dt)

    def get_temperature(self):
        return self.T_current

    def get_dvfs_target(self):
        self._update_dvfs()
        return self._dvfs

    def get_history(self):
        return self._history.copy()

    def get_power_history(self):
        return self._power_history.copy()

    def reset(self):
        self.T_current = self.T_ambient
        self._dvfs = "low_power" if self.T_current > self.T_high else "performance"
        self._history = []
        self._power_history = []
