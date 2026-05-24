"""Power estimation for ISP resource accounting.

这里使用教学型能量模型：
- 每次运算消耗 `energy_per_op_nj`。
- 每字节内存访问消耗 `energy_per_byte_nj`。
- 每帧运行还叠加 `static_power_mw`。

这样可以清楚看到 FPS、ops、bytes 与平均功耗之间的关系。
"""

from .catalog import get_module_cost
from .resource import ResourceEstimate


class PowerModel:
    """Estimate dynamic and static power from per-frame ops and bytes.

    New code should use :meth:`estimate`. The legacy ``alpha``/``beta`` fields
    and ``calc_power`` API remain available for compatibility.
    """

    def __init__(
        self,
        alpha=1e-6,
        beta=1e-9,
        energy_per_op_nj=None,
        energy_per_byte_nj=None,
        static_power_mw=50.0,
    ):
        self.alpha = alpha
        self.beta = beta
        self.energy_per_op_nj = float(energy_per_op_nj if energy_per_op_nj is not None else 0.02)
        self.energy_per_byte_nj = float(energy_per_byte_nj if energy_per_byte_nj is not None else 0.01)
        self.static_power_mw = float(static_power_mw)
        self.stats = {}

    def calc_ops(self, module, H, W):
        cost = get_module_cost(module)
        return int(H * W * cost.ops_per_pixel)

    def estimate(self, module, ops_per_frame, bytes_per_frame, fps=30, include_static=False):
        """Estimate resource and average power for one module or one whole frame.

        单帧能量约等于 `avg_power_mw / fps`。因此 FPS 翻倍时，单帧能量不变，
        但每秒处理两倍帧数，平均功耗会翻倍。
        """
        ops_per_frame = int(max(ops_per_frame, 0))
        bytes_per_frame = int(max(bytes_per_frame, 0))
        fps = float(fps)

        bandwidth_mb_s = bytes_per_frame * fps / 1_000_000.0
        compute_power_mw = ops_per_frame * fps * self.energy_per_op_nj / 1_000_000.0
        memory_power_mw = bytes_per_frame * fps * self.energy_per_byte_nj / 1_000_000.0
        static_power_mw = self.static_power_mw if include_static else 0.0
        avg_power_mw = compute_power_mw + memory_power_mw + static_power_mw
        energy_mj = avg_power_mw / fps if fps > 0 else 0.0

        estimate = ResourceEstimate(
            ops_per_frame=ops_per_frame,
            bytes_per_frame=bytes_per_frame,
            bandwidth_mb_s=bandwidth_mb_s,
            compute_power_mw=compute_power_mw,
            memory_power_mw=memory_power_mw,
            static_power_mw=static_power_mw,
            avg_power_mw=avg_power_mw,
            energy_mj=energy_mj,
        )
        self.stats[module] = self.stats.get(module, 0.0) + avg_power_mw
        return estimate

    def estimate_frame(self, ops_per_frame, bytes_per_frame, fps=30):
        return self.estimate(
            "frame",
            ops_per_frame=ops_per_frame,
            bytes_per_frame=bytes_per_frame,
            fps=fps,
            include_static=True,
        )

    def calc_power(self, module, H, W, bandwidth):
        """Legacy module power API using alpha/beta coefficients."""
        ops = self.calc_ops(module, H, W)
        power = self.alpha * ops + self.beta * bandwidth * 1_000_000.0
        self.stats[module] = self.stats.get(module, 0.0) + power
        return power

    def total_power(self):
        return float(sum(self.stats.values()))

    def reset(self):
        self.stats = {}

    def report(self):
        lines = [f"{m}: {p:.2f} mW" for m, p in self.stats.items()]
        lines.append(f"TOTAL: {self.total_power():.2f} mW")
        return "\n".join(lines)
