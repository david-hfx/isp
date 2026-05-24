"""Execution tracing primitives for ISP pipelines.

Trace 是这个项目的学习窗口。最终图像只能告诉你“结果长什么样”，trace 可以
告诉你“每一步数据发生了什么变化、花了多少估算资源、是否被热策略跳过”。
"""

from dataclasses import asdict, dataclass


@dataclass
class TraceEvent:
    """Structured execution trace for one ISP module invocation.

    兼容字段：
    - `ops` / `bandwidth_bytes` / `power_mw` 保留给旧代码。

    推荐学习字段：
    - `ops_per_frame`：这一模块每输出帧估算运算量。
    - `bytes_per_frame`：这一模块每输出帧估算内存访问量。
    - `avg_power_mw` / `energy_mj`：由帧率和能量系数推导出的教学功耗。
    """

    name: str
    stage: str
    elapsed_ms: float
    input_shape: tuple | None
    output_shape: tuple | None
    input_dtype: str | None
    output_dtype: str | None
    input_range: tuple | None
    output_range: tuple | None
    ops: int
    bandwidth_bytes: int
    power_mw: float
    temperature_c: float | None
    dvfs: str
    ops_per_frame: int = 0
    bytes_per_frame: int = 0
    bandwidth_mb_s: float = 0.0
    compute_power_mw: float = 0.0
    memory_power_mw: float = 0.0
    static_power_mw: float = 0.0
    avg_power_mw: float = 0.0
    energy_mj: float = 0.0
    skipped: bool = False

    def to_dict(self):
        return asdict(self)
