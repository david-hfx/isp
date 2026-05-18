"""Execution tracing primitives for ISP pipelines."""

from dataclasses import asdict, dataclass


@dataclass
class TraceEvent:
    """Structured execution trace for one ISP module invocation."""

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
    skipped: bool = False

    def to_dict(self):
        return asdict(self)
