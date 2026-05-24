"""Frame-level resource accounting primitives."""

from dataclasses import asdict, dataclass


@dataclass
class ResourceEstimate:
    """Resource and power estimate for a module or a whole output frame."""

    ops_per_frame: int = 0
    bytes_per_frame: int = 0
    bandwidth_mb_s: float = 0.0
    compute_power_mw: float = 0.0
    memory_power_mw: float = 0.0
    static_power_mw: float = 0.0
    avg_power_mw: float = 0.0
    energy_mj: float = 0.0

    def to_dict(self):
        return asdict(self)
