"""Resource cost catalog for ISP modules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleCost:
    """Static per-module resource cost hints."""

    ops_per_pixel: int
    read_passes: int
    write_passes: int
    domain: str

    @property
    def passes(self):
        return self.read_passes + self.write_passes


MODULE_COSTS = {
    "blc": ModuleCost(ops_per_pixel=1, read_passes=1, write_passes=1, domain="raw"),
    "dpc": ModuleCost(ops_per_pixel=5, read_passes=2, write_passes=1, domain="raw"),
    "lsc": ModuleCost(ops_per_pixel=1, read_passes=1, write_passes=1, domain="raw"),
    "raw_awb": ModuleCost(ops_per_pixel=2, read_passes=1, write_passes=1, domain="raw"),
    "rawnr": ModuleCost(ops_per_pixel=50, read_passes=4, write_passes=2, domain="raw"),
    "demosaic": ModuleCost(ops_per_pixel=10, read_passes=2, write_passes=2, domain="rgb"),
    "false_color": ModuleCost(ops_per_pixel=15, read_passes=3, write_passes=1, domain="rgb"),
    "awb": ModuleCost(ops_per_pixel=3, read_passes=1, write_passes=1, domain="rgb"),
    "ccm": ModuleCost(ops_per_pixel=9, read_passes=1, write_passes=1, domain="rgb"),
    "dg": ModuleCost(ops_per_pixel=3, read_passes=1, write_passes=1, domain="rgb"),
    "gamma": ModuleCost(ops_per_pixel=3, read_passes=1, write_passes=1, domain="rgb"),
    "chroma_denoise": ModuleCost(ops_per_pixel=30, read_passes=3, write_passes=1, domain="rgb"),
    "sharpen": ModuleCost(ops_per_pixel=27, read_passes=2, write_passes=1, domain="rgb"),
    "tone_mapping": ModuleCost(ops_per_pixel=20, read_passes=3, write_passes=1, domain="rgb"),
    "yuv_denoise": ModuleCost(ops_per_pixel=20, read_passes=3, write_passes=1, domain="post"),
    "hdr": ModuleCost(ops_per_pixel=12, read_passes=4, write_passes=2, domain="post"),
    "mfnrc": ModuleCost(ops_per_pixel=60, read_passes=4, write_passes=2, domain="post"),
    "scale": ModuleCost(ops_per_pixel=4, read_passes=1, write_passes=1, domain="post"),
    "output": ModuleCost(ops_per_pixel=4, read_passes=1, write_passes=1, domain="post"),
}


def get_module_cost(module):
    return MODULE_COSTS.get(module, ModuleCost(ops_per_pixel=0, read_passes=1, write_passes=1, domain="unknown"))
