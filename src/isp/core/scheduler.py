"""Pipeline scheduling constants and resource-cost hints.

这个文件回答两个学习问题：
- ISP 模块按什么顺序执行？
- 每个模块大概有多重？

`MODULE_COSTS` 是教学估算表，用于 trace/power/thermal 对比。它不是来自
某个真实 ISP 芯片的数据表，所以适合比较“相对热热点”，不适合当绝对功耗。
"""

from ..models.catalog import MODULE_COSTS


MODULE_ORDER = [
    "blc", "dpc", "lsc", "raw_awb", "rawnr",
    "demosaic", "false_color", "awb", "ccm", "dg",
    "gamma", "chroma_denoise", "sharpen", "tone_mapping",
]

PE_ORDER = ["yuv_denoise", "hdr", "mfnrc", "scale", "output"]

RAW_STAGE = {"blc", "dpc", "lsc", "raw_awb", "rawnr"}
RGB_STAGE = {
    "demosaic", "false_color", "awb", "ccm", "dg",
    "gamma", "chroma_denoise", "sharpen", "tone_mapping",
    "yuv_denoise", "hdr", "mfnrc", "scale", "output",
}

MODULE_PASSES = {name: cost.passes for name, cost in MODULE_COSTS.items()}
MODULE_OPS_PER_PIXEL = {name: cost.ops_per_pixel for name, cost in MODULE_COSTS.items()}
