"""Pipeline scheduling constants and lightweight policy helpers."""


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

MODULE_PASSES = {
    "blc": 2, "dpc": 3, "lsc": 2, "raw_awb": 2, "rawnr": 6,
    "demosaic": 4, "false_color": 4, "awb": 2, "ccm": 2, "dg": 2,
    "gamma": 2, "chroma_denoise": 4, "sharpen": 3, "tone_mapping": 4,
    "yuv_denoise": 4, "hdr": 6, "mfnrc": 6, "scale": 2, "output": 2,
}

MODULE_OPS_PER_PIXEL = {
    "blc": 1, "dpc": 5, "lsc": 1, "raw_awb": 2, "rawnr": 50,
    "demosaic": 10, "false_color": 15, "awb": 3, "ccm": 9, "dg": 3,
    "gamma": 3, "chroma_denoise": 30, "sharpen": 27, "tone_mapping": 20,
    "yuv_denoise": 20, "hdr": 12, "mfnrc": 60, "scale": 4, "output": 4,
}
