"""Configuration validation for ISP pipelines."""


VALID_PATTERNS = {"RGGB", "GRBG", "GBRG", "BGGR"}
VALID_OUTPUT_FORMATS = {"yuv420_nv12", "yuv420_nv21", "rgb888", "rgb10"}
VALID_BIT_DEPTHS = (8, 10, 12, 14, 16)


def validate_pipeline_config(config):
    isp = config.get("isp", {})
    modules = config.get("modules", {})
    bit_depth = isp.get("bit_depth", 10)
    pattern = isp.get("bayer_pattern", "RGGB").upper()
    resolution = isp.get("resolution")
    fps = isp.get("fps", 30)

    if pattern not in VALID_PATTERNS:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    if bit_depth not in VALID_BIT_DEPTHS:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")
    if fps <= 0:
        raise ValueError("FPS must be positive")
    if resolution is not None:
        if len(resolution) != 2 or min(resolution) < 2:
            raise ValueError("resolution must be [width, height] with dimensions >= 2")
    out_fmt = modules.get("output", {}).get("format", "yuv420_nv12")
    if out_fmt not in VALID_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format: {out_fmt}")
