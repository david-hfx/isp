"""RAW file loading and metadata extraction."""

from dataclasses import dataclass

import numpy as np
import rawpy


PATTERN_MAP = {
    (0, 1, 3, 2): "RGGB",
    (1, 0, 2, 3): "GRBG",
    (3, 2, 0, 1): "GBRG",
    (2, 3, 1, 0): "BGGR",
}

XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])


@dataclass
class RawMetadata:
    raw_image: np.ndarray
    pattern: str
    black_level: int
    white_level: int
    bit_depth: int
    r_gain: float
    b_gain: float
    dg_gain: float
    pixel_aspect: float
    ccm: np.ndarray
    camera_whitebalance: list | tuple | None
    color_desc: str
    raw_pattern: tuple

    def as_legacy_tuple(self):
        return (
            self.raw_image, self.pattern, self.black_level, self.white_level,
            self.bit_depth, self.r_gain, self.b_gain, self.dg_gain,
            self.pixel_aspect, self.ccm, self.ccm,
        )


def _row_normalized_camera_ccm(raw):
    rgb_xyz = raw.rgb_xyz_matrix[:3, :3].astype(np.float64)
    ccm = XYZ_TO_SRGB @ np.linalg.inv(rgb_xyz)
    for i in range(3):
        row_sum = ccm[i].sum()
        if abs(row_sum) > 1e-8:
            ccm[i] /= row_sum
    return ccm


def _estimate_bit_depth(white_level):
    bit_depth = 0
    tmp = int(white_level)
    while tmp > 0:
        bit_depth += 1
        tmp >>= 1
    return max(bit_depth, 10)


def _extract_channels(raw_image, pattern):
    if pattern == "RGGB":
        r = raw_image[0::2, 0::2].astype(np.float64)
        g1 = raw_image[0::2, 1::2].astype(np.float64)
        g2 = raw_image[1::2, 0::2].astype(np.float64)
        b = raw_image[1::2, 1::2].astype(np.float64)
    elif pattern == "BGGR":
        b = raw_image[0::2, 0::2].astype(np.float64)
        g1 = raw_image[0::2, 1::2].astype(np.float64)
        g2 = raw_image[1::2, 0::2].astype(np.float64)
        r = raw_image[1::2, 1::2].astype(np.float64)
    elif pattern == "GRBG":
        g1 = raw_image[0::2, 0::2].astype(np.float64)
        r = raw_image[0::2, 1::2].astype(np.float64)
        b = raw_image[1::2, 0::2].astype(np.float64)
        g2 = raw_image[1::2, 1::2].astype(np.float64)
    elif pattern == "GBRG":
        g1 = raw_image[0::2, 0::2].astype(np.float64)
        b = raw_image[0::2, 1::2].astype(np.float64)
        r = raw_image[1::2, 0::2].astype(np.float64)
        g2 = raw_image[1::2, 1::2].astype(np.float64)
    else:
        r = raw_image[0::2, 0::2].astype(np.float64)
        g1 = raw_image[0::2, 1::2].astype(np.float64)
        g2 = raw_image[1::2, 0::2].astype(np.float64)
        b = raw_image[1::2, 1::2].astype(np.float64)
    return r, g1, g2, b


def _white_level(raw, raw_image):
    camera_white_level = raw.camera_white_level_per_channel
    if camera_white_level is not None and camera_white_level[0] is not None:
        return int(np.mean([x for x in camera_white_level if x is not None]))
    if hasattr(raw, "white_level") and raw.white_level is not None and raw.white_level > 0:
        return int(raw.white_level)
    return int(raw_image.max())


def _wb_gains(raw, r_blc, g_blc, b_blc):
    camera_wb = raw.camera_whitebalance
    if camera_wb is not None and len(camera_wb) >= 4:
        g1_val = camera_wb[1] if camera_wb[1] > 0 else 0
        g2_val = camera_wb[3] if len(camera_wb) > 3 and camera_wb[3] > 0 else 0
        g_val = g1_val if g1_val > 0 else g2_val
        if g_val > 0 and camera_wb[0] > 0 and camera_wb[2] > 0:
            return camera_wb[0] / g_val, camera_wb[2] / g_val

    g_mean = max(g_blc.mean(), 1e-8)
    return g_mean / max(r_blc.mean(), 1e-8), g_mean / max(b_blc.mean(), 1e-8)


def load_raw_metadata(path):
    raw = rawpy.imread(path)
    raw_image = raw.raw_image_visible.copy()

    black_level = raw.black_level_per_channel
    if black_level is None:
        black_level = [0, 0, 0, 0]
    bl = int(np.mean(black_level))
    wl = _white_level(raw, raw_image)
    raw_pattern = tuple(raw.raw_pattern.flatten())
    pattern = PATTERN_MAP.get(raw_pattern, "RGGB")

    pixel_aspect = raw.sizes.pixel_aspect
    if pixel_aspect is None or pixel_aspect == 0:
        pixel_aspect = 1.0

    r_ch, g1_ch, g2_ch, b_ch = _extract_channels(raw_image, pattern)
    r_blc = r_ch - bl
    g_blc = (g1_ch + g2_ch) / 2.0 - bl
    b_blc = b_ch - bl

    r_gain, b_gain = _wb_gains(raw, r_blc, g_blc, b_blc)
    r_gain = min(max(r_gain, 0.5), 4.0)
    b_gain = min(max(b_gain, 0.5), 4.0)

    raw_max_after_blc = max(float(raw_image.astype(np.float32).max() - bl), 1.0)
    estimated_brightness = g_blc.mean() / raw_max_after_blc
    dg_gain = 0.45 / max(estimated_brightness, 0.01)
    dg_gain = min(max(dg_gain, 0.5), 8.0)

    meta = RawMetadata(
        raw_image=raw_image,
        pattern=pattern,
        black_level=bl,
        white_level=wl,
        bit_depth=_estimate_bit_depth(wl),
        r_gain=float(r_gain),
        b_gain=float(b_gain),
        dg_gain=float(dg_gain),
        pixel_aspect=float(pixel_aspect),
        ccm=_row_normalized_camera_ccm(raw),
        camera_whitebalance=raw.camera_whitebalance,
        color_desc=raw.color_desc.decode(),
        raw_pattern=raw_pattern,
    )
    raw.close()
    return meta
