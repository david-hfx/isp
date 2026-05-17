"""Demosaic 去马赛克模块.

功能说明：
- 手机 camera sensor 使用的 Bayer 格式，每个像素只能感受 R/G/B 一种颜色
- 要得到彩色图像，需要通过周围像素推测出缺失的两个颜色值
- 这个过程叫做 Demosaicing（去马赛克）

Bayer 格式说明：
- 常见的 RGGB 排列：R(0,0), G1(0,1), G2(1,0), B(1,1) 循环
- 还有 GRBG、GBRG、BGGR 等变体
- 本模块支持所有四种 Bayer 排列

算法说明：
1. Bilinear（双线性）：float32 精度的直接邻域插值，保留高位深数据
2. Edge-aware（边缘感知）：更好的色彩过渡，但计算量更大

输出：
- 输入：(H, W) 的单通道 Bayer RAW 图
- 输出：(H, W, 3) 的 RGB 彩色图，值范围 [0, 1]，float32
"""

import numpy as np
import cv2

_PATTERNS = {
    "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
    "GRBG": {"R": (0, 1), "G1": (0, 0), "G2": (1, 1), "B": (1, 0)},
    "GBRG": {"R": (1, 0), "G1": (1, 1), "G2": (0, 0), "B": (0, 1)},
    "BGGR": {"R": (1, 1), "G1": (1, 0), "G2": (0, 1), "B": (0, 0)},
}


class Demosaic:
    """去马赛克（Demosaicing）.

    将 Bayer 格式的 RAW 图像转换为 RGB 彩色图像。

    Attributes:
        pattern: Bayer 排列模式，可选 "RGGB", "GRBG", "GBRG", "BGGR"
        algo: 去马赛克算法，可选 "bilinear"（快速）或 "edge_aware"（高质量）
        bit_depth: 输入 RAW 数据的位深，用于正确归一化 uint16 数据
    """

    def __init__(self, pattern="RGGB", algo="bilinear", bit_depth=10):
        self.pattern = pattern
        self.algo = algo
        self.bit_depth = bit_depth

    def __call__(self, raw):
        if self.algo == "bilinear":
            return self._bilinear(raw)
        elif self.algo == "edge_aware":
            return self._edge_aware(raw)
        else:
            raise ValueError(f"不支持的算法: {self.algo}")

    def _normalize_raw(self, raw):
        if raw.dtype == np.uint16:
            max_val = float(2 ** self.bit_depth - 1)
            return raw.astype(np.float32) / max_val
        elif raw.dtype == np.uint8:
            return raw.astype(np.float32) / 255.0
        else:
            return raw.astype(np.float32)

    def _bilinear(self, raw):
        raw_f = self._normalize_raw(raw)
        H, W = raw_f.shape
        p = np.pad(raw_f, 2, mode='reflect')

        c = p[2:H+2, 2:W+2]
        le = p[2:H+2, 1:W+1]
        ri = p[2:H+2, 3:W+3]
        tp = p[1:H+1, 2:W+2]
        bt = p[3:H+3, 2:W+2]
        tl = p[1:H+1, 1:W+1]
        tr = p[1:H+1, 3:W+3]
        bl = p[3:H+3, 1:W+1]
        br = p[3:H+3, 3:W+3]

        pat = _PATTERNS[self.pattern]

        pos_R = np.zeros((H, W), bool)
        pos_R[pat["R"][0]::2, pat["R"][1]::2] = True
        pos_G1 = np.zeros((H, W), bool)
        pos_G1[pat["G1"][0]::2, pat["G1"][1]::2] = True
        pos_G2 = np.zeros((H, W), bool)
        pos_G2[pat["G2"][0]::2, pat["G2"][1]::2] = True
        pos_B = np.zeros((H, W), bool)
        pos_B[pat["B"][0]::2, pat["B"][1]::2] = True

        R_out = np.zeros((H, W), np.float32)
        G_out = np.zeros((H, W), np.float32)
        B_out = np.zeros((H, W), np.float32)

        R_out[pos_R] = c[pos_R]
        self._fill_channel(R_out, pat["R"], pos_G1, pos_G2, pos_B,
                           le, ri, tp, bt, tl, tr, bl, br)

        B_out[pos_B] = c[pos_B]
        self._fill_channel(B_out, pat["B"], pos_G1, pos_G2, pos_R,
                           le, ri, tp, bt, tl, tr, bl, br)

        G_out[pos_G1] = c[pos_G1]
        G_out[pos_G2] = c[pos_G2]
        G_out[pos_R] = ((le + ri + tp + bt) / 4.0)[pos_R]
        G_out[pos_B] = ((le + ri + tp + bt) / 4.0)[pos_B]

        return np.clip(np.stack([R_out, G_out, B_out], axis=-1), 0.0, 1.0)

    def _fill_channel(self, out, color_pos, pos_G1, pos_G2, pos_diag,
                      le, ri, tp, bt, tl, tr, bl, br):
        cr = color_pos[0]
        g1r = _PATTERNS[self.pattern]["G1"][0]
        g2r = _PATTERNS[self.pattern]["G2"][0]

        if g1r == cr:
            out[pos_G1] = ((le + ri) / 2.0)[pos_G1]
        else:
            out[pos_G1] = ((tp + bt) / 2.0)[pos_G1]

        if g2r == cr:
            out[pos_G2] = ((le + ri) / 2.0)[pos_G2]
        else:
            out[pos_G2] = ((tp + bt) / 2.0)[pos_G2]

        out[pos_diag] = ((tl + tr + bl + br) / 4.0)[pos_diag]

    def _edge_aware(self, raw):
        code_map = {
            "RGGB": cv2.COLOR_BAYER_RG2RGB_EA,
            "GRBG": cv2.COLOR_BAYER_GR2RGB_EA,
            "GBRG": cv2.COLOR_BAYER_GB2RGB_EA,
            "BGGR": cv2.COLOR_BAYER_BG2RGB_EA,
        }
        code = code_map.get(self.pattern)
        if code is None:
            return self._bilinear(raw)

        if raw.dtype == np.uint16:
            actual_max = raw.max()
            actual_min = raw.min()
            actual_range = float(actual_max - actual_min)
            if actual_range > 0:
                scaled = (raw.astype(np.float32) - actual_min) / actual_range * 255.0
                raw_input = np.clip(scaled, 0, 255).astype(np.uint8)
            else:
                raw_input = np.full(raw.shape, 128, dtype=np.uint8)
        elif raw.dtype == np.float32:
            raw_input = np.clip(raw * 255.0, 0, 255).astype(np.uint8)
        else:
            raw_input = raw.astype(np.uint8)

        rgb = cv2.cvtColor(raw_input, code)
        return rgb.astype(np.float32) / 255.0
