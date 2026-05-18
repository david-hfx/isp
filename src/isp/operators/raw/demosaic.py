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

    def __init__(self, pattern="RGGB", algo="bilinear", bit_depth=10, white_level=None):
        self.pattern = pattern
        self.algo = algo
        self.bit_depth = bit_depth
        self.white_level = white_level if white_level is not None else (1 << bit_depth) - 1

    def __call__(self, raw):
        if self.algo == "bilinear":
            return self._bilinear(raw)
        elif self.algo == "edge_aware":
            return self._edge_aware(raw)
        else:
            raise ValueError(f"不支持的算法: {self.algo}")

    def _normalize_raw(self, raw):
        if raw.dtype == np.uint16:
            max_val = max(float(self.white_level), 1.0)
            return raw.astype(np.float32) / max_val
        elif raw.dtype == np.uint8:
            max_val = max(min(float(self.white_level), 255.0), 1.0)
            return raw.astype(np.float32) / max_val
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
        r_r, r_c = pat["R"]
        g1_r, g1_c = pat["G1"]
        g2_r, g2_c = pat["G2"]
        b_r, b_c = pat["B"]

        R_out = np.zeros((H, W), np.float32)
        G_out = np.zeros((H, W), np.float32)
        B_out = np.zeros((H, W), np.float32)

        R_out[r_r::2, r_c::2] = c[r_r::2, r_c::2]
        B_out[b_r::2, b_c::2] = c[b_r::2, b_c::2]
        G_out[g1_r::2, g1_c::2] = c[g1_r::2, g1_c::2]
        G_out[g2_r::2, g2_c::2] = c[g2_r::2, g2_c::2]

        if r_r == g1_r:
            R_out[g1_r::2, g1_c::2] = ((le + ri) / 2.0)[g1_r::2, g1_c::2]
        else:
            R_out[g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[g1_r::2, g1_c::2]

        if r_r == g2_r:
            R_out[g2_r::2, g2_c::2] = ((le + ri) / 2.0)[g2_r::2, g2_c::2]
        else:
            R_out[g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[g2_r::2, g2_c::2]

        R_out[b_r::2, b_c::2] = ((tl + tr + bl + br) / 4.0)[b_r::2, b_c::2]

        if b_r == g1_r:
            B_out[g1_r::2, g1_c::2] = ((le + ri) / 2.0)[g1_r::2, g1_c::2]
        else:
            B_out[g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[g1_r::2, g1_c::2]

        if b_r == g2_r:
            B_out[g2_r::2, g2_c::2] = ((le + ri) / 2.0)[g2_r::2, g2_c::2]
        else:
            B_out[g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[g2_r::2, g2_c::2]

        B_out[r_r::2, r_c::2] = ((tl + tr + bl + br) / 4.0)[r_r::2, r_c::2]

        G_out[r_r::2, r_c::2] = ((le + ri + tp + bt) / 4.0)[r_r::2, r_c::2]
        G_out[b_r::2, b_c::2] = ((le + ri + tp + bt) / 4.0)[b_r::2, b_c::2]

        return np.clip(np.stack([R_out, G_out, B_out], axis=-1), 0.0, 1.0)

    def _edge_aware(self, raw):
        raw_f = self._normalize_raw(raw)
        H, W = raw_f.shape
        p = np.pad(raw_f, 2, mode='reflect')

        pat = _PATTERNS[self.pattern]
        r_r, r_c = pat["R"]
        g1_r, g1_c = pat["G1"]
        g2_r, g2_c = pat["G2"]
        b_r, b_c = pat["B"]

        R_out = np.zeros((H, W), np.float32)
        G_out = np.zeros((H, W), np.float32)
        B_out = np.zeros((H, W), np.float32)

        R_out[r_r::2, r_c::2] = raw_f[r_r::2, r_c::2]
        B_out[b_r::2, b_c::2] = raw_f[b_r::2, b_c::2]
        G_out[g1_r::2, g1_c::2] = raw_f[g1_r::2, g1_c::2]
        G_out[g2_r::2, g2_c::2] = raw_f[g2_r::2, g2_c::2]

        G_out[r_r::2, r_c::2] = self._ea_interp_g(p, H, W, r_r, r_c)
        G_out[b_r::2, b_c::2] = self._ea_interp_g(p, H, W, b_r, b_c)

        c = p[2:H+2, 2:W+2]
        le = p[2:H+2, 1:W+1]
        ri = p[2:H+2, 3:W+3]
        tp = p[1:H+1, 2:W+2]
        bt = p[3:H+3, 2:W+2]
        tl = p[1:H+1, 1:W+1]
        tr = p[1:H+1, 3:W+3]
        bl = p[3:H+3, 1:W+1]
        br = p[3:H+3, 3:W+3]

        if r_r == g1_r:
            R_out[g1_r::2, g1_c::2] = ((le + ri) / 2.0)[g1_r::2, g1_c::2]
        else:
            R_out[g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[g1_r::2, g1_c::2]

        if r_r == g2_r:
            R_out[g2_r::2, g2_c::2] = ((le + ri) / 2.0)[g2_r::2, g2_c::2]
        else:
            R_out[g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[g2_r::2, g2_c::2]

        R_out[b_r::2, b_c::2] = ((tl + tr + bl + br) / 4.0)[b_r::2, b_c::2]

        if b_r == g1_r:
            B_out[g1_r::2, g1_c::2] = ((le + ri) / 2.0)[g1_r::2, g1_c::2]
        else:
            B_out[g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[g1_r::2, g1_c::2]

        if b_r == g2_r:
            B_out[g2_r::2, g2_c::2] = ((le + ri) / 2.0)[g2_r::2, g2_c::2]
        else:
            B_out[g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[g2_r::2, g2_c::2]

        B_out[r_r::2, r_c::2] = ((tl + tr + bl + br) / 4.0)[r_r::2, r_c::2]

        return np.clip(np.stack([R_out, G_out, B_out], axis=-1), 0.0, 1.0)

    @staticmethod
    def _ea_interp_g(p, H, W, row_off, col_off):
        h_left = p[row_off+2:H+row_off+2:2, col_off:W+col_off:2]
        h_right = p[row_off+2:H+row_off+2:2, col_off+4:W+col_off+4:2]
        v_top = p[row_off:H+row_off:2, col_off+2:W+col_off+2:2]
        v_bottom = p[row_off+4:H+row_off+4:2, col_off+2:W+col_off+2:2]

        dh = np.abs(h_left - h_right)
        dv = np.abs(v_top - v_bottom)

        g_h = (p[row_off+2:H+row_off+2:2, col_off+1:W+col_off+1:2] +
               p[row_off+2:H+row_off+2:2, col_off+3:W+col_off+3:2]) / 2.0
        g_v = (p[row_off+1:H+row_off+1:2, col_off+2:W+col_off+2:2] +
               p[row_off+3:H+row_off+3:2, col_off+2:W+col_off+2:2]) / 2.0
        g_avg = (g_h + g_v) / 2.0

        return np.where(dh < dv, g_h,
                        np.where(dh > dv, g_v, g_avg)).astype(np.float32)
