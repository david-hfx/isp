import numpy as np


class RAWAWB:

    _PATTERNS = {
        "RGGB": (0, 0, 0, 1, 1, 0, 1, 1),
        "GRBG": (0, 1, 0, 0, 1, 1, 1, 0),
        "GBRG": (1, 0, 0, 0, 1, 1, 0, 1),
        "BGGR": (1, 1, 0, 1, 1, 0, 0, 0),
    }

    def __init__(self, gain=(1.0, 1.0, 1.0), mode="fixed", threshold=0.1, pattern="RGGB", strength=1.0,
                 bit_depth=10, white_level=None):
        self.gain = np.array(gain, dtype=np.float32)
        self.mode = mode
        self.threshold = threshold
        self.pattern = pattern.upper()
        self.strength = strength
        self.white_level = white_level if white_level is not None else (1 << bit_depth) - 1
        if self.pattern not in self._PATTERNS:
            raise ValueError(f"Unsupported pattern: {pattern}")

    def compute_gain_from_stat(self, wb_stat):
        zone_R = wb_stat["zone_R_avg"]
        zone_G = wb_stat["zone_G_avg"]
        zone_B = wb_stat["zone_B_avg"]

        eps = 1e-6
        R_over_G = zone_R / (zone_G + eps)
        B_over_G = zone_B / (zone_G + eps)

        mask = (np.abs(R_over_G - 1.0) < self.threshold) & (np.abs(B_over_G - 1.0) < self.threshold)

        if np.sum(mask) > 0:
            white_R = np.mean(zone_R[mask])
            white_G = np.mean(zone_G[mask])
            white_B = np.mean(zone_B[mask])
            R_gain = white_G / (white_R + eps)
            B_gain = white_G / (white_B + eps)
        else:
            global_R = wb_stat["global_R"]
            global_G = wb_stat["global_G"]
            global_B = wb_stat["global_B"]
            R_gain = global_G / (global_R + eps)
            B_gain = global_G / (global_B + eps)

        R_gain = np.clip(R_gain, 0.5, 3.0)
        B_gain = np.clip(B_gain, 0.5, 3.0)

        return np.array([R_gain, 1.0, B_gain], dtype=np.float32)

    def __call__(self, raw, wb_stat=None):
        if self.mode == "auto" and wb_stat is not None:
            self.gain = self.compute_gain_from_stat(wb_stat)

        effective_gain = np.array([1.0 + self.strength * (g - 1.0) for g in self.gain], dtype=np.float32)

        r_r, r_c, g1_r, g1_c, g2_r, g2_c, b_r, b_c = self._PATTERNS[self.pattern]

        R_gain = effective_gain[0]
        G_gain = effective_gain[1]
        B_gain = effective_gain[2]

        dtype = raw.dtype
        result = raw.astype(np.float32)

        result[r_r::2, r_c::2] *= R_gain
        result[g1_r::2, g1_c::2] *= G_gain
        result[g2_r::2, g2_c::2] *= G_gain
        result[b_r::2, b_c::2] *= B_gain

        if dtype == np.uint8:
            result = np.clip(result, 0, min(self.white_level, 255))
        elif dtype == np.uint16:
            result = np.clip(result, 0, min(self.white_level, 65535))

        return result.astype(dtype)
