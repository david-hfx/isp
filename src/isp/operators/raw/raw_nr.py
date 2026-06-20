"""RAW 域降噪模块（RAW Domain Noise Reduction）.

功能说明：
- RAW 域降噪在 Demosaic 之前进行，此时噪声还未扩散到 RGB 三个通道
- RAW 域降噪效果更好，但只能利用当前帧信息（无时域信息）

算法说明：
1. Bilateral（双边滤波）：
   - 空间距离近的像素权重高
   - 亮度接近的像素权重高
   - 保边降噪，但噪声抑制效果一般

2. NLM（Non-Local Means，非局部均值）：
   - 在图像中搜索相似块
   - 用相似块的加权平均替代当前像素
   - 降噪效果好，但计算量大

3. 引导滤波（Guided Filter）：
   - 利用引导图（可以是原图或另一张图）指导滤波
   - 保边效果好，计算效率高

输出：
- 输入：RAW (H, W)，uint16/uint8
- 输出：降噪后的 RAW (H, W)
"""

import numpy as np
import cv2


class RAWNR:
    """RAW 域降噪（RAW Domain Noise Reduction）.

    在去马赛克之前对 RAW 图像进行降噪处理。

    Attributes:
        algo: 算法类型，"bilateral"、"nlm" 或 "guided"
        h: 滤波强度参数（用于 NLM 和 Guided）
        template_window: 模板窗口大小（用于 NLM）
        search_window: 搜索窗口大小（用于 NLM）
        bayer_aware: 是否启用 Bayer 通道感知降噪
        pattern: Bayer 排列模式，"RGGB"/"GRBG"/"GBRG"/"BGGR"
    """

    _PATTERNS = {
        "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
        "GRBG": {"R": (0, 1), "G1": (0, 0), "G2": (1, 1), "B": (1, 0)},
        "GBRG": {"R": (1, 0), "G1": (1, 1), "G2": (0, 0), "B": (0, 1)},
        "BGGR": {"R": (1, 1), "G1": (1, 0), "G2": (0, 1), "B": (0, 0)},
    }

    PRESETS = {
        "fast": {"template_window": 3, "search_window": 9, "h_scale": 0.7},
        "quality": {"template_window": 7, "search_window": 21, "h_scale": 1.0},
        "extreme": {"template_window": 7, "search_window": 31, "h_scale": 1.25},
    }

    def __init__(self, algo="nlm", h=15, template_window=7, search_window=21, iso=100,
                 bayer_aware=True, pattern="RGGB", preset="quality", bit_depth=10, white_level=None,
                 parity_mode=False):
        self.algo = algo
        self.h = h
        preset_cfg = self.PRESETS.get(preset, self.PRESETS["quality"])
        self.template_window = template_window if template_window != 7 else preset_cfg["template_window"]
        self.search_window = search_window if search_window != 21 else preset_cfg["search_window"]
        self.h_scale = preset_cfg["h_scale"]
        self.iso = iso
        self.bayer_aware = bayer_aware
        self.pattern = pattern
        self.bit_depth = bit_depth
        self.white_level = white_level if white_level is not None else (1 << bit_depth) - 1
        self.parity_mode = parity_mode

    def noise_profile(self):
        base = self.h * self.h_scale * (self.iso / 100.0) ** 0.5
        if self.iso < 400:
            return base * 0.3
        elif self.iso > 1600:
            return base * 1.2
        return base

    def _prepare_for_denoise(self, raw):
        """准备降噪输入数据.

        Returns (raw_uint8, raw_max, needs_restore)
        """
        if raw.dtype == np.uint16:
            raw_norm = raw.astype(np.float32)
            raw_max = max(float(self.white_level), 1.0)
            return np.clip(raw_norm / raw_max * 255, 0, 255).astype(np.uint8), raw_max, True
        return raw, 255.0, False

    def _restore_dtype(self, denoised, raw_max, needs_restore):
        """还原原始数据类型."""
        if needs_restore:
            return (denoised / 255.0 * raw_max).astype(np.uint16)
        return denoised

    def _denoise_bilateral(self, raw):
        """双边滤波（Bilateral Filter）降噪.

        优点：保边降噪（edge-preserving）
        缺点：噪声抑制效果一般

        参数：d=9（滤波直径）, sigmaColor=h, sigmaSpace=h
        """
        raw_uint8, raw_max, needs_restore = self._prepare_for_denoise(raw)
        effective_h = self.noise_profile()
        denoised = cv2.bilateralFilter(raw_uint8, 9, effective_h, effective_h)
        return self._restore_dtype(denoised, raw_max, needs_restore)

    def _denoise_nlm(self, raw):
        """Non-Local Means（NLM）降噪.

        优点：降噪效果好，尤其适合高 ISO 噪声
        缺点：计算量大，速度慢

        OpenCV 参数：
        - h: 滤波强度，值越大降噪越强但越模糊
        - templateWindowSize: 模板窗口大小
        - searchWindowSize: 搜索窗口大小
        """
        raw_uint8, raw_max, needs_restore = self._prepare_for_denoise(raw)
        effective_h = self.noise_profile()
        denoised = cv2.fastNlMeansDenoising(
            raw_uint8,
            None,
            h=effective_h,
            templateWindowSize=self.template_window,
            searchWindowSize=self.search_window
        )
        return self._restore_dtype(denoised, raw_max, needs_restore)

    def _denoise_guided(self, raw):
        """引导滤波（Guided Filter）降噪.

        优点：保边效果好，计算效率高
        缺点：需要引导图（这里用原图引导）

        原理：
        - 假设输出是引导图的线性变换：q = a * I + b
        - 在窗口内最小化输入和输出的差异
        - a, b 通过最小二乘法求解
        """
        if raw.dtype == np.uint16:
            raw_norm = raw.astype(np.float32)
            raw_max = max(float(self.white_level), 1.0)
            raw_float = np.clip(raw_norm / raw_max, 0, 1).astype(np.float32)
        else:
            raw_float = raw.astype(np.float32) / 255.0
            raw_max = None

        radius = max(1, int(self.h / 3))
        effective_h = self.noise_profile()
        guided = cv2.ximgproc.createGuidedFilter(raw_float, radius, effective_h / 1000.0)
        denoised = guided.filter(raw_float)

        if raw_max is not None:
            return (denoised * raw_max).astype(np.uint16)
        return (denoised * 255).astype(np.uint8)

    def _denoise_parity(self, raw):
        """Box-filter blend denoising for NumPy/Torch parity.

        Matches TorchRAWRNR.forward() exactly using uniform_filter
        (box blur) with reflect boundary handling.
        """
        import scipy.ndimage as ndi

        if raw.dtype == np.uint16:
            raw_norm = raw.astype(np.float32)
            raw_max = max(float(self.white_level), 1.0)
            raw_f = raw_norm / raw_max
        else:
            raw_f = raw.astype(np.float32) / 255.0

        effective_h = self.h * (self.iso / 100.0) ** 0.5
        sigma = effective_h / 30.0
        ksize = int(sigma * 6) | 1
        ksize = max(ksize, 3)

        filtered = ndi.uniform_filter(raw_f, size=ksize, mode="reflect")
        blend = min(max(sigma / 10.0, 0.0), 1.0)
        result = raw_f * (1.0 - blend) + filtered * blend

        if raw.dtype == np.uint16:
            result = np.clip(result * raw_max, 0, raw_max).astype(np.uint16)
        else:
            result = np.clip(result * 255.0, 0, 255).astype(np.uint8)
        return result

    def _denoise_bayer_aware(self, raw):
        """Bayer-aware 降噪：按颜色通道分别处理，避免跨通道均衡化。"""
        pat = self._PATTERNS[self.pattern]
        result = raw.copy()

        channels = {}
        for name, (r, c) in pat.items():
            channels[name] = raw[r::2, c::2].copy()

        if self.algo == "nlm":
            for name in channels:
                channels[name] = self._denoise_nlm(channels[name])
        elif self.algo == "bilateral":
            for name in channels:
                channels[name] = self._denoise_bilateral(channels[name])
        elif self.algo == "guided":
            for name in channels:
                channels[name] = self._denoise_guided(channels[name])

        for name, (r, c) in pat.items():
            result[r::2, c::2] = channels[name]

        return result

    def __call__(self, raw):
        if self.parity_mode:
            return self._denoise_parity(raw)
        if self.bayer_aware:
            return self._denoise_bayer_aware(raw)

        if self.algo == "bilateral":
            return self._denoise_bilateral(raw)
        elif self.algo == "nlm":
            return self._denoise_nlm(raw)
        elif self.algo == "guided":
            return self._denoise_guided(raw)
        else:
            raise ValueError(f"Unsupported algo: {self.algo}")
