import numpy as np


class ToneMapping:
    def __init__(self, algo="global", target_brightness=0.5, local_weight=0.3):
        self.algo = algo
        self.target_brightness = target_brightness
        self.local_weight = local_weight

    def _global_tone_map(self, img):
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        lum = np.clip(lum, 0, None)
        num_bins = 256
        hist, bin_edges = np.histogram(lum.ravel(), bins=num_bins, range=(0, lum.max() + 1e-6))
        cdf = hist.cumsum().astype(np.float64)
        cdf = cdf / (cdf[-1] + 1e-8)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) * 0.5
        lum_max = lum.max() + 1e-6
        bin_idx = np.clip((lum / lum_max * (num_bins - 1)).astype(np.int32), 0, num_bins - 1)
        mapped_lum = cdf[bin_idx] * self.target_brightness * 2.0
        safe_lum = np.where(lum > 1e-8, lum, 1.0)
        ratio = np.where(lum > 1e-8, mapped_lum / safe_lum, 1.0)
        return img * ratio[:, :, np.newaxis]

    def _local_tone_map(self, img):
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        lum = np.clip(lum, 0, None)
        ksize = max(3, int(max(img.shape[0], img.shape[1]) / 8))
        if ksize % 2 == 0:
            ksize += 1
        sigma = ksize / 6.0
        local_mean = _gaussian_blur(lum, ksize, sigma)
        eps = 1e-6
        local_gain = np.clip(self.target_brightness / (local_mean + eps), 0.5, 2.0)
        local_result = img * local_gain[:, :, np.newaxis]
        global_result = self._global_tone_map(img)
        w = self.local_weight
        return global_result * (1.0 - w) + local_result * w

    def __call__(self, img):
        if self.algo == "local":
            out = self._local_tone_map(img)
        else:
            out = self._global_tone_map(img)
        return np.clip(out, 0, 1).astype(np.float32)


def _gaussian_blur(img, ksize, sigma):
    ax = np.arange(-ksize // 2 + 1.0, ksize // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / kernel.sum()
    pad = ksize // 2
    padded = np.pad(img, pad, mode="reflect")
    h, w = img.shape
    out = np.zeros_like(img)
    for i in range(ksize):
        for j in range(ksize):
            out += padded[i:i + h, j:j + w] * kernel[i, j]
    return out
