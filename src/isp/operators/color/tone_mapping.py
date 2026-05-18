import cv2
import numpy as np


class ToneMapping:
    def __init__(self, algo="global", target_brightness=0.5, local_weight=0.3):
        self.algo = algo
        self.target_brightness = target_brightness
        self.local_weight = local_weight

    def _global_tone_map(self, img):
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        current_brightness = float(lum.mean())
        if current_brightness < 1e-8:
            return img
        if abs(current_brightness - self.target_brightness) / max(self.target_brightness, 1e-8) < 0.1:
            return img
        gain = self.target_brightness / current_brightness
        gain = min(max(gain, 0.5), 3.0)
        return img * gain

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
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)
