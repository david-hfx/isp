import numpy as np
import cv2


class ChromaDenoise:
    def __init__(self, d=9, sigma_color=50, sigma_space=50):
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def _rgb_to_ycbcr(self, img):
        r = img[:, :, 0]
        g = img[:, :, 1]
        b = img[:, :, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.169 * r - 0.331 * g + 0.5 * b + 0.5
        cr = 0.5 * r - 0.419 * g - 0.081 * b + 0.5
        return np.stack([y, cb, cr], axis=-1)

    def _ycbcr_to_rgb(self, ycbcr):
        y = ycbcr[:, :, 0]
        cb = ycbcr[:, :, 1]
        cr = ycbcr[:, :, 2]
        r = y + 1.402 * (cr - 0.5)
        g = y - 0.344 * (cb - 0.5) - 0.714 * (cr - 0.5)
        b = y + 1.772 * (cb - 0.5)
        return np.stack([r, g, b], axis=-1)

    def __call__(self, img):
        ycbcr = self._rgb_to_ycbcr(img)
        cb_u8 = (ycbcr[:, :, 1] * 255).clip(0, 255).astype(np.uint8)
        cr_u8 = (ycbcr[:, :, 2] * 255).clip(0, 255).astype(np.uint8)
        cb_denoised = cv2.bilateralFilter(cb_u8, self.d, self.sigma_color, self.sigma_space)
        cr_denoised = cv2.bilateralFilter(cr_u8, self.d, self.sigma_color, self.sigma_space)
        ycbcr[:, :, 1] = cb_denoised.astype(np.float32) / 255.0
        ycbcr[:, :, 2] = cr_denoised.astype(np.float32) / 255.0
        rgb = self._ycbcr_to_rgb(ycbcr)
        return np.clip(rgb, 0, 1).astype(np.float32)
