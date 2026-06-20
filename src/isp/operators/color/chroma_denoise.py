import numpy as np
import cv2


def _gaussian_kernel1d(ksize, sigma):
    coords = np.arange(ksize, dtype=np.float32) - (ksize - 1) / 2.0
    kernel = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return (kernel / kernel.sum()).astype(np.float32)


def _gaussian_blur2d(img, ksize, sigma):
    """Separable Gaussian blur with reflect padding.

    Uses scipy.ndimage.correlate1d for vectorized performance,
    matching Torch _gaussian_blur2d behavior.
    """
    from scipy.ndimage import correlate1d

    if ksize % 2 == 0:
        ksize += 1
    kernel_1d = _gaussian_kernel1d(ksize, sigma)

    if len(img.shape) == 2:
        result = correlate1d(img.astype(np.float64), kernel_1d, axis=1, mode="reflect")
        result = correlate1d(result, kernel_1d, axis=0, mode="reflect")
        return result.astype(np.float32)
    else:
        result = correlate1d(img.astype(np.float64), kernel_1d, axis=1, mode="reflect")
        result = correlate1d(result, kernel_1d, axis=0, mode="reflect")
        return result.astype(np.float32)


class ChromaDenoise:
    RGB_TO_YCBCR = np.array([[0.299, 0.587, 0.114],
                             [-0.169, -0.331, 0.5],
                             [0.5, -0.419, -0.081]], dtype=np.float32)
    YCBCR_TO_RGB = np.array([[1.0, 0.0, 1.402],
                             [1.0, -0.344, -0.714],
                             [1.0, 1.772, 0.0]], dtype=np.float32)

    def __init__(self, d=9, sigma_color=50, sigma_space=50, parity_mode=False):
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.parity_mode = parity_mode

    def _rgb_to_ycbcr(self, img):
        ycbcr = img @ self.RGB_TO_YCBCR.T
        ycbcr[:, :, 1] += 0.5
        ycbcr[:, :, 2] += 0.5
        return ycbcr

    def _ycbcr_to_rgb(self, ycbcr):
        ycbcr_c = ycbcr.copy()
        ycbcr_c[:, :, 1] -= 0.5
        ycbcr_c[:, :, 2] -= 0.5
        return ycbcr_c @ self.YCBCR_TO_RGB.T

    def __call__(self, img):
        ycbcr = self._rgb_to_ycbcr(img)

        if self.parity_mode:
            ksize = max(3, int(self.sigma_space / 10) * 2 + 1)
            sigma = max(self.sigma_space / 30.0, 0.1)
            ycbcr[:, :, 1] = _gaussian_blur2d(ycbcr[:, :, 1], ksize, sigma)
            ycbcr[:, :, 2] = _gaussian_blur2d(ycbcr[:, :, 2], ksize, sigma)
        else:
            cb_u8 = (ycbcr[:, :, 1] * 255).clip(0, 255).astype(np.uint8)
            cr_u8 = (ycbcr[:, :, 2] * 255).clip(0, 255).astype(np.uint8)
            cb_denoised = cv2.bilateralFilter(cb_u8, self.d, self.sigma_color, self.sigma_space)
            cr_denoised = cv2.bilateralFilter(cr_u8, self.d, self.sigma_color, self.sigma_space)
            ycbcr[:, :, 1] = cb_denoised.astype(np.float32) / 255.0
            ycbcr[:, :, 2] = cr_denoised.astype(np.float32) / 255.0

        rgb = self._ycbcr_to_rgb(ycbcr)
        return np.clip(rgb, 0, 1).astype(np.float32)
