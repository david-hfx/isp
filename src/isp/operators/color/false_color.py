import numpy as np
import cv2
from scipy.ndimage import uniform_filter


class FalseColor:
    RGB_TO_YUV = np.array([[0.299, 0.587, 0.114],
                           [-0.14713, -0.28886, 0.436],
                           [0.615, -0.51499, -0.10001]], dtype=np.float32)
    YUV_TO_RGB = np.array([[1.0, 0.0, 1.13983],
                           [1.0, -0.39465, -0.58060],
                           [1.0, 2.03211, 0.0]], dtype=np.float32)

    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    def __init__(self, strength=1.0, edge_threshold=0.05, parity_mode=False):
        self.strength = strength
        self.edge_threshold = edge_threshold
        self.parity_mode = parity_mode

    def __call__(self, img):
        yuv = self._rgb_to_yuv(img)
        Y = yuv[:, :, 0]
        U = yuv[:, :, 1]
        V = yuv[:, :, 2]

        if self.parity_mode:
            U_filt = uniform_filter(U, size=3, mode="reflect")
            V_filt = uniform_filter(V, size=3, mode="reflect")
        else:
            U_filt = cv2.GaussianBlur(U, (0, 0), 1.5)
            V_filt = cv2.GaussianBlur(V, (0, 0), 1.5)

        edge_mask = self._edge_mask(Y)

        U_out = U + edge_mask * self.strength * (U_filt - U)
        V_out = V + edge_mask * self.strength * (V_filt - V)

        yuv_out = np.stack([Y, U_out, V_out], axis=2)
        rgb_out = self._yuv_to_rgb(yuv_out)
        return np.clip(rgb_out, 0, 1)

    def _edge_mask(self, Y):
        if self.parity_mode:
            gx = cv2.filter2D(Y, cv2.CV_32F, self.SOBEL_X)
            gy = cv2.filter2D(Y, cv2.CV_32F, self.SOBEL_Y)
            grad = np.sqrt(gx * gx + gy * gy + 1e-8)
            mask = (grad > self.edge_threshold).astype(np.float32)
            mask = uniform_filter(mask, size=3, mode="reflect")
            return mask
        else:
            gx = cv2.Sobel(Y, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(Y, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.sqrt(gx * gx + gy * gy)
            mask = (grad > self.edge_threshold).astype(np.float32)
            mask = cv2.GaussianBlur(mask, (0, 0), 1.0)
            return mask

    def _rgb_to_yuv(self, img):
        yuv = img @ self.RGB_TO_YUV.T
        yuv[:, :, 1] += 0.5
        yuv[:, :, 2] += 0.5
        return yuv

    def _yuv_to_rgb(self, yuv):
        yuv_c = yuv.copy()
        yuv_c[:, :, 1] -= 0.5
        yuv_c[:, :, 2] -= 0.5
        return yuv_c @ self.YUV_TO_RGB.T
