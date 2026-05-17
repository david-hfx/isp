import numpy as np
from scipy.ndimage import uniform_filter


class ImageMetrics:

    @staticmethod
    def colorfulness(img):
        img_f = img.astype(np.float64)
        if img_f.max() <= 1.0 + 1e-6:
            img_f = img_f * 255.0
        R = img_f[:, :, 0]
        G = img_f[:, :, 1]
        B = img_f[:, :, 2]
        rg = R - G
        yb = 0.5 * (R + G) - B
        sigma_rg = np.std(rg)
        sigma_yb = np.std(yb)
        mu_rg = np.mean(rg)
        mu_yb = np.mean(yb)
        return float(np.sqrt(sigma_rg ** 2 + sigma_yb ** 2) + 0.3 * np.sqrt(mu_rg ** 2 + mu_yb ** 2))

    @staticmethod
    def psnr(img, ref):
        img_f = img.astype(np.float64)
        ref_f = ref.astype(np.float64)
        mse = np.mean((img_f - ref_f) ** 2)
        if mse < 1e-12:
            return float('inf')
        return float(10.0 * np.log10(1.0 / mse))

    @staticmethod
    def ssim(img, ref):
        try:
            from skimage.metrics import structural_similarity
            return float(structural_similarity(img, ref, channel_axis=-1, data_range=1.0))
        except ImportError:
            pass
        img_f = img.astype(np.float64)
        ref_f = ref.astype(np.float64)
        if img_f.ndim == 3:
            img_f = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
        if ref_f.ndim == 3:
            ref_f = 0.299 * ref_f[:, :, 0] + 0.587 * ref_f[:, :, 1] + 0.114 * ref_f[:, :, 2]
        C1 = (0.01 * 1.0) ** 2
        C2 = (0.03 * 1.0) ** 2
        window_size = 11
        sigma = 1.5
        mu1 = uniform_filter(img_f, size=window_size)
        mu2 = uniform_filter(ref_f, size=window_size)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = uniform_filter(img_f ** 2, size=window_size) - mu1_sq
        sigma2_sq = uniform_filter(ref_f ** 2, size=window_size) - mu2_sq
        sigma12 = uniform_filter(img_f * ref_f, size=window_size) - mu1_mu2
        numerator = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        ssim_map = numerator / denominator
        return float(np.mean(ssim_map))

    @staticmethod
    def noise_level(img):
        img_f = img.astype(np.float64)
        if img_f.max() <= 1.0 + 1e-6:
            img_f = img_f * 255.0
        if img_f.ndim == 3:
            gray = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
        else:
            gray = img_f
        h, w = gray.shape
        block_h, block_w = h // 8, w // 8
        variances = []
        for i in range(8):
            for j in range(8):
                block = gray[i * block_h:(i + 1) * block_h, j * block_w:(j + 1) * block_w]
                variances.append(np.var(block))
        variances.sort()
        return float(np.sqrt(np.mean(variances[:len(variances) // 4])))

    @staticmethod
    def channel_ratio(img):
        img_f = img.astype(np.float64)
        if img_f.ndim == 3:
            if img_f.max() <= 1.0 + 1e-6:
                R = img_f[:, :, 0]
                G = img_f[:, :, 1]
                B = img_f[:, :, 2]
            else:
                R = img_f[:, :, 0] / 255.0
                G = img_f[:, :, 1] / 255.0
                B = img_f[:, :, 2] / 255.0
        else:
            return {"R/G": 1.0, "B/G": 1.0}
        g_mean = np.mean(G) + 1e-8
        return {
            "R/G": float(np.mean(R) / g_mean),
            "B/G": float(np.mean(B) / g_mean),
        }

    @staticmethod
    def mean_brightness(img):
        img_f = img.astype(np.float64)
        if img_f.max() <= 1.0 + 1e-6:
            img_f = img_f * 255.0
        if img_f.ndim == 3:
            gray = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
        else:
            gray = img_f
        return float(np.mean(gray) / 255.0)

    @classmethod
    def evaluate(cls, img):
        return {
            "colorfulness": cls.colorfulness(img),
            "noise_level": cls.noise_level(img),
            "channel_ratio": cls.channel_ratio(img),
            "mean_brightness": cls.mean_brightness(img),
            "psnr": None,
            "ssim": None,
        }

    @classmethod
    def evaluate_with_ref(cls, img, ref):
        result = cls.evaluate(img)
        result["psnr"] = cls.psnr(img, ref)
        result["ssim"] = cls.ssim(img, ref)
        return result
