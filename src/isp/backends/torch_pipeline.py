import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TorchBLC(nn.Module):
    def __init__(self, black_level=64, bit_depth=10):
        super().__init__()
        self.black_level = black_level
        self.bit_depth = bit_depth
        self.register_buffer("max_val", torch.tensor(float((1 << bit_depth) - 1)))

    def forward(self, x):
        return torch.clamp(x - self.black_level, 0, self.max_val)


class TorchDPC(nn.Module):
    def __init__(self, threshold=50):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        B, C, H, W = x.shape
        if H < 5 or W < 5:
            return x
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        shifts = [
            (-2, -2), (-2, 0), (-2, 2),
            (0, -2),           (0, 2),
            (2, -2),  (2, 0),  (2, 2),
        ]
        neighbors = torch.stack(
            [padded[:, :, 2 + dr:2 + dr + H, 2 + dc:2 + dc + W] for dr, dc in shifts],
            dim=-1,
        )
        lo, _ = torch.kthvalue(neighbors, 4, dim=-1)
        hi, _ = torch.kthvalue(neighbors, 5, dim=-1)
        median_vals = (lo + hi) / 2.0
        diff = (x - median_vals).abs()
        dead_mask = diff > self.threshold
        return torch.where(dead_mask, median_vals, x)


class TorchLSC(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class TorchRAWAWB(nn.Module):
    def __init__(self, gain=(1.0, 1.0, 1.0), pattern="RGGB", strength=1.0,
                 bit_depth=10, white_level=None):
        super().__init__()
        self.register_buffer("gain", torch.tensor(gain, dtype=torch.float32))
        self.strength = strength
        self.pattern = pattern
        self.white_level = white_level if white_level is not None else (1 << bit_depth) - 1
        self._pattern_map = {
            "RGGB": (0, 0, 0, 1, 1, 0, 1, 1),
            "GRBG": (0, 1, 0, 0, 1, 1, 1, 0),
            "GBRG": (1, 0, 0, 0, 1, 1, 0, 1),
            "BGGR": (1, 1, 0, 1, 1, 0, 0, 0),
        }

    def forward(self, x):
        B, C, H, W = x.shape
        effective_gain = 1.0 + self.strength * (self.gain - 1.0)
        r_r, r_c, g1_r, g1_c, g2_r, g2_c, b_r, b_c = self._pattern_map[self.pattern]
        result = x.clone()
        result[:, :, r_r::2, r_c::2] = result[:, :, r_r::2, r_c::2] * effective_gain[0]
        result[:, :, g1_r::2, g1_c::2] = result[:, :, g1_r::2, g1_c::2] * effective_gain[1]
        result[:, :, g2_r::2, g2_c::2] = result[:, :, g2_r::2, g2_c::2] * effective_gain[1]
        result[:, :, b_r::2, b_c::2] = result[:, :, b_r::2, b_c::2] * effective_gain[2]
        return torch.clamp(result, 0.0, float(self.white_level))


class TorchRAWRNR(nn.Module):
    def __init__(self, h=15, iso=100):
        super().__init__()
        self.h = h
        self.iso = iso

    def forward(self, x):
        effective_h = self.h * (self.iso / 100.0) ** 0.5
        sigma = effective_h / 30.0
        ksize = int(sigma * 6) | 1
        ksize = max(ksize, 3)
        B, C, H, W = x.shape
        padding = ksize // 2
        x_pad = F.pad(x, (padding, padding, padding, padding), mode="reflect")
        weights = torch.ones(1, 1, ksize, ksize, device=x.device, dtype=x.dtype) / (ksize * ksize)
        out = F.conv2d(x_pad, weights, padding=0, groups=1)
        blend = torch.clamp(torch.tensor(sigma / 10.0, device=x.device, dtype=x.dtype), 0, 1)
        return x * (1 - blend) + out * blend


class TorchDemosaic(nn.Module):
    def __init__(self, pattern="RGGB", bit_depth=10, algo="bilinear", white_level=None):
        super().__init__()
        self.pattern = pattern
        self.bit_depth = bit_depth
        self.algo = algo
        self.white_level = white_level if white_level is not None else (1 << bit_depth) - 1
        self._pattern_map = {
            "RGGB": (0, 0, 0, 1, 1, 0, 1, 1),
            "GRBG": (0, 1, 0, 0, 1, 1, 1, 0),
            "GBRG": (1, 0, 0, 0, 1, 1, 0, 1),
            "BGGR": (1, 1, 0, 1, 1, 0, 0, 0),
        }

    def forward(self, x):
        if self.algo == "bilinear":
            return self._forward_bilinear(x)
        elif self.algo == "edge_aware":
            return self._forward_edge_aware(x)
        else:
            raise ValueError(f"Unsupported algorithm: {self.algo}")

    def _forward_bilinear(self, x):
        B, C, H, W = x.shape
        max_val = max(float(self.white_level), 1.0)
        x_norm = x.float() / max_val
        p = F.pad(x_norm, (2, 2, 2, 2), mode="reflect")

        c = p[:, :, 2:H+2, 2:W+2]
        le = p[:, :, 2:H+2, 1:W+1]
        ri = p[:, :, 2:H+2, 3:W+3]
        tp = p[:, :, 1:H+1, 2:W+2]
        bt = p[:, :, 3:H+3, 2:W+2]
        tl = p[:, :, 1:H+1, 1:W+1]
        tr = p[:, :, 1:H+1, 3:W+3]
        bl = p[:, :, 3:H+3, 1:W+1]
        br = p[:, :, 3:H+3, 3:W+3]

        r_r, r_c, g1_r, g1_c, g2_r, g2_c, b_r, b_c = self._pattern_map[self.pattern]

        R_out = torch.zeros(B, 1, H, W, device=x.device, dtype=torch.float32)
        G_out = torch.zeros(B, 1, H, W, device=x.device, dtype=torch.float32)
        B_out = torch.zeros(B, 1, H, W, device=x.device, dtype=torch.float32)

        R_out[:, :, r_r::2, r_c::2] = c[:, :, r_r::2, r_c::2]
        B_out[:, :, b_r::2, b_c::2] = c[:, :, b_r::2, b_c::2]
        G_out[:, :, g1_r::2, g1_c::2] = c[:, :, g1_r::2, g1_c::2]
        G_out[:, :, g2_r::2, g2_c::2] = c[:, :, g2_r::2, g2_c::2]

        if r_r == g1_r:
            R_out[:, :, g1_r::2, g1_c::2] = ((le + ri) / 2.0)[:, :, g1_r::2, g1_c::2]
        else:
            R_out[:, :, g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[:, :, g1_r::2, g1_c::2]

        if r_r == g2_r:
            R_out[:, :, g2_r::2, g2_c::2] = ((le + ri) / 2.0)[:, :, g2_r::2, g2_c::2]
        else:
            R_out[:, :, g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[:, :, g2_r::2, g2_c::2]

        R_out[:, :, b_r::2, b_c::2] = ((tl + tr + bl + br) / 4.0)[:, :, b_r::2, b_c::2]

        if b_r == g1_r:
            B_out[:, :, g1_r::2, g1_c::2] = ((le + ri) / 2.0)[:, :, g1_r::2, g1_c::2]
        else:
            B_out[:, :, g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[:, :, g1_r::2, g1_c::2]

        if b_r == g2_r:
            B_out[:, :, g2_r::2, g2_c::2] = ((le + ri) / 2.0)[:, :, g2_r::2, g2_c::2]
        else:
            B_out[:, :, g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[:, :, g2_r::2, g2_c::2]

        B_out[:, :, r_r::2, r_c::2] = ((tl + tr + bl + br) / 4.0)[:, :, r_r::2, r_c::2]

        G_out[:, :, r_r::2, r_c::2] = ((le + ri + tp + bt) / 4.0)[:, :, r_r::2, r_c::2]
        G_out[:, :, b_r::2, b_c::2] = ((le + ri + tp + bt) / 4.0)[:, :, b_r::2, b_c::2]

        rgb = torch.cat([R_out, G_out, B_out], dim=1)
        return torch.clamp(rgb, 0.0, 1.0)

    def _forward_edge_aware(self, x):
        B, C, H, W = x.shape
        max_val = max(float(self.white_level), 1.0)
        x_norm = x.float() / max_val
        p = F.pad(x_norm, (2, 2, 2, 2), mode="reflect")

        r_r, r_c, g1_r, g1_c, g2_r, g2_c, b_r, b_c = self._pattern_map[self.pattern]

        R_out = torch.zeros(B, 1, H, W, device=x.device, dtype=torch.float32)
        G_out = torch.zeros(B, 1, H, W, device=x.device, dtype=torch.float32)
        B_out = torch.zeros(B, 1, H, W, device=x.device, dtype=torch.float32)

        R_out[:, :, r_r::2, r_c::2] = x_norm[:, :, r_r::2, r_c::2]
        B_out[:, :, b_r::2, b_c::2] = x_norm[:, :, b_r::2, b_c::2]
        G_out[:, :, g1_r::2, g1_c::2] = x_norm[:, :, g1_r::2, g1_c::2]
        G_out[:, :, g2_r::2, g2_c::2] = x_norm[:, :, g2_r::2, g2_c::2]

        G_out[:, :, r_r::2, r_c::2] = self._ea_interp_g(p, H, W, r_r, r_c)
        G_out[:, :, b_r::2, b_c::2] = self._ea_interp_g(p, H, W, b_r, b_c)

        c = p[:, :, 2:H+2, 2:W+2]
        le = p[:, :, 2:H+2, 1:W+1]
        ri = p[:, :, 2:H+2, 3:W+3]
        tp = p[:, :, 1:H+1, 2:W+2]
        bt = p[:, :, 3:H+3, 2:W+2]
        tl = p[:, :, 1:H+1, 1:W+1]
        tr = p[:, :, 1:H+1, 3:W+3]
        bl = p[:, :, 3:H+3, 1:W+1]
        br = p[:, :, 3:H+3, 3:W+3]

        if r_r == g1_r:
            R_out[:, :, g1_r::2, g1_c::2] = ((le + ri) / 2.0)[:, :, g1_r::2, g1_c::2]
        else:
            R_out[:, :, g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[:, :, g1_r::2, g1_c::2]

        if r_r == g2_r:
            R_out[:, :, g2_r::2, g2_c::2] = ((le + ri) / 2.0)[:, :, g2_r::2, g2_c::2]
        else:
            R_out[:, :, g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[:, :, g2_r::2, g2_c::2]

        R_out[:, :, b_r::2, b_c::2] = ((tl + tr + bl + br) / 4.0)[:, :, b_r::2, b_c::2]

        if b_r == g1_r:
            B_out[:, :, g1_r::2, g1_c::2] = ((le + ri) / 2.0)[:, :, g1_r::2, g1_c::2]
        else:
            B_out[:, :, g1_r::2, g1_c::2] = ((tp + bt) / 2.0)[:, :, g1_r::2, g1_c::2]

        if b_r == g2_r:
            B_out[:, :, g2_r::2, g2_c::2] = ((le + ri) / 2.0)[:, :, g2_r::2, g2_c::2]
        else:
            B_out[:, :, g2_r::2, g2_c::2] = ((tp + bt) / 2.0)[:, :, g2_r::2, g2_c::2]

        B_out[:, :, r_r::2, r_c::2] = ((tl + tr + bl + br) / 4.0)[:, :, r_r::2, r_c::2]

        rgb = torch.cat([R_out, G_out, B_out], dim=1)
        return torch.clamp(rgb, 0.0, 1.0)

    @staticmethod
    def _ea_interp_g(p, H, W, row_off, col_off):
        h_left = p[:, :, row_off+2:H+row_off+2:2, col_off:W+col_off:2]
        h_right = p[:, :, row_off+2:H+row_off+2:2, col_off+4:W+col_off+4:2]
        v_top = p[:, :, row_off:H+row_off:2, col_off+2:W+col_off+2:2]
        v_bottom = p[:, :, row_off+4:H+row_off+4:2, col_off+2:W+col_off+2:2]

        dh = (h_left - h_right).abs()
        dv = (v_top - v_bottom).abs()

        g_h = (p[:, :, row_off+2:H+row_off+2:2, col_off+1:W+col_off+1:2] +
               p[:, :, row_off+2:H+row_off+2:2, col_off+3:W+col_off+3:2]) / 2.0
        g_v = (p[:, :, row_off+1:H+row_off+1:2, col_off+2:W+col_off+2:2] +
               p[:, :, row_off+3:H+row_off+3:2, col_off+2:W+col_off+2:2]) / 2.0
        g_avg = (g_h + g_v) / 2.0

        return torch.where(dh < dv, g_h,
                           torch.where(dh > dv, g_v, g_avg))


class TorchFalseColor(nn.Module):
    def __init__(self, strength=1.0, edge_threshold=0.05):
        super().__init__()
        self.strength = strength
        self.edge_threshold = edge_threshold
        self.register_buffer("rgb_to_yuv", torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.14713, -0.28886, 0.436],
            [0.615, -0.51499, -0.10001]
        ], dtype=torch.float32))
        self.register_buffer("yuv_to_rgb", torch.tensor([
            [1.0, 0.0, 1.13983],
            [1.0, -0.39465, -0.58060],
            [1.0, 2.03211, 0.0]
        ], dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        x_perm = x.permute(0, 2, 3, 1)
        yuv = x_perm @ self.rgb_to_yuv.t()
        yuv[:, :, :, 1] += 0.5
        yuv[:, :, :, 2] += 0.5

        Y = yuv[:, :, :, 0:1].permute(0, 3, 1, 2)
        U = yuv[:, :, :, 1:2].permute(0, 3, 1, 2)
        V = yuv[:, :, :, 2:3].permute(0, 3, 1, 2)

        U_filt = F.avg_pool2d(F.pad(U, (1,1,1,1), mode="reflect"), 3, stride=1)
        V_filt = F.avg_pool2d(F.pad(V, (1,1,1,1), mode="reflect"), 3, stride=1)

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3)
        gx = F.conv2d(F.pad(Y, (1,1,1,1), mode="reflect"), sobel_x)
        gy = F.conv2d(F.pad(Y, (1,1,1,1), mode="reflect"), sobel_y)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-8)
        edge_mask = (grad > self.edge_threshold).float()
        edge_mask = F.avg_pool2d(F.pad(edge_mask, (1,1,1,1), mode="reflect"), 3, stride=1)

        U_out = U + edge_mask * self.strength * (U_filt - U)
        V_out = V + edge_mask * self.strength * (V_filt - V)

        yuv_out = torch.cat([Y, U_out, V_out], dim=1).permute(0, 2, 3, 1)
        yuv_out[:, :, :, 1] -= 0.5
        yuv_out[:, :, :, 2] -= 0.5
        rgb_out = yuv_out @ self.yuv_to_rgb.t()
        return torch.clamp(rgb_out.permute(0, 3, 1, 2), 0, 1)


class TorchAWB(nn.Module):
    def __init__(self, gain=(1.0, 1.0, 1.0)):
        super().__init__()
        self.register_buffer("gain", torch.tensor(gain, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return x * self.gain


class TorchCCM(nn.Module):
    def __init__(self, matrix=None):
        super().__init__()
        if matrix is None:
            matrix = np.eye(3, dtype=np.float32)
        self.register_buffer("matrix", torch.from_numpy(np.array(matrix, dtype=np.float32)))

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, 3)
        result = torch.matmul(x_flat, self.matrix.t())
        return result.reshape(B, H, W, C).permute(0, 3, 1, 2)


class TorchDG(nn.Module):
    def __init__(self, gain=1.0):
        super().__init__()
        self.gain = gain

    def forward(self, x):
        return torch.clamp(x * self.gain, 0, 1)


class TorchGamma(nn.Module):
    def __init__(self, gamma=2.2):
        super().__init__()
        self.gamma = gamma

    def forward(self, x):
        clipped = torch.clamp(x, 0, 1)
        if self.gamma == 2.2:
            return torch.where(clipped <= 0.0031308,
                               12.92 * clipped,
                               1.055 * torch.pow(clipped, 1.0 / 2.4) - 0.055)
        return torch.pow(clipped, 1.0 / self.gamma)


class TorchChromaDenoise(nn.Module):
    def __init__(self, sigma_color=50, sigma_space=50):
        super().__init__()
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.register_buffer("rgb_to_ycbcr", torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.169, -0.331, 0.5],
            [0.5, -0.419, -0.081]
        ], dtype=torch.float32))
        self.register_buffer("ycbcr_to_rgb", torch.tensor([
            [1.0, 0.0, 1.402],
            [1.0, -0.344, -0.714],
            [1.0, 1.772, 0.0]
        ], dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        x_perm = x.permute(0, 2, 3, 1)
        ycbcr = x_perm @ self.rgb_to_ycbcr.t()
        ycbcr[:, :, :, 1] += 0.5
        ycbcr[:, :, :, 2] += 0.5

        Y = ycbcr[:, :, :, 0:1].permute(0, 3, 1, 2)
        Cb = ycbcr[:, :, :, 1:2].permute(0, 3, 1, 2)
        Cr = ycbcr[:, :, :, 2:3].permute(0, 3, 1, 2)

        ksize = max(3, int(self.sigma_space / 10) * 2 + 1)
        Cb_filt = _gaussian_blur2d(Cb, ksize, max(self.sigma_space / 30.0, 0.1))
        Cr_filt = _gaussian_blur2d(Cr, ksize, max(self.sigma_space / 30.0, 0.1))

        ycbcr_out = torch.cat([Y, Cb_filt, Cr_filt], dim=1).permute(0, 2, 3, 1)
        ycbcr_out[:, :, :, 1] -= 0.5
        ycbcr_out[:, :, :, 2] -= 0.5
        rgb_out = ycbcr_out @ self.ycbcr_to_rgb.t()
        return torch.clamp(rgb_out.permute(0, 3, 1, 2), 0, 1)


class TorchSharpen(nn.Module):
    def __init__(self, algo="usm", strength=1.0, iso=100, noise_adaptive=True):
        super().__init__()
        self.algo = algo
        self.strength = strength
        self.iso = iso
        self.noise_adaptive = noise_adaptive
        kernel = torch.tensor([[-1., -1., -1.],
                               [-1.,  9., -1.],
                               [-1., -1., -1.]], dtype=torch.float32)
        self.register_buffer("kernel", kernel.unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        effective_strength = self.strength / (1.0 + self.iso / 6400.0) if self.noise_adaptive else self.strength
        if self.algo == "conv":
            k = self.kernel * effective_strength
            return torch.clamp(F.conv2d(x, k.expand(3, 1, 3, 3), padding=1, groups=3), 0, 1)
        elif self.algo == "usm":
            blurred = _gaussian_blur2d(x, 5, 1.0)
            return torch.clamp(x + effective_strength * (x - blurred), 0, 1)
        return x


class TorchToneMapping(nn.Module):
    def __init__(self, target_brightness=0.5):
        super().__init__()
        self.target_brightness = target_brightness

    def forward(self, x):
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        current_brightness = float(lum.mean().item())
        if current_brightness < 1e-8:
            return x
        if abs(current_brightness - self.target_brightness) / max(self.target_brightness, 1e-8) < 0.1:
            return x
        gain = self.target_brightness / current_brightness
        gain = min(max(gain, 0.5), 3.0)
        return torch.clamp(x * gain, 0, 1)


def _gaussian_kernel1d(ksize, sigma, device, dtype):
    coords = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _gaussian_blur2d(x, ksize, sigma):
    if ksize % 2 == 0:
        ksize += 1
    padding = ksize // 2
    kernel_1d = _gaussian_kernel1d(ksize, sigma, x.device, x.dtype)
    kernel_x = kernel_1d.view(1, 1, 1, ksize).expand(x.shape[1], 1, 1, ksize)
    kernel_y = kernel_1d.view(1, 1, ksize, 1).expand(x.shape[1], 1, ksize, 1)
    out = F.pad(x, (padding, padding, 0, 0), mode="reflect")
    out = F.conv2d(out, kernel_x, groups=x.shape[1])
    out = F.pad(out, (0, 0, padding, padding), mode="reflect")
    return F.conv2d(out, kernel_y, groups=x.shape[1])


class TorchISP(nn.Module):
    MODULE_ORDER = [
        "blc", "dpc", "lsc", "raw_awb", "rawnr",
        "demosaic", "false_color", "awb", "ccm", "dg",
        "gamma", "chroma_denoise", "sharpen", "tone_mapping"
    ]

    def __init__(self, config=None):
        super().__init__()
        self.cfg = config or {}
        m = self.cfg.get("modules", {})
        isp = self.cfg.get("isp", {})
        torch_cfg = self.cfg.get("torch", {})
        bit_depth = isp.get("bit_depth", 10)
        white_level = isp.get("white_level", (1 << bit_depth) - 1)
        pattern = isp.get("bayer_pattern", "RGGB")
        self.parity_mode = bool(torch_cfg.get("parity_mode", False))

        if self.parity_mode:
            for name in ("rawnr", "false_color", "chroma_denoise", "sharpen"):
                m.setdefault(name, {})
                m[name].setdefault("enabled", False)

        self.blc = TorchBLC(m.get("blc", {}).get("black_level", 64), bit_depth)
        self.dpc = TorchDPC(m.get("dpc", {}).get("threshold", 50))
        self.lsc = TorchLSC()
        self.raw_awb = TorchRAWAWB(
            gain=m.get("raw_awb", {}).get("gain", [1.0, 1.0, 1.0]),
            pattern=pattern,
            strength=m.get("raw_awb", {}).get("strength", 1.0),
            bit_depth=bit_depth,
            white_level=white_level,
        )
        self.rawnr = TorchRAWRNR(
            h=m.get("rawnr", {}).get("h", 15),
            iso=m.get("rawnr", {}).get("iso", 100)
        )
        self.demosaic = TorchDemosaic(
            pattern=pattern,
            bit_depth=bit_depth,
            algo=m.get("demosaic", {}).get("algo", "bilinear"),
            white_level=white_level,
        )
        self.false_color = TorchFalseColor(
            strength=m.get("false_color", {}).get("strength", 1.0),
            edge_threshold=m.get("false_color", {}).get("edge_threshold", 0.05)
        )
        self.awb = TorchAWB(gain=m.get("awb", {}).get("gain", [1.0, 1.0, 1.0]))
        self.ccm = TorchCCM(m.get("ccm", {}).get("matrix", None))
        self.dg = TorchDG(gain=m.get("dg", {}).get("gain", 1.0))
        self.gamma = TorchGamma(m.get("gamma", {}).get("value", 2.2))
        self.chroma_denoise = TorchChromaDenoise(
            sigma_color=m.get("chroma_denoise", {}).get("sigma_color", 50),
            sigma_space=m.get("chroma_denoise", {}).get("sigma_space", 50)
        )
        self.sharpen = TorchSharpen(
            algo=m.get("sharpen", {}).get("algo", "usm"),
            strength=m.get("sharpen", {}).get("strength", 1.0),
            iso=m.get("sharpen", {}).get("iso", 100),
            noise_adaptive=m.get("sharpen", {}).get("noise_adaptive", True)
        )
        self.tone_mapping = TorchToneMapping(
            target_brightness=m.get("tone_mapping", {}).get("target_brightness", 0.5)
        )

        self._module_map = {
            "blc": self.blc, "dpc": self.dpc, "lsc": self.lsc,
            "raw_awb": self.raw_awb, "rawnr": self.rawnr,
            "demosaic": self.demosaic, "false_color": self.false_color,
            "awb": self.awb, "ccm": self.ccm, "dg": self.dg,
            "gamma": self.gamma, "chroma_denoise": self.chroma_denoise,
            "sharpen": self.sharpen, "tone_mapping": self.tone_mapping,
        }
        self._enabled_map = {
            name: m.get(name, {}).get("enabled", True)
            for name in self.MODULE_ORDER
        }

    def _is_module_enabled(self, name):
        return self._enabled_map.get(name, True)

    def forward(self, x, enable_modules=None, callback=None):
        for name in self.MODULE_ORDER:
            if enable_modules is not None and name not in enable_modules:
                continue
            if not self._is_module_enabled(name):
                continue
            x = self._module_map[name](x)
            if callback is not None:
                callback(name, x.detach().cpu().numpy())
        return x

    def count_flops(self, H, W):
        flops = {}
        flops["blc"] = H * W * 1
        flops["dpc"] = H * W * 5
        flops["lsc"] = H * W * 1
        flops["raw_awb"] = H * W * 2
        flops["rawnr"] = H * W * 50
        flops["demosaic"] = H * W * 20 if self.demosaic.algo == "edge_aware" else H * W * 10
        flops["false_color"] = H * W * 15
        flops["awb"] = H * W * 3
        flops["ccm"] = H * W * 9
        flops["dg"] = H * W * 3
        flops["gamma"] = H * W * 3
        flops["chroma_denoise"] = H * W * 30
        flops["sharpen"] = H * W * 27 if self.sharpen.algo == "conv" else H * W * 10
        flops["tone_mapping"] = H * W * 20
        return flops
