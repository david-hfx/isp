"""PyTorch-based ISP Pipeline for FLOPs counting and GPU acceleration."""

import torch
import torch.nn as nn
import numpy as np


class TorchBLC(nn.Module):
    def __init__(self, black_level=64):
        super().__init__()
        self.black_level = black_level

    def forward(self, x):
        return x - self.black_level


class TorchCCM(nn.Module):
    def __init__(self, matrix=None):
        super().__init__()
        if matrix is None:
            matrix = np.eye(3, dtype=np.float32)
        self.register_buffer("matrix", torch.from_numpy(matrix))

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, 3)
        result = torch.matmul(x_flat, self.matrix.t())
        return result.reshape(B, H, W, C).permute(0, 3, 1, 2)


class TorchGamma(nn.Module):
    def __init__(self, gamma=2.2):
        super().__init__()
        self.gamma = gamma

    def forward(self, x):
        return torch.pow(torch.clamp(x, 0, 1), 1.0 / self.gamma)


class TorchSharpen(nn.Module):
    def __init__(self, algo="usm", strength=1.0):
        super().__init__()
        self.algo = algo
        self.strength = strength
        kernel = torch.tensor([[-1., -1., -1.],
                               [-1.,  9., -1.],
                               [-1., -1., -1.]], dtype=torch.float32) * strength
        self.register_buffer("kernel", kernel.unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        if self.algo == "conv":
            return torch.nn.functional.conv2d(x, self.kernel, padding=1, groups=3)
        elif self.algo == "usm":
            blurred = torch.nn.functional.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            return torch.clamp(x + self.strength * (x - blurred), 0, 1)
        return x


class TorchISP(nn.Module):
    """PyTorch ISP pipeline with FLOPs tracking."""

    def __init__(self, config=None):
        super().__init__()
        self.cfg = config or {}
        m = self.cfg.get("modules", {})

        self.blc = TorchBLC(m.get("blc", {}).get("black_level", 64))
        self.ccm = TorchCCM(m.get("ccm", {}).get("matrix", None))
        self.gamma = TorchGamma(m.get("gamma", {}).get("value", 2.2))
        self.sharpen = TorchSharpen(
            algo=m.get("sharpen", {}).get("algo", "usm"),
            strength=m.get("sharpen", {}).get("strength", 1.0)
        )

    def forward(self, x):
        x = self.blc(x)
        x = self.ccm(x)
        x = self.gamma(x)
        x = self.sharpen(x)
        return x

    def count_flops(self, H, W):
        """Estimate FLOPs for given resolution."""
        flops = {}
        flops["blc"] = H * W * 1
        flops["ccm"] = H * W * 9
        flops["gamma"] = H * W * 3
        flops["sharpen"] = H * W * 27 if self.sharpen.algo == "conv" else H * W * 10
        return flops
