"""Shared parity configuration for NumPy and Torch pipelines."""

import numpy as np


CCM_D65 = [
    [1.20, -0.05, -0.05],
    [-0.03, 1.10, -0.05],
    [-0.03, -0.10, 1.15],
]


def build_real_raw_config(raw_image, pattern, black_level, white_level, bit_depth,
                          r_gain, b_gain, dg_gain, pixel_aspect=1.0, ccm=None,
                          parity_mode=True):
    sharpen_enabled = not (pixel_aspect is not None and abs(pixel_aspect - 1.0) > 0.01)

    return {
        "isp": {
            "bit_depth": bit_depth,
            "white_level": white_level,
            "bayer_pattern": pattern,
            "resolution": list(raw_image.shape[::-1]),
            "fps": 30,
        },
        "torch": {
            "parity_mode": parity_mode,
        },
        "modules": {
            "blc": {"black_level": black_level, "enabled": True},
            "dpc": {"threshold": max(50, int((white_level - black_level) * 0.05)), "enabled": True},
            "lsc": {"enabled": True},
            "raw_awb": {"gain": [1.0, 1.0, 1.0], "mode": "fixed", "strength": 1.0, "enabled": True},
            "rawnr": {
                "algo": "nlm", "h": 3, "iso": 200, "bayer_aware": False,
                "pattern": pattern, "enabled": True, "parity_mode": parity_mode,
            },
            "demosaic": {"algo": "edge_aware", "enabled": True},
            "false_color": {
                "strength": 0.8, "edge_threshold": 0.03,
                "enabled": True, "parity_mode": parity_mode,
            },
            "awb": {"gain": [r_gain, 1.0, b_gain], "enabled": True},
            "ccm": {"matrix": ccm if ccm is not None else CCM_D65, "enabled": True},
            "dg": {"gain": dg_gain, "mode": "fixed", "enabled": True},
            "gamma": {"value": 2.2, "enabled": True},
            "chroma_denoise": {
                "d": 7, "sigma_color": 5, "sigma_space": 5,
                "enabled": True, "parity_mode": parity_mode,
            },
            "sharpen": {
                "algo": "usm", "strength": 0.5, "iso": 200,
                "noise_adaptive": True, "enabled": True,
                "parity_mode": parity_mode,
            } if sharpen_enabled else {
                "algo": "usm", "strength": 0.5, "iso": 200,
                "noise_adaptive": True, "enabled": False,
                "parity_mode": parity_mode,
            },
            "tone_mapping": {"algo": "global", "target_brightness": 0.45, "enabled": True},
        },
    }


def identity_ccm():
    return np.eye(3, dtype=np.float32)
