"""Lightweight ISP pipeline benchmark.

This is intended as a manual performance smoke test, not a strict CI gate.
"""

import argparse
import statistics
import time

import numpy as np

from isp.pipeline import ISPipeline
from isp.utils.metrics import ImageMetrics


SCENES = {
    "preview": {"pe_modules": ["scale", "output"], "rawnr": False, "mfnrc": False},
    "night": {"pe_modules": ["mfnrc", "output"], "rawnr": True, "mfnrc": True},
    "hdr": {"pe_modules": ["hdr", "output"], "rawnr": False, "mfnrc": False, "frames": 3},
    "video": {"pe_modules": ["yuv_denoise", "scale", "output"], "rawnr": False, "mfnrc": False},
}

RESOLUTIONS = {
    "720p": (720, 1280),
    "1080p": (1080, 1920),
    "4k": (2160, 3840),
}


def make_raw(height, width, bit_depth, seed):
    rng = np.random.default_rng(seed)
    max_val = (1 << bit_depth) - 1
    base = max_val // 3
    noise = rng.normal(0, max_val * 0.03, size=(height, width))
    gradient = np.linspace(0, max_val // 3, width, dtype=np.float32)[None, :]
    raw = base + gradient + noise
    return np.clip(raw, 0, max_val).astype(np.uint16)


def make_config(height, width, scene, bit_depth=10):
    scene_cfg = SCENES[scene]
    return {
        "isp": {
            "resolution": [width, height],
            "fps": 30,
            "bit_depth": bit_depth,
            "white_level": (1 << bit_depth) - 1,
            "bayer_pattern": "RGGB",
        },
        "modules": {
            "rawnr": {"enabled": scene_cfg["rawnr"], "algo": "nlm", "preset": "fast", "h": 8},
            "demosaic": {"algo": "bilinear"},
            "chroma_denoise": {"d": 5, "sigma_color": 12, "sigma_space": 12},
            "mfnrc": {"spatial_strength": 5},
            "scale": {"target_size": [height // 2, width // 2]},
            "output": {"format": "rgb888"},
        },
        "thermal_policy": {"enabled": False},
    }


def run_case(scene, resolution, iterations):
    height, width = RESOLUTIONS[resolution]
    config = make_config(height, width, scene)
    pipeline = ISPipeline(config)
    scene_cfg = SCENES[scene]
    timings = []

    for i in range(iterations):
        if scene_cfg.get("frames", 1) > 1:
            raw = [make_raw(height, width, 10, i * 11 + j) for j in range(scene_cfg["frames"])]
        else:
            raw = make_raw(height, width, 10, i)
        start = time.perf_counter()
        out = pipeline.run(raw, pe_modules=scene_cfg["pe_modules"], use_3a=False)
        timings.append((time.perf_counter() - start) * 1000.0)

    last_rgb = out["rgb"].astype(np.float32) / 255.0 if isinstance(out, dict) and "rgb" in out else out
    metrics = ImageMetrics.evaluate(last_rgb) if hasattr(last_rgb, "shape") and last_rgb.ndim == 3 else {}
    return {
        "scene": scene,
        "resolution": resolution,
        "p50_ms": statistics.median(timings),
        "p95_ms": sorted(timings)[max(0, int(len(timings) * 0.95) - 1)],
        "fps": 1000.0 / statistics.median(timings),
        "temperature_c": pipeline.stats()["temperature_c"],
        "dvfs": pipeline.stats()["dvfs"],
        "brightness": metrics.get("mean_brightness"),
        "noise": metrics.get("noise_level"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=SCENES.keys(), default="preview")
    parser.add_argument("--resolution", choices=RESOLUTIONS.keys(), default="720p")
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    result = run_case(args.scene, args.resolution, args.iterations)
    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
