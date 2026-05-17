"""Multi-scene simulation profile."""

import sys
sys.path.insert(0, '/Users/xuhongfei/Code/isp')

import numpy as np

from src.isp.models.bandwidth import BandwidthModel
from src.isp.models.power import PowerModel
from src.isp.models.thermal import ThermalModel


SCENE_PROFILES = {
    "preview": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 100,
        "hotspot": ["demosaic"],
        "expected_power_mw": 200,
    },
    "night": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 3200,
        "hotspot": ["denoise"],
        "expected_power_mw": 500,
    },
    "hdr": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 1600,
        "hotspot": ["tone_mapping", "multi_frame"],
        "expected_power_mw": 400,
    },
    "video": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 800,
        "hotspot": ["temporal_nr"],
        "expected_power_mw": 350,
    },
}


def profile_scene(scene_name):
    """Profile a scene and return stats."""
    profile = SCENE_PROFILES.get(scene_name)
    if profile is None:
        raise ValueError(f"Unknown scene: {scene_name}")

    H, W = profile["resolution"]
    fps = profile["fps"]
    power_mw = profile["expected_power_mw"]

    bw_model = BandwidthModel(bit_depth=10)
    power_model = PowerModel(alpha=1e-6, beta=1e-9)
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0)

    total_bw = 0
    for module in ["blc", "lsc", "demosaic", "denoise", "awb", "ccm", "gamma", "sharpen"]:
        bw = bw_model.add(module, H, W)
        total_bw += bw
        power_model.calc_power(module, H, W, bw)

    total_power = power_model.total_power()
    frame_time = 1.0 / fps

    for _ in range(30):
        thermal.step(total_power, frame_time)

    result = {
        "scene": scene_name,
        "resolution": f"{W}x{H}",
        "fps": fps,
        "iso": profile["iso"],
        "bandwidth_kb": total_bw / 1024,
        "power_mw": total_power,
        "temperature_c": thermal.get_temperature(),
        "dvfs": thermal.get_dvfs_target(),
    }
    return result


def main():
    print("=== Scene Profile Simulation ===\n")

    print(f"{'Scene':<10} {'Res':<10} {'FPS':<5} {'ISO':<6} {'BW(KB)':<10} {'Power(mW)':<12} {'Temp(°C)':<10} {'DVFS':<10}")
    print("-" * 85)

    for scene_name in SCENE_PROFILES.keys():
        result = profile_scene(scene_name)
        print(f"{result['scene']:<10} {result['resolution']:<10} {result['fps']:<5} "
              f"{result['iso']:<6} {result['bandwidth_kb']:<10.1f} {result['power_mw']:<12.2f} "
              f"{result['temperature_c']:<10.2f} {result['dvfs']:<10}")


if __name__ == "__main__":
    main()
