"""Multi-scene simulation profile.

这个脚本用一张表对比 preview/night/hdr/video 四类场景。
它不是画质算法 benchmark，而是帮助初学者理解：
- 哪些场景会热；
- 热来自哪些模块；
- 热起来后可以牺牲什么来换温度。
"""

import numpy as np

from isp.models.bandwidth import BandwidthModel
from isp.models.catalog import get_module_cost
from isp.models.power import PowerModel
from isp.models.thermal import ThermalModel


SCENE_PROFILES = {
    "preview": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 100,
        "hotspot": ["demosaic"],
        "modules": ["blc", "lsc", "demosaic", "awb", "ccm", "gamma", "scale", "output"],
        "expected_power_mw": 200,
        "mitigation": "降低预览分辨率/FPS，使用 fast demosaic。",
    },
    "night": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 3200,
        "hotspot": ["rawnr", "mfnrc"],
        "modules": ["blc", "lsc", "rawnr", "demosaic", "awb", "ccm", "gamma", "mfnrc", "sharpen", "output"],
        "expected_power_mw": 500,
        "mitigation": "降低 RAWNR/MFNRC 强度，必要时关闭 sharpen。",
    },
    "hdr": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 1600,
        "hotspot": ["tone_mapping", "multi_frame"],
        "modules": ["blc", "lsc", "demosaic", "hdr", "tone_mapping", "output"],
        "expected_power_mw": 400,
        "mitigation": "减少 HDR 帧数，降低 tone mapping 或只在拍照瞬间启用。",
    },
    "video": {
        "resolution": (1920, 1080),
        "fps": 30,
        "iso": 800,
        "hotspot": ["temporal_nr"],
        "modules": ["blc", "lsc", "demosaic", "yuv_denoise", "scale", "output"],
        "expected_power_mw": 350,
        "mitigation": "降低 FPS/分辨率，关闭时域降噪或降低输出格式成本。",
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
    power_model = PowerModel(energy_per_op_nj=0.02, energy_per_byte_nj=0.01, static_power_mw=50.0)
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0)

    total_bw = 0
    total_ops = 0
    for module in profile["modules"]:
        cost = get_module_cost(module)
        bw = bw_model.add(module, H, W, passes=cost.passes)
        total_bw += bw
        total_ops += H * W * cost.ops_per_pixel

    resource = power_model.estimate_frame(total_ops, total_bw, fps=fps)
    total_power = profile["expected_power_mw"] + resource.avg_power_mw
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
        "hotspot": ",".join(profile["hotspot"]),
        "mitigation": profile["mitigation"],
    }
    return result


def main():
    print("=== Scene Profile Simulation ===\n")

    print(f"{'Scene':<10} {'Res':<10} {'FPS':<5} {'ISO':<6} {'BW(KB)':<10} {'Power(mW)':<12} {'Temp(C)':<10} {'DVFS':<10} {'Hotspot':<22}")
    print("-" * 112)

    results = []
    for scene_name in SCENE_PROFILES.keys():
        result = profile_scene(scene_name)
        results.append(result)
        print(f"{result['scene']:<10} {result['resolution']:<10} {result['fps']:<5} "
              f"{result['iso']:<6} {result['bandwidth_kb']:<10.1f} {result['power_mw']:<12.2f} "
              f"{result['temperature_c']:<10.2f} {result['dvfs']:<10} {result['hotspot']:<22}")

    print("\n=== Thermal Mitigation Cheatsheet ===")
    for result in results:
        print(f"- {result['scene']}: {result['mitigation']}")


if __name__ == "__main__":
    main()
