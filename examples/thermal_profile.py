"""Thermal profile example - simulates temperature over time.

学习目标：
- 看到不同场景的平均功耗如何推动温度上升。
- 看到温度超过阈值后，DVFS/thermal policy 为什么有意义。
- 理解“降热”不是只有一个开关，而是一组画质、性能和温度的取舍。
"""

import numpy as np
try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

from isp.models.thermal import ThermalModel
from isp.models.power import PowerModel
from isp.models.bandwidth import BandwidthModel


SCENES = {
    "Preview": {
        "base_power_mw": 100,
        "modules": ["blc", "lsc", "demosaic", "awb", "ccm", "gamma", "scale"],
        "why_hot": "预览追求实时，demosaic 和 scale 持续运行。",
        "mitigation": "降低预览分辨率或 FPS，使用 fast demosaic/scale。",
    },
    "Night": {
        "base_power_mw": 500,
        "modules": ["blc", "lsc", "rawnr", "demosaic", "awb", "ccm", "gamma", "mfnrc", "sharpen"],
        "why_hot": "夜景 ISO 高，RAWNR/MFNRC 会显著增加计算和内存访问。",
        "mitigation": "高温时优先降低 RAWNR/MFNRC 强度，再降低 sharpen。",
    },
    "HDR": {
        "base_power_mw": 400,
        "modules": ["blc", "lsc", "demosaic", "hdr", "tone_mapping", "output"],
        "why_hot": "HDR 需要处理多帧并融合，带宽和缓存压力更高。",
        "mitigation": "减少融合帧数，降低 tone mapping 或切换 preview HDR。",
    },
    "Video": {
        "base_power_mw": 350,
        "modules": ["blc", "lsc", "demosaic", "yuv_denoise", "scale", "output"],
        "why_hot": "视频是持续负载，温度会累积而不是只看单帧峰值。",
        "mitigation": "降低 FPS/分辨率，关闭时域降噪或降低码流前处理。",
    },
}


def simulate_scene(scene_name, duration, dt=1/30):
    """Simulate thermal response for a scene.

    这里仍然是教学模型：功耗来自模块 ops/bytes 的估算，不代表某颗真实芯片。
    它的价值是帮助观察“模块越重 -> 平均功耗越高 -> 温度越容易爬升”。
    """
    scene = SCENES[scene_name]
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0, T_high=45.0, T_low=43.0)
    power_model = PowerModel(energy_per_op_nj=0.02, energy_per_byte_nj=0.01, static_power_mw=50.0)
    bandwidth_model = BandwidthModel(bit_depth=10)

    H, W = 1080, 1920
    fps = 30
    frames = int(duration * fps)

    power_stats = []
    temp_stats = []
    dvfs_stats = []

    for frame in range(frames):
        power = scene["base_power_mw"]
        for module in scene["modules"]:
            bw = bandwidth_model.add(module, H, W)
            ops = power_model.calc_ops(module, H, W)
            estimate = power_model.estimate(module, ops, bw, fps=fps)
            power += estimate.avg_power_mw

        T = thermal.step(power, dt)
        dvfs = thermal.get_dvfs_target()

        power_stats.append(power)
        temp_stats.append(T)
        dvfs_stats.append(dvfs)

    return power_stats, temp_stats, dvfs_stats


def main():
    print("=== Thermal Profile Demo ===")
    print("This demo compares scene heat trends and possible mitigation actions.\n")

    duration = 10.0
    dt = 1 / 30

    if plt is not None:
        plt.figure(figsize=(12, 6))

    for scene_name, scene in SCENES.items():
        power_stats, temp_stats, dvfs_stats = simulate_scene(scene_name, duration)
        time_axis = np.arange(len(temp_stats)) * dt
        avg_power = float(np.mean(power_stats))
        print(f"{scene_name}: avg_power={avg_power:.1f}mW, final_temp={temp_stats[-1]:.2f}C, dvfs={dvfs_stats[-1]}")
        print(f"  Heat source: {scene['why_hot']}")
        print(f"  Mitigation:  {scene['mitigation']}")
        if plt is not None:
            plt.plot(time_axis, temp_stats, label=f"{scene_name} ({avg_power:.0f}mW)")

    if plt is None:
        print("\nmatplotlib is not installed; skipped curve image generation.")
    else:
        plt.axhline(y=45.0, color='r', linestyle='--', label='Thermal threshold')
        plt.xlabel("Time (s)")
        plt.ylabel("Temperature (°C)")
        plt.title("Thermal Profile - 10s simulation")
        plt.legend()
        plt.grid(True)
        plt.savefig("outputs/thermal_profile.png", dpi=150)
        print("\nSaved to outputs/thermal_profile.png")


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    main()
