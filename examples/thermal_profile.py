"""Thermal profile example - simulates temperature over time."""

import sys
sys.path.insert(0, '/Users/xuhongfei/Code/isp')

import numpy as np
import matplotlib.pyplot as plt

from src.isp.models.thermal import ThermalModel
from src.isp.models.power import PowerModel
from src.isp.models.bandwidth import BandwidthModel


def simulate_scene(scene_name, duration, power_mw, dt=1/30):
    """Simulate thermal response for a scene."""
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0, T_threshold=45.0)
    power_model = PowerModel(alpha=1e-6, beta=1e-9)
    bandwidth_model = BandwidthModel(bit_depth=10)

    H, W = 1080, 1920
    fps = 30
    frames = int(duration * fps)

    power_stats = []
    temp_stats = []
    dvfs_stats = []

    for frame in range(frames):
        power = power_mw
        for module in ["blc", "lsc", "demosaic", "denoise", "awb", "ccm", "gamma", "sharpen"]:
            bw = bandwidth_model.add(module, H, W)
            p = power_model.calc_power(module, H, W, bw)
            power += p

        T = thermal.step(power, dt)
        dvfs = thermal.get_dvfs_target()

        power_stats.append(power)
        temp_stats.append(T)
        dvfs_stats.append(dvfs)

    return power_stats, temp_stats, dvfs_stats


def main():
    print("=== Thermal Profile Demo ===")

    scenes = {
        "Preview": 100,
        "Night": 500,
        "HDR": 400,
        "Video": 350,
    }

    duration = 10.0
    dt = 1 / 30

    plt.figure(figsize=(12, 6))

    for scene_name, power_mw in scenes.items():
        _, temp_stats, _ = simulate_scene(scene_name, duration, power_mw)
        time_axis = np.arange(len(temp_stats)) * dt
        plt.plot(time_axis, temp_stats, label=f"{scene_name} ({power_mw}mW)")

    plt.axhline(y=45.0, color='r', linestyle='--', label='Thermal threshold')
    plt.xlabel("Time (s)")
    plt.ylabel("Temperature (°C)")
    plt.title("Thermal Profile - 10s simulation")
    plt.legend()
    plt.grid(True)
    plt.savefig("outputs/thermal_profile.png", dpi=150)
    print("Saved to outputs/thermal_profile.png")


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    main()
