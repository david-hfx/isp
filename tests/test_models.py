"""功耗模型和热模型测试.

本文件测试：
- BandwidthModel: 带宽统计
- PowerModel: 功耗估算
- ThermalModel: 热响应模拟

测试覆盖：
- 带宽模型基本功能和总计
- 功耗计算和总计
- 热模型步进、收敛、DVFS、重置
"""

import numpy as np
import pytest

from src.isp.models.bandwidth import BandwidthModel
from src.isp.models.power import PowerModel
from src.isp.models.thermal import ThermalModel


def test_bandwidth_model():
    """测试带宽模型基本功能.

    验证：1080x1920, 10bit, 1 pass 应该正确计算
    公式：1080 * 1920 * 2 = 4,147,200 bytes
    """
    bw = BandwidthModel(bit_depth=10)
    result = bw.add("demosaic", 1080, 1920)
    assert result == 1080 * 1920 * 2
    assert bw.total() > 0


def test_bandwidth_model_total():
    """测试带宽模型总计功能.

    验证：多个模块带宽可以累加
    """
    bw = BandwidthModel(bit_depth=10)
    bw.add("blc", 1080, 1920)
    bw.add("demosaic", 1080, 1920)
    total = bw.total()
    assert total > 0


def test_power_model():
    """测试功耗模型计算.

    验证：功耗计算结果非负
    """
    power = PowerModel(alpha=1e-6, beta=1e-9)
    p = power.calc_power("demosaic", 1080, 1920, 1024)
    assert p >= 0


def test_power_model_total():
    """测试功耗模型总计.

    验证：多个模块功耗可以累加
    """
    power = PowerModel(alpha=1e-6, beta=1e-9)
    power.calc_power("demosaic", 1080, 1920, 1024)
    power.calc_power("denoise", 1080, 1920, 1024)
    assert power.total_power() > 0


def test_thermal_model_step():
    """测试热模型单步响应.

    验证：功耗 500mW 时，温度应上升（大于环境温度 25°C）
    """
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0)
    T = thermal.step(500.0, 1/30)
    assert T > 25.0


def test_thermal_model_convergence():
    """测试热模型收敛性.

    验证：长时间运行后，温度应趋于稳态值
    稳态温度 = 25 + 0.5 * 10 = 30°C
    """
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0)
    for _ in range(300):
        thermal.step(500.0, 1.0)
    T_final = thermal.get_temperature()
    T_expected = 25.0 + 0.5 * 10.0
    assert abs(T_final - T_expected) < 1.0


def test_thermal_dvfs():
    """测试 DVFS 温度阈值触发.

    验证：
    - 初始温度低于阈值（35°C），DVFS 为 "performance"
    - 长时间高功耗后温度超过阈值，DVFS 变为 "low_power"
    """
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0, T_threshold=35.0)
    dvfs = thermal.get_dvfs_target()
    assert dvfs == "performance"
    for _ in range(180):
        thermal.step(1500.0, 1.0)
    dvfs = thermal.get_dvfs_target()
    assert dvfs == "low_power"


def test_thermal_reset():
    """测试热模型重置.

    验证：reset() 后温度回到环境温度
    """
    thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0)
    thermal.step(500.0, 1.0)
    thermal.reset()
    assert thermal.get_temperature() == 25.0
