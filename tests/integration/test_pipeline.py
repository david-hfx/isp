"""ISP Pipeline 端到端测试.

本文件测试完整的 ISP Pipeline 数据流。
测试策略：
1. test_pipeline_basic: 测试完整流水线，验证输出形状、类型、范围正确
2. test_pipeline_enable_modules: 测试部分模块启用功能
3. test_pipeline_different_patterns: 测试不同 Bayer 模式支持
"""

import numpy as np
import pytest

from isp.pipeline import ISPipeline


def generate_test_raw(H=1080, W=1920, bit_depth=10):
    """生成测试用 Bayer RAW 图像.

    为了模拟真实相机数据，使用随机噪声加上一个基础电平值。
    使用固定 seed 确保测试可复现。
    """
    np.random.seed(42)
    max_val = (1 << bit_depth) - 1
    # 生成随机噪声：[0, max_val/4)
    raw = np.random.randint(0, max_val // 4, (H, W), dtype=np.uint16)
    # 加上基础电平值：max_val/2
    raw = raw + (max_val // 2)
    return np.clip(raw, 0, max_val).astype(np.uint16)


def generate_small_raw(H=64, W=64, bit_depth=10):
    return generate_test_raw(H, W, bit_depth)


def test_pipeline_basic():
    """测试基本流水线功能.

    验证：
    - 输出形状为 (H, W, 3)
    - 输出类型为 float32
    - 输出值在 [0, 1] 范围内
    - 无 NaN 值
    """
    config = {
        "isp": {"bit_depth": 10, "bayer_pattern": "RGGB"},
        "modules": {
            "blc": {"black_level": 64},
            "demosaic": {"algo": "bilinear"},
            "awb": {"gain": [1.0, 1.0, 1.0]},
            "sharpen": {"algo": "conv", "strength": 0.5},
            "denoise": {"raw_algo": "nlm", "yuv_algo": "temporal"},
        }
    }
    pipeline = ISPipeline(config)
    raw = generate_test_raw()
    rgb = pipeline.run(raw)
    assert rgb.shape == (1080, 1920, 3)
    assert rgb.dtype == np.float32
    assert 0 <= rgb.min() <= 1
    assert 0 <= rgb.max() <= 1
    assert not np.isnan(rgb).any()


def test_pipeline_enable_modules():
    """测试部分模块启用功能.

    验证：只启用 ["blc", "demosaic"] 时流水线仍能正常工作
    """
    pipeline = ISPipeline()
    raw = generate_test_raw()
    rgb = pipeline.run(raw, enable_modules=["blc", "demosaic"])
    assert rgb.shape == (1080, 1920, 3)


def test_pipeline_different_patterns():
    """测试不同 Bayer 模式支持.

    验证：RGGB、GRBG、GBRG、BGGR 四种模式都能正确处理
    """
    for pattern in ["RGGB", "GRBG", "GBRG", "BGGR"]:
        config = {
            "isp": {"bit_depth": 10, "bayer_pattern": pattern},
            "modules": {"demosaic": {"algo": "bilinear"}}
        }
        pipeline = ISPipeline(config)
        raw = generate_test_raw()
        rgb = pipeline.run(raw)
        assert rgb.shape == (1080, 1920, 3)


def test_pipeline_full_pe_output_and_trace():
    config = {
        "isp": {"bit_depth": 10, "white_level": 1023, "bayer_pattern": "RGGB", "fps": 30},
        "modules": {
            "rawnr": {"enabled": False},
            "scale": {"target_size": [32, 32]},
            "output": {"format": "rgb888"},
        },
        "thermal_policy": {"enabled": False},
    }
    pipeline = ISPipeline(config)
    raw = generate_small_raw()
    result = pipeline.run(raw, pe_modules=["scale", "output"])
    stats = pipeline.stats()

    assert result["format"] == "rgb888"
    assert result["rgb"].shape == (32, 32, 3)
    assert stats["module_count"] > 0
    assert stats["total_elapsed_ms"] > 0
    assert stats["total_bandwidth_bytes"] > 0
    assert stats["frame_power_mw_avg"] > 0
    assert stats["frame_energy_mj"] > 0
    assert stats["bandwidth_mb_s"] > 0
    assert stats["temperature_c"] >= 25.0
    assert any(event["name"] == "output" for event in stats["trace"])


def test_pipeline_advances_thermal_once_per_run():
    config = {
        "isp": {"bit_depth": 10, "white_level": 1023, "bayer_pattern": "RGGB", "fps": 30},
        "modules": {"rawnr": {"enabled": False}, "output": {"format": "rgb888"}},
        "thermal_policy": {"enabled": False},
    }
    pipeline = ISPipeline(config)
    raw = generate_small_raw()
    pipeline.run(raw, pe_modules=["output"])
    assert len(pipeline.thermal_model.get_history()) == 1


def test_pipeline_frame_stats_match_trace_resources():
    config = {
        "isp": {"bit_depth": 10, "white_level": 1023, "bayer_pattern": "RGGB", "fps": 30},
        "modules": {"rawnr": {"enabled": False}, "output": {"format": "rgb888"}},
        "thermal_policy": {"enabled": False},
    }
    pipeline = ISPipeline(config)
    raw = generate_small_raw()
    pipeline.run(raw, pe_modules=["output"])
    stats = pipeline.stats()

    assert stats["frame_ops"] == sum(event["ops_per_frame"] for event in stats["trace"])
    assert stats["frame_bandwidth_bytes"] == sum(event["bytes_per_frame"] for event in stats["trace"])


def test_pipeline_power_drops_when_expensive_modules_disabled():
    base_config = {
        "isp": {"bit_depth": 10, "white_level": 1023, "bayer_pattern": "RGGB", "fps": 30},
        "modules": {"rawnr": {"enabled": True, "algo": "bilateral"}, "sharpen": {"enabled": True}},
        "thermal_policy": {"enabled": False},
    }
    low_power_config = {
        "isp": base_config["isp"],
        "modules": {"rawnr": {"enabled": False}, "sharpen": {"enabled": False}},
        "thermal_policy": {"enabled": False},
    }
    raw = generate_small_raw()
    high = ISPipeline(base_config)
    low = ISPipeline(low_power_config)

    high.run(raw)
    low.run(raw)

    assert low.stats()["frame_power_mw_avg"] < high.stats()["frame_power_mw_avg"]


def test_pipeline_hdr_multiframe_output():
    config = {
        "isp": {"bit_depth": 10, "white_level": 1023, "bayer_pattern": "RGGB"},
        "modules": {
            "rawnr": {"enabled": False},
            "output": {"format": "rgb888"},
        },
        "thermal_policy": {"enabled": False},
    }
    pipeline = ISPipeline(config)
    frames = [generate_small_raw(seed_h, 64) for seed_h in (64, 64, 64)]
    result = pipeline.run(frames, pe_modules=["hdr", "output"])

    assert result["format"] == "rgb888"
    assert result["rgb"].shape == (64, 64, 3)
    assert any(event["name"] == "hdr" for event in pipeline.stats()["trace"])
    assert len(pipeline.thermal_model.get_history()) == 1


def test_pipeline_thermal_policy_skips_hot_modules():
    config = {
        "isp": {"bit_depth": 10, "white_level": 1023, "bayer_pattern": "RGGB", "fps": 30},
        "modules": {
            "rawnr": {"enabled": True, "algo": "bilateral"},
            "output": {"format": "rgb888"},
        },
        "thermal": {"T_ambient": 25.0, "Rth": 10.0, "tau": 60.0, "T_threshold": 20.0},
        "thermal_policy": {"enabled": True, "disable_modules": ["rawnr", "sharpen", "tone_mapping"]},
    }
    pipeline = ISPipeline(config)
    raw = generate_small_raw()
    pipeline.run(raw, pe_modules=["output"])

    skipped = [event for event in pipeline.stats()["trace"] if event["skipped"]]
    assert any(event["name"] == "rawnr" for event in skipped)


def test_pipeline_config_validation_rejects_bad_pattern():
    with pytest.raises(ValueError, match="Unsupported Bayer pattern"):
        ISPipeline({"isp": {"bayer_pattern": "BAD"}})
