"""ISP Pipeline 端到端测试.

本文件测试完整的 ISP Pipeline 数据流。
测试策略：
1. test_pipeline_basic: 测试完整流水线，验证输出形状、类型、范围正确
2. test_pipeline_enable_modules: 测试部分模块启用功能
3. test_pipeline_different_patterns: 测试不同 Bayer 模式支持
"""

import numpy as np
import pytest

from src.isp.pipeline import ISPipeline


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
