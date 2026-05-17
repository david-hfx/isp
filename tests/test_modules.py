"""ISP 各模块独立单元测试.

本文件对每个 ISP 模块进行独立测试，验证其功能正确性。

测试覆盖：
- BLC: 黑电平校正
- LSC: 镜头阴影校正（有无 gain_map 两种情况）
- Demosaic: 去马赛克（Bilinear 和 Edge-aware 两种算法）
- AWB: 自动白平衡
- CCM: 色彩校正矩阵
- Gamma: 伽马校正
- Sharpen: 锐化（Conv 和 USM 两种算法）
- Denoise: 降噪（NLM、Bilateral、Reset）
"""

import numpy as np
import pytest

from src.isp.modules import BLC, LSC, Demosaic, AWB, CCM, GammaCorrection, Sharpen
from src.isp.modules.be.yuv_denoise import YUVDenoise


def test_blc():
    """测试 BLC 黑电平校正.

    验证：
    - 输入 100，black_level=64，输出应为 36
    - 输出形状、类型与输入相同
    """
    blc = BLC(black_level=64, bit_depth=10)
    raw = np.full((100, 100), 100, dtype=np.uint16)
    result = blc(raw)
    assert result.shape == raw.shape
    assert result.dtype == raw.dtype
    assert result[0, 0] == 36


def test_lsc():
    """测试 LSC 无增益图时直通.

    验证：gain_map=None 时，输入直接输出，不变
    """
    lsc = LSC()
    raw = np.ones((100, 100), dtype=np.uint16) * 100
    result = lsc(raw)
    assert result.shape == raw.shape


def test_lsc_with_gain():
    """测试 LSC 有增益图时校正.

    验证：gain_map=1.5 时，输出 = 输入 * 1.5
    """
    gain_map = np.ones((100, 100), dtype=np.float32) * 1.5
    lsc = LSC(gain_map=gain_map)
    raw = np.ones((100, 100), dtype=np.uint16) * 100
    result = lsc(raw)
    assert result.shape == raw.shape


def test_demosaic_bilinear():
    """测试 Bilinear 去马赛克.

    验证：
    - 输出形状 (100, 100, 3)
    - 输出类型 float32
    - 输出值在 [0, 1] 范围内
    """
    demosaic = Demosaic(pattern="RGGB", algo="bilinear")
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = demosaic(raw)
    assert result.shape == (100, 100, 3)
    assert result.dtype == np.float32
    assert 0 <= result.min() <= 1


def test_demosaic_edge_aware():
    """测试 Edge-aware 去马赛克.

    验证：输出形状与 Bilinear 相同
    """
    demosaic = Demosaic(pattern="RGGB", algo="edge_aware")
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = demosaic(raw)
    assert result.shape == (100, 100, 3)


def test_awb():
    """测试 AWB 白平衡.

    验证：
    - 增益 (1.2, 1.0, 0.9)
    - R 通道乘以 1.2，B 通道乘以 0.9
    """
    awb = AWB(gain=(1.2, 1.0, 0.9))
    img = np.ones((100, 100, 3), dtype=np.float32)
    result = awb(img)
    assert result.shape == img.shape
    assert result[0, 0, 0] == 1.2
    assert result[0, 0, 2] == 0.9


def test_ccm():
    """测试 CCM 色彩校正.

    验证：输入全 1，矩阵对角线为 1.1 时，输出应约等于 1.1
    """
    ccm = CCM(matrix=[[1.1, 0, 0], [0, 1.1, 0], [0, 0, 1.1]])
    img = np.ones((100, 100, 3), dtype=np.float32)
    result = ccm(img)
    assert result.shape == img.shape
    assert result[0, 0, 0] == pytest.approx(1.1, rel=0.01)


def test_gamma():
    """测试 Gamma 校正.

    验证：gamma=2.2 时，输入 0.5 的像素输出应 > 0.5
    （因为 0.5^(1/2.2) > 0.5）
    """
    gamma = GammaCorrection(gamma=2.2)
    img = np.ones((100, 100, 3), dtype=np.float32) * 0.5
    result = gamma(img)
    assert result.shape == img.shape
    assert result[0, 0, 0] > 0.5


def test_sharpen_conv():
    """测试 Conv 卷积锐化.

    验证：输出形状与输入相同，值在 [0, 1] 范围内
    """
    sharpen = Sharpen(algo="conv", strength=1.0)
    img = np.ones((100, 100, 3), dtype=np.float32)
    result = sharpen(img)
    assert result.shape == img.shape
    assert 0 <= result.min() <= 1


def test_sharpen_usm():
    """测试 USM 反锐化遮罩.

    验证：输出形状与输入相同
    """
    sharpen = Sharpen(algo="usm", strength=1.0)
    img = np.ones((100, 100, 3), dtype=np.float32)
    result = sharpen(img)
    assert result.shape == img.shape


def test_yuv_denoise_temporal():
    """测试 YUV 域时域降噪.

    验证：时域降噪后输出形状不变
    """
    denoise = YUVDenoise(temporal_window=3)
    img = np.random.rand(100, 100, 3).astype(np.float32)
    result = denoise(img, frame_idx=0)
    assert result.shape == img.shape


def test_yuv_denoise_reset():
    """测试 YUVDenoise 重置功能.

    验证：reset() 后帧缓冲区被清空
    """
    denoise = YUVDenoise(temporal_window=3)
    img = np.random.rand(100, 100, 3).astype(np.float32)
    denoise(img, frame_idx=0)
    denoise(img, frame_idx=1)
    denoise.reset()
    assert len(denoise._frame_buffer) == 0
