"""测试新增模块：3A统计、RAW降噪、HDR、MFNRC、Scale、Output."""

import numpy as np
import pytest

from isp.modules.fe.stat_3a import AEStat, WBStat, AFStat, A3AStat
from isp.modules.fe.lsc import LSC
from isp.modules.be.raw_nr import RAWNR
from isp.modules.pe.hdr import HDRFusion
from isp.modules.pe.mfnrc import MFNRC
from isp.modules.pe.scale import Scale
from isp.modules.pe.output import Output


def test_ae_stat():
    """测试 AE 统计."""
    ae = AEStat(zones=8)
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = ae(raw)
    assert "histogram" in result
    assert "zone_avg" in result
    assert result["zone_avg"].shape == (8, 8)


def test_wb_stat():
    """测试 WB 统计."""
    wb = WBStat(zones=8)
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = wb(raw, pattern="RGGB")
    assert "zone_R_avg" in result
    assert "zone_G_avg" in result
    assert "zone_B_avg" in result
    assert result["zone_R_avg"].shape == (8, 8)


def test_af_stat():
    """测试 AF 统计."""
    af = AFStat(zones=10)
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = af(raw)
    assert "sharpness" in result
    assert "global_sharpness" in result
    assert result["sharpness"].shape == (10, 10)


def test_a3a_stat():
    """测试 3A 综合统计."""
    stat = A3AStat(zones=8)
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = stat(raw, pattern="RGGB")
    assert "ae" in result
    assert "wb" in result
    assert "af" in result


def test_awb_auto():
    """测试 AWB 自动增益计算."""
    from isp.modules.be.awb import AWB

    awb = AWB(mode="auto", threshold=0.1)
    img = np.ones((100, 100, 3), dtype=np.float32) * 0.5

    wb_stat = {
        "zone_R_avg": np.ones((8, 8), dtype=np.float32) * 0.5,
        "zone_G_avg": np.ones((8, 8), dtype=np.float32) * 0.5,
        "zone_B_avg": np.ones((8, 8), dtype=np.float32) * 0.5,
        "global_R": 0.5,
        "global_G": 0.5,
        "global_B": 0.5
    }

    result = awb(img, wb_stat=wb_stat)
    assert result.shape == img.shape


def test_awb_auto_uses_wide_gain_clip():
    from isp.modules.be.awb import AWB

    awb = AWB(mode="auto", threshold=0.01, gain_clip=(0.5, 3.0))
    wb_stat = {
        "zone_R_avg": np.ones((8, 8), dtype=np.float32) * 0.25,
        "zone_G_avg": np.ones((8, 8), dtype=np.float32) * 0.5,
        "zone_B_avg": np.ones((8, 8), dtype=np.float32) * 1.0,
        "global_R": 0.25,
        "global_G": 0.5,
        "global_B": 1.0,
    }

    gain = awb.compute_gain_from_stat(wb_stat)
    assert gain[0] == pytest.approx(2.0, rel=1e-5)
    assert gain[2] == pytest.approx(0.5, rel=1e-5)


def test_lsc_resizes_low_resolution_gain_map():
    raw = np.ones((8, 8), dtype=np.uint16) * 100
    gain = np.ones((2, 2), dtype=np.float32) * 1.5
    lsc = LSC(gain_map=gain, bit_depth=10)

    result = lsc(raw)

    assert result.shape == raw.shape
    assert result.dtype == raw.dtype
    assert result.mean() == pytest.approx(150, rel=0.05)


def test_lsc_four_channel_bayer_gain():
    raw = np.ones((4, 4), dtype=np.uint16) * 100
    gain = np.ones((2, 2, 4), dtype=np.float32)
    gain[:, :, 0] = 2.0
    gain[:, :, 1] = 1.0
    gain[:, :, 2] = 1.0
    gain[:, :, 3] = 0.5
    lsc = LSC(gain_map=gain, pattern="RGGB", bit_depth=10)

    result = lsc(raw)

    assert result[0, 0] == 200
    assert result[1, 1] == 50


def test_raw_nr_nlm():
    """测试 RAW 域 NLM 降噪."""
    raw_nr = RAWNR(algo="nlm", h=10)
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = raw_nr(raw)
    assert result.shape == raw.shape
    assert result.dtype == raw.dtype


def test_raw_nr_bilateral():
    """测试 RAW 域双边滤波降噪."""
    raw_nr = RAWNR(algo="bilateral")
    raw = np.random.randint(0, 255, (100, 100), dtype=np.uint16)
    result = raw_nr(raw)
    assert result.shape == raw.shape
    assert result.dtype == raw.dtype


def test_hdr_fusion():
    """测试 HDR 融合."""
    hdr = HDRFusion(exposure_frames=3)
    # 生成 3 帧测试图像
    frames = [
        np.random.rand(100, 100, 3).astype(np.float32) * 0.3,  # 欠曝
        np.random.rand(100, 100, 3).astype(np.float32) * 0.5,  # 正常
        np.random.rand(100, 100, 3).astype(np.float32) * 0.7   # 过曝
    ]
    result = hdr(frames)
    assert result.shape == frames[0].shape
    assert 0 <= result.min() <= 1
    assert 0 <= result.max() <= 1


def test_hdr_global_weights_affect_blend():
    hdr = HDRFusion(exposure_frames=3)
    dark = np.zeros((16, 16, 3), dtype=np.float32) + 0.1
    mid = np.zeros((16, 16, 3), dtype=np.float32) + 0.5
    bright = np.zeros((16, 16, 3), dtype=np.float32) + 0.95

    result = hdr([dark, mid, bright])

    assert 0.1 < float(result.mean()) < 0.95
    assert abs(float(result.mean()) - 0.5) > 0.01


def test_mfnrc():
    """测试多帧降噪."""
    mfnrc = MFNRC(buffer_size=3)
    frame = np.random.rand(100, 100, 3).astype(np.float32)

    result = mfnrc(frame, use_temporal=True)
    assert result.shape == frame.shape

    # 测试 reset
    mfnrc.reset()
    assert len(mfnrc._frame_buffer) == 0


def test_scale():
    """测试图像缩放."""
    scale = Scale(algo="bilinear")
    img = np.random.rand(100, 100, 3).astype(np.float32)

    # 测试缩放因子
    result = scale(img, scale_factor=0.5)
    assert result.shape == (50, 50, 3)

    # 测试目标尺寸
    result = scale(img, target_size=(50, 50))
    assert result.shape == (50, 50, 3)


def test_output_yuv420():
    """测试 YUV420 输出."""
    output = Output(format="yuv420_nv12")
    rgb = np.random.rand(100, 100, 3).astype(np.float32)

    result = output(rgb)
    assert result["format"] == "yuv420_nv12"
    assert result["Y"].shape == (100, 100)
    assert result["UV"].shape == (50, 100)


def test_output_rgb888():
    """测试 RGB888 输出."""
    output = Output(format="rgb888")
    rgb = np.random.rand(100, 100, 3).astype(np.float32)

    result = output(rgb)
    assert result["format"] == "rgb888"
    assert result["rgb"].shape == (100, 100, 3)
    assert result["rgb"].dtype == np.uint8
