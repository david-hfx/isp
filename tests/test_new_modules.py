"""测试新增模块：3A统计、RAW降噪、HDR、MFNRC、Scale、Output."""

import numpy as np
import pytest

from src.isp.modules.fe.stat_3a import AEStat, WBStat, AFStat, A3AStat
from src.isp.modules.be.raw_nr import RAWNR
from src.isp.modules.pe.hdr import HDRFusion
from src.isp.modules.pe.mfnrc import MFNRC
from src.isp.modules.pe.scale import Scale
from src.isp.modules.pe.output import Output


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
    from src.isp.modules.be.awb import AWB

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