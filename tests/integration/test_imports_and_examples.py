import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]


def run_example(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )


def test_public_compat_import_paths():
    from isp.pipeline import ISPipeline, TraceEvent
    from isp.pipeline_torch import TorchISP
    from isp.modules import BLC, RAWNR, Demosaic, AWB, CCM, GammaCorrection, Sharpen
    from isp.modules.fe import LSC, AEStat, WBStat, AFStat, A3AStat
    from isp.modules.be.yuv_denoise import YUVDenoise
    from isp.modules.pe import HDRFusion, MFNRC, Scale, Output

    assert ISPipeline.__name__ == "ISPipeline"
    assert TraceEvent.__name__ == "TraceEvent"
    assert TorchISP.__name__ == "TorchISP"
    assert all(cls is not None for cls in [
        BLC, RAWNR, Demosaic, AWB, CCM, GammaCorrection, Sharpen,
        LSC, AEStat, WBStat, AFStat, A3AStat, YUVDenoise,
        HDRFusion, MFNRC, Scale, Output,
    ])


def test_canonical_import_paths():
    from isp.core.pipeline import ISPipeline
    from isp.core.trace import TraceEvent
    from isp.backends.torch_pipeline import TorchISP
    from isp.backends.parity import build_real_raw_config
    from isp.io.raw_loader import RawMetadata
    from isp.models import ResourceEstimate
    from isp.operators.raw import BLC, RAWNR, Demosaic
    from isp.operators.stats import A3AStat
    from isp.operators.color import AWB, CCM, GammaCorrection, ToneMapping
    from isp.operators.detail import Sharpen
    from isp.operators.post import HDRFusion, MFNRC, Scale, Output, YUVDenoise

    assert ISPipeline.__name__ == "ISPipeline"
    assert TraceEvent.__name__ == "TraceEvent"
    assert TorchISP.__name__ == "TorchISP"
    assert build_real_raw_config is not None
    assert RawMetadata.__name__ == "RawMetadata"
    assert ResourceEstimate.__name__ == "ResourceEstimate"
    assert all(cls is not None for cls in [
        BLC, RAWNR, Demosaic, A3AStat, AWB, CCM, GammaCorrection, ToneMapping,
        Sharpen, HDRFusion, MFNRC, Scale, Output, YUVDenoise,
    ])


def test_default_config_uses_numeric_power_coefficients():
    with open(ROOT / "configs" / "default.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    assert isinstance(cfg["power"]["alpha"], float)
    assert isinstance(cfg["power"]["beta"], float)


def test_basic_pipeline_example_smoke():
    result = run_example("examples/basic_pipeline.py", "--height", "32", "--width", "32")
    assert "Pipeline test PASSED" in result.stdout


def test_basic_pipeline_show_trace_smoke():
    result = run_example("examples/basic_pipeline.py", "--height", "32", "--width", "32", "--show-trace")
    assert "Module Trace" in result.stdout
    assert "Frame Resource Summary" in result.stdout


def test_benchmark_pipeline_example_smoke():
    result = run_example("examples/benchmark_pipeline.py", "--scene", "preview", "--resolution", "720p", "--iterations", "1")
    assert "scene: preview" in result.stdout
    assert "p50_ms:" in result.stdout


def test_thermal_profile_example_smoke():
    result = run_example("examples/thermal_profile.py")
    assert "Thermal Profile Demo" in result.stdout
    assert "Mitigation:" in result.stdout


def test_scene_simulation_example_smoke():
    result = run_example("examples/scene_simulation.py")
    assert "Thermal Mitigation Cheatsheet" in result.stdout
    assert "night" in result.stdout


def test_compare_metrics_example_smoke(tmp_path):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    base = "sample"
    img = np.full((16, 16, 3), 128, dtype=np.uint8)
    for label in ("numpy", "torch", "reference"):
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{base}_{label}.png"), bgr)

    input_path = tmp_path / f"{base}.dng"
    input_path.write_bytes(b"placeholder")

    result = run_example(
        "examples/compare_metrics.py",
        "--input", str(input_path),
        "--output-dir", str(output_dir),
    )
    assert "ISP Pipeline Comparison Report" in result.stdout
    assert "numpy vs torch" in result.stdout
