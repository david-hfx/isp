import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from examples.compare_metrics import compare_stage_images
from examples.real_raw import save_image
from isp.backends.parity import build_real_raw_config


def test_real_raw_config_builder_aligns_numpy_and_torch_parity():
    raw = np.ones((8, 8), dtype=np.uint16) * 128
    config = build_real_raw_config(
        raw, "RGGB", 64, 1023, 10, 1.2, 0.9, 1.1,
        pixel_aspect=1.0, ccm=np.eye(3, dtype=np.float32), parity_mode=True,
    )

    assert config["isp"]["white_level"] == 1023
    assert config["torch"]["parity_mode"] is True
    assert config["modules"]["rawnr"]["enabled"] is True
    assert config["modules"]["rawnr"]["parity_mode"] is True
    assert config["modules"]["false_color"]["enabled"] is True
    assert config["modules"]["false_color"]["parity_mode"] is True
    assert config["modules"]["chroma_denoise"]["enabled"] is True
    assert config["modules"]["chroma_denoise"]["parity_mode"] is True
    assert config["modules"]["sharpen"]["enabled"] is True
    assert config["modules"]["sharpen"]["parity_mode"] is True


def test_compare_stage_images_finds_first_stage_metrics(tmp_path):
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    base = "sample"

    img_a = np.ones((16, 16, 3), dtype=np.float32) * 0.5
    img_b = np.ones((16, 16, 3), dtype=np.float32) * 0.51
    save_image(img_a, str(stage_dir / f"{base}_numpy_demosaic.png"))
    save_image(img_b, str(stage_dir / f"{base}_torch_demosaic.png"))

    rows = compare_stage_images(str(stage_dir), base, str(output_dir), psnr_threshold=60.0)

    assert len(rows) == 1
    assert rows[0]["stage"] == "demosaic"
    assert rows[0]["failed"] is True
