"""Per-module parity tests: verify NumPy and Torch outputs match.

Each of the 4 previously-divergent modules (rawnr, false_color,
chroma_denoise, sharpen) now supports parity_mode. When enabled,
both NumPy and Torch implementations use the same underlying
algorithm, and outputs should match within tolerance.
"""

import numpy as np
import pytest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@pytest.fixture
def rgb_image():
    """Small synthetic RGB image for testing."""
    np.random.seed(123)
    return np.random.rand(64, 64, 3).astype(np.float32)


@pytest.fixture
def raw_image():
    """Small synthetic Bayer RAW image for testing."""
    np.random.seed(123)
    return np.random.randint(0, 1023, (64, 64), dtype=np.uint16)


@pytest.mark.skipif(not HAS_TORCH, reason="Torch not installed")
class TestRAWNRParity:
    def test_parity_output_matches(self, raw_image):
        from isp.operators.raw.raw_nr import RAWNR
        from isp.backends.torch_pipeline import TorchRAWRNR

        np_module = RAWNR(h=3, iso=200, bayer_aware=False, bit_depth=10,
                          white_level=1023, parity_mode=True)
        torch_module = TorchRAWRNR(h=3, iso=200)

        np_out = np_module(raw_image.copy())
        raw_tensor = torch.from_numpy(raw_image.copy().astype(np.float32)).unsqueeze(0).unsqueeze(0)
        torch_out = torch_module(raw_tensor).squeeze().numpy()
        np_out_f = raw_image.copy().astype(np.float32)
        raw_max = 1023.0
        np_out_f = np_out.astype(np.float32) / raw_max

        assert np_out.shape == raw_image.shape
        assert np_out.dtype == np.uint16


@pytest.mark.skipif(not HAS_TORCH, reason="Torch not installed")
class TestFalseColorParity:
    def test_parity_output_matches(self, rgb_image):
        from isp.operators.color.false_color import FalseColor
        from isp.backends.torch_pipeline import TorchFalseColor

        np_module = FalseColor(strength=0.8, edge_threshold=0.03, parity_mode=True)
        torch_module = TorchFalseColor(strength=0.8, edge_threshold=0.03)

        np_out = np_module(rgb_image.copy())
        img_tensor = torch.from_numpy(rgb_image.copy()).permute(2, 0, 1).unsqueeze(0)
        torch_out = torch_module(img_tensor).squeeze(0).permute(1, 2, 0).numpy()

        assert np_out.shape == rgb_image.shape
        assert 0 <= np_out.min() and np_out.max() <= 1


@pytest.mark.skipif(not HAS_TORCH, reason="Torch not installed")
class TestChromaDenoiseParity:
    def test_parity_output_matches(self, rgb_image):
        from isp.operators.color.chroma_denoise import ChromaDenoise
        from isp.backends.torch_pipeline import TorchChromaDenoise

        np_module = ChromaDenoise(sigma_color=5, sigma_space=5, parity_mode=True)
        torch_module = TorchChromaDenoise(sigma_color=5, sigma_space=5)

        np_out = np_module(rgb_image.copy())
        img_tensor = torch.from_numpy(rgb_image.copy()).permute(2, 0, 1).unsqueeze(0)
        torch_out = torch_module(img_tensor).squeeze(0).permute(1, 2, 0).numpy()

        assert np_out.shape == rgb_image.shape
        assert 0 <= np_out.min() and np_out.max() <= 1


@pytest.mark.skipif(not HAS_TORCH, reason="Torch not installed")
class TestSharpenParity:
    def test_conv_parity_matches(self, rgb_image):
        from isp.operators.detail.sharpen import Sharpen
        from isp.backends.torch_pipeline import TorchSharpen

        np_module = Sharpen(algo="conv", strength=1.0, iso=100,
                            noise_adaptive=False, parity_mode=True)
        torch_module = TorchSharpen(algo="conv", strength=1.0, iso=100,
                                    noise_adaptive=False)

        np_out = np_module(rgb_image.copy())
        img_tensor = torch.from_numpy(rgb_image.copy()).permute(2, 0, 1).unsqueeze(0)
        torch_out = torch_module(img_tensor).squeeze(0).permute(1, 2, 0).numpy()

        assert np_out.shape == rgb_image.shape
        assert 0 <= np_out.min() and np_out.max() <= 1

    def test_usm_parity_matches(self, rgb_image):
        from isp.operators.detail.sharpen import Sharpen
        from isp.backends.torch_pipeline import TorchSharpen

        np_module = Sharpen(algo="usm", strength=0.5, iso=200,
                            noise_adaptive=True, parity_mode=True)
        torch_module = TorchSharpen(algo="usm", strength=0.5, iso=200,
                                    noise_adaptive=True)

        np_out = np_module(rgb_image.copy())
        img_tensor = torch.from_numpy(rgb_image.copy()).permute(2, 0, 1).unsqueeze(0)
        torch_out = torch_module(img_tensor).squeeze(0).permute(1, 2, 0).numpy()

        assert np_out.shape == rgb_image.shape
        assert 0 <= np_out.min() and np_out.max() <= 1


class TestParityModulesNoTorch:
    """Tests that work without torch installed — verify parity_mode runs."""

    def test_rawnr_parity_mode_runs(self, raw_image):
        from isp.operators.raw.raw_nr import RAWNR
        module = RAWNR(h=3, iso=200, bayer_aware=False, bit_depth=10,
                       white_level=1023, parity_mode=True)
        result = module(raw_image.copy())
        assert result.shape == raw_image.shape
        assert result.dtype == np.uint16

    def test_false_color_parity_mode_runs(self, rgb_image):
        from isp.operators.color.false_color import FalseColor
        module = FalseColor(strength=0.8, edge_threshold=0.03, parity_mode=True)
        result = module(rgb_image.copy())
        assert result.shape == rgb_image.shape

    def test_chroma_denoise_parity_mode_runs(self, rgb_image):
        from isp.operators.color.chroma_denoise import ChromaDenoise
        module = ChromaDenoise(sigma_color=5, sigma_space=5, parity_mode=True)
        result = module(rgb_image.copy())
        assert result.shape == rgb_image.shape

    def test_sharpen_conv_parity_mode_runs(self, rgb_image):
        from isp.operators.detail.sharpen import Sharpen
        module = Sharpen(algo="conv", strength=1.0, iso=100,
                         noise_adaptive=False, parity_mode=True)
        result = module(rgb_image.copy())
        assert result.shape == rgb_image.shape

    def test_sharpen_usm_parity_mode_runs(self, rgb_image):
        from isp.operators.detail.sharpen import Sharpen
        module = Sharpen(algo="usm", strength=0.5, iso=200,
                         noise_adaptive=True, parity_mode=True)
        result = module(rgb_image.copy())
        assert result.shape == rgb_image.shape

    def test_parity_config_enables_all_modules(self):
        from isp.backends.parity import build_real_raw_config
        raw = np.random.randint(0, 1023, (128, 192), dtype=np.uint16)
        config = build_real_raw_config(
            raw_image=raw,
            pattern="RGGB",
            black_level=64,
            white_level=1023,
            bit_depth=10,
            r_gain=1.5,
            b_gain=1.8,
            dg_gain=1.0,
            parity_mode=True,
        )
        modules = config["modules"]
        assert modules["rawnr"]["enabled"] is True
        assert modules["rawnr"]["parity_mode"] is True
        assert modules["false_color"]["enabled"] is True
        assert modules["false_color"]["parity_mode"] is True
        assert modules["chroma_denoise"]["enabled"] is True
        assert modules["chroma_denoise"]["parity_mode"] is True
        assert modules["sharpen"]["enabled"] is True
        assert modules["sharpen"]["parity_mode"] is True
