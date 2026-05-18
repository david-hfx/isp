import pytest

torch = pytest.importorskip("torch")

from isp.pipeline_torch import (
    TorchBLC, TorchDPC, TorchLSC, TorchRAWAWB, TorchRAWRNR,
    TorchDemosaic, TorchFalseColor, TorchAWB, TorchCCM, TorchDG,
    TorchGamma, TorchChromaDenoise, TorchSharpen, TorchToneMapping,
    TorchISP,
)


def _raw_tensor(H=100, W=100, bit_depth=10):
    max_val = (1 << bit_depth) - 1
    return torch.randint(0, max_val, (1, 1, H, W), dtype=torch.float32)


def _rgb_tensor(H=100, W=100):
    return torch.rand(1, 3, H, W, dtype=torch.float32)


class TestTorchBLC:
    def test_basic(self):
        blc = TorchBLC(black_level=64, bit_depth=10)
        x = torch.full((1, 1, 10, 10), 100.0)
        y = blc(x)
        assert y.shape == x.shape
        assert torch.all(y == 36.0)

    def test_clip_zero(self):
        blc = TorchBLC(black_level=64, bit_depth=10)
        x = torch.full((1, 1, 10, 10), 30.0)
        y = blc(x)
        assert torch.all(y == 0.0)

    def test_clip_max(self):
        blc = TorchBLC(black_level=64, bit_depth=10)
        x = torch.full((1, 1, 10, 10), 2000.0)
        y = blc(x)
        assert torch.all(y == 1023.0)


class TestTorchDPC:
    def test_normal_pixels_unchanged(self):
        dpc = TorchDPC(threshold=50)
        x = torch.full((1, 1, 10, 10), 500.0)
        y = dpc(x)
        assert torch.all(y == 500.0)

    def test_dead_pixel_corrected(self):
        dpc = TorchDPC(threshold=50)
        x = torch.full((1, 1, 10, 10), 500.0)
        x[0, 0, 5, 5] = 0.0
        y = dpc(x)
        assert y[0, 0, 5, 5] != 0.0

    def test_shape_preserved(self):
        dpc = TorchDPC(threshold=50)
        x = _raw_tensor(100, 100)
        y = dpc(x)
        assert y.shape == x.shape


class TestTorchLSC:
    def test_passthrough(self):
        lsc = TorchLSC()
        x = _raw_tensor(10, 10)
        y = lsc(x)
        assert torch.equal(x, y)


class TestTorchRAWAWB:
    def test_gain_applied(self):
        awb = TorchRAWAWB(gain=(2.0, 1.0, 0.5), pattern="RGGB")
        x = torch.ones(1, 1, 10, 10)
        y = awb(x)
        assert y.shape == x.shape
        assert torch.isclose(y[0, 0, 0, 0], torch.tensor(2.0))
        assert torch.isclose(y[0, 0, 0, 1], torch.tensor(1.0))
        assert torch.isclose(y[0, 0, 1, 0], torch.tensor(1.0))
        assert torch.isclose(y[0, 0, 1, 1], torch.tensor(0.5))

    def test_all_patterns(self):
        for pattern in ["RGGB", "GRBG", "GBRG", "BGGR"]:
            awb = TorchRAWAWB(gain=(1.5, 1.0, 0.8), pattern=pattern)
            x = torch.ones(1, 1, 10, 10)
            y = awb(x)
            assert y.shape == x.shape


class TestTorchRAWRNR:
    def test_shape_preserved(self):
        rawnr = TorchRAWRNR(h=10, iso=100)
        x = _raw_tensor(100, 100)
        y = rawnr(x)
        assert y.shape == x.shape

    def test_iso_effect(self):
        rawnr_low = TorchRAWRNR(h=10, iso=100)
        rawnr_high = TorchRAWRNR(h=10, iso=3200)
        x = _raw_tensor(100, 100)
        y_low = rawnr_low(x)
        y_high = rawnr_high(x)
        diff_low = (x - y_low).abs().mean()
        diff_high = (x - y_high).abs().mean()
        assert diff_high > diff_low


class TestTorchDemosaic:
    def test_output_shape(self):
        dm = TorchDemosaic(pattern="RGGB", bit_depth=10)
        x = _raw_tensor(100, 100)
        y = dm(x)
        assert y.shape == (1, 3, 100, 100)

    def test_output_range(self):
        dm = TorchDemosaic(pattern="RGGB", bit_depth=10)
        x = _raw_tensor(100, 100)
        y = dm(x)
        assert y.min() >= 0.0
        assert y.max() <= 1.0

    def test_all_patterns(self):
        for pattern in ["RGGB", "GRBG", "GBRG", "BGGR"]:
            dm = TorchDemosaic(pattern=pattern, bit_depth=10)
            x = _raw_tensor(100, 100)
            y = dm(x)
            assert y.shape == (1, 3, 100, 100)

    def test_no_nan(self):
        dm = TorchDemosaic(pattern="RGGB", bit_depth=10)
        x = _raw_tensor(100, 100)
        y = dm(x)
        assert not torch.isnan(y).any()


class TestTorchFalseColor:
    def test_shape_preserved(self):
        fc = TorchFalseColor(strength=1.0, edge_threshold=0.05)
        x = _rgb_tensor(100, 100)
        y = fc(x)
        assert y.shape == x.shape

    def test_output_range(self):
        fc = TorchFalseColor(strength=1.0, edge_threshold=0.05)
        x = _rgb_tensor(100, 100)
        y = fc(x)
        assert y.min() >= 0.0
        assert y.max() <= 1.0


class TestTorchAWB:
    def test_gain_applied(self):
        awb = TorchAWB(gain=(1.2, 1.0, 0.9))
        x = torch.ones(1, 3, 10, 10)
        y = awb(x)
        assert torch.isclose(y[0, 0, 0, 0], torch.tensor(1.2))
        assert torch.isclose(y[0, 1, 0, 0], torch.tensor(1.0))
        assert torch.isclose(y[0, 2, 0, 0], torch.tensor(0.9))


class TestTorchCCM:
    def test_identity(self):
        ccm = TorchCCM(matrix=None)
        x = _rgb_tensor(10, 10)
        y = ccm(x)
        assert torch.allclose(x, y, atol=1e-5)

    def test_scaled_identity(self):
        ccm = TorchCCM(matrix=[[1.1, 0, 0], [0, 1.1, 0], [0, 0, 1.1]])
        x = torch.ones(1, 3, 10, 10)
        y = ccm(x)
        assert torch.allclose(y, x * 1.1, atol=1e-4)

    def test_shape_preserved(self):
        ccm = TorchCCM(matrix=None)
        x = _rgb_tensor(10, 10)
        y = ccm(x)
        assert y.shape == x.shape


class TestTorchDG:
    def test_gain_1(self):
        dg = TorchDG(gain=1.0)
        x = _rgb_tensor(10, 10)
        y = dg(x)
        assert torch.allclose(x, y, atol=1e-5)

    def test_gain_2(self):
        dg = TorchDG(gain=2.0)
        x = torch.ones(1, 3, 10, 10) * 0.3
        y = dg(x)
        assert torch.allclose(y, x * 2.0, atol=1e-5)

    def test_clip(self):
        dg = TorchDG(gain=10.0)
        x = torch.ones(1, 3, 10, 10) * 0.5
        y = dg(x)
        assert y.max() <= 1.0


class TestTorchGamma:
    def test_gamma_22(self):
        gamma = TorchGamma(gamma=2.2)
        x = torch.ones(1, 3, 10, 10) * 0.5
        y = gamma(x)
        assert y.min() > 0.5

    def test_gamma_1(self):
        gamma = TorchGamma(gamma=1.0)
        x = _rgb_tensor(10, 10)
        y = gamma(x)
        assert torch.allclose(x, y, atol=1e-5)

    def test_output_range(self):
        gamma = TorchGamma(gamma=2.2)
        x = _rgb_tensor(10, 10)
        y = gamma(x)
        assert y.min() >= 0.0
        assert y.max() <= 1.0


class TestTorchChromaDenoise:
    def test_shape_preserved(self):
        cd = TorchChromaDenoise(sigma_color=50, sigma_space=50)
        x = _rgb_tensor(100, 100)
        y = cd(x)
        assert y.shape == x.shape

    def test_output_range(self):
        cd = TorchChromaDenoise(sigma_color=50, sigma_space=50)
        x = _rgb_tensor(100, 100)
        y = cd(x)
        assert y.min() >= 0.0
        assert y.max() <= 1.0


class TestTorchSharpen:
    def test_conv(self):
        s = TorchSharpen(algo="conv", strength=1.0, iso=100, noise_adaptive=False)
        x = _rgb_tensor(100, 100)
        y = s(x)
        assert y.shape == x.shape
        assert y.min() >= 0.0
        assert y.max() <= 1.0

    def test_usm(self):
        s = TorchSharpen(algo="usm", strength=1.0, iso=100, noise_adaptive=False)
        x = _rgb_tensor(100, 100)
        y = s(x)
        assert y.shape == x.shape

    def test_noise_adaptive(self):
        s_low = TorchSharpen(algo="usm", strength=1.0, iso=100, noise_adaptive=True)
        s_high = TorchSharpen(algo="usm", strength=1.0, iso=3200, noise_adaptive=True)
        x = _rgb_tensor(100, 100)
        y_low = s_low(x)
        y_high = s_high(x)
        diff_low = (x - y_low).abs().mean()
        diff_high = (x - y_high).abs().mean()
        assert diff_low > diff_high


class TestTorchToneMapping:
    def test_shape_preserved(self):
        tm = TorchToneMapping(target_brightness=0.5)
        x = _rgb_tensor(100, 100)
        y = tm(x)
        assert y.shape == x.shape

    def test_output_range(self):
        tm = TorchToneMapping(target_brightness=0.5)
        x = _rgb_tensor(100, 100)
        y = tm(x)
        assert y.min() >= 0.0
        assert y.max() <= 1.0


class TestTorchISP:
    def test_full_pipeline(self):
        model = TorchISP()
        x = _raw_tensor(100, 100)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 3, 100, 100)
        assert y.dtype == torch.float32
        assert y.min() >= 0.0
        assert y.max() <= 1.0
        assert not torch.isnan(y).any()

    def test_enable_modules(self):
        model = TorchISP()
        x = _raw_tensor(100, 100)
        with torch.no_grad():
            y = model(x, enable_modules=["blc", "demosaic"])
        assert y.shape == (1, 3, 100, 100)

    def test_all_patterns(self):
        for pattern in ["RGGB", "GRBG", "GBRG", "BGGR"]:
            model = TorchISP(config={"isp": {"bayer_pattern": pattern}})
            x = _raw_tensor(100, 100)
            with torch.no_grad():
                y = model(x)
            assert y.shape == (1, 3, 100, 100)

    def test_count_flops(self):
        model = TorchISP()
        flops = model.count_flops(1080, 1920)
        assert len(flops) == 14
        total = sum(flops.values())
        assert total > 0

    def test_config(self):
        config = {
            "isp": {"bit_depth": 10, "bayer_pattern": "RGGB"},
            "modules": {
                "blc": {"black_level": 64},
                "awb": {"gain": [1.2, 1.0, 0.9]},
                "gamma": {"value": 2.2},
                "sharpen": {"algo": "usm", "strength": 0.5},
            }
        }
        model = TorchISP(config=config)
        x = _raw_tensor(100, 100)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 3, 100, 100)
