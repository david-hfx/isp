import numpy as np
import yaml

from .modules import (
    BLC, DPC, LSC, RAWAWB, AEStat, WBStat, AFStat, A3AStat,
    RAWNR, YUVDenoise, Demosaic, FalseColor, AWB, CCM, DG,
    GammaCorrection, ChromaDenoise, Sharpen, ToneMapping,
    HDRFusion, MFNRC, Scale, Output
)


class ISPipeline:

    MODULE_ORDER = [
        "blc", "dpc", "lsc", "raw_awb", "rawnr",
        "demosaic", "false_color", "awb", "ccm", "dg",
        "gamma", "chroma_denoise", "sharpen", "tone_mapping"
    ]

    def __init__(self, config=None):
        self.cfg = config or {}
        self._modules = {}
        self._pe_modules = {}
        self._build_modules()
        self._build_pe_modules()

    def _build_modules(self):
        m = self.cfg.get("modules", {})
        isp = self.cfg.get("isp", {})
        bit_depth = isp.get("bit_depth", 10)
        pattern = isp.get("bayer_pattern", "RGGB")

        self._modules["blc"] = BLC(
            black_level=m.get("blc", {}).get("black_level", 64),
            bit_depth=bit_depth
        )
        self._modules["dpc"] = DPC(
            threshold=m.get("dpc", {}).get("threshold", 50),
            dead_pixels=None,
            pattern=pattern
        )
        self._modules["lsc"] = LSC(gain_map=None)
        self._modules["raw_awb"] = RAWAWB(
            gain=m.get("raw_awb", {}).get("gain", [1.0, 1.0, 1.0]),
            mode=m.get("raw_awb", {}).get("mode", "fixed"),
            threshold=m.get("raw_awb", {}).get("threshold", 0.1),
            pattern=pattern,
            strength=m.get("raw_awb", {}).get("strength", 1.0),
        )
        self._modules["rawnr"] = RAWNR(
            algo=m.get("rawnr", {}).get("algo", "nlm"),
            h=m.get("rawnr", {}).get("h", 15),
            iso=m.get("rawnr", {}).get("iso", 100),
            bayer_aware=m.get("rawnr", {}).get("bayer_aware", True),
            pattern=m.get("rawnr", {}).get("pattern", pattern)
        )
        self._modules["demosaic"] = Demosaic(
            pattern=pattern,
            algo=m.get("demosaic", {}).get("algo", "bilinear"),
            bit_depth=bit_depth
        )
        self._modules["false_color"] = FalseColor(
            strength=m.get("false_color", {}).get("strength", 1.0),
            edge_threshold=m.get("false_color", {}).get("edge_threshold", 0.05)
        )
        self._modules["awb"] = AWB(
            gain=m.get("awb", {}).get("gain", [1.0, 1.0, 1.0])
        )
        self._modules["ccm"] = CCM(
            matrix=m.get("ccm", {}).get("matrix", None)
        )
        self._modules["dg"] = DG(
            gain=m.get("dg", {}).get("gain", 1.0),
            mode=m.get("dg", {}).get("mode", "fixed")
        )
        self._modules["gamma"] = GammaCorrection(
            gamma=m.get("gamma", {}).get("value", 2.2)
        )
        self._modules["chroma_denoise"] = ChromaDenoise(
            d=m.get("chroma_denoise", {}).get("d", 9),
            sigma_color=m.get("chroma_denoise", {}).get("sigma_color", 50),
            sigma_space=m.get("chroma_denoise", {}).get("sigma_space", 50)
        )
        self._modules["sharpen"] = Sharpen(
            algo=m.get("sharpen", {}).get("algo", "conv"),
            strength=m.get("sharpen", {}).get("strength", 1.0),
            iso=m.get("sharpen", {}).get("iso", 100),
            noise_adaptive=m.get("sharpen", {}).get("noise_adaptive", True)
        )
        self._modules["tone_mapping"] = ToneMapping(
            algo=m.get("tone_mapping", {}).get("algo", "global"),
            target_brightness=m.get("tone_mapping", {}).get("target_brightness", 0.5),
            local_weight=m.get("tone_mapping", {}).get("local_weight", 0.3)
        )

    def _build_pe_modules(self):
        m = self.cfg.get("modules", {})
        self._pe_modules["yuv_denoise"] = YUVDenoise(
            temporal_window=m.get("yuv_denoise", {}).get("temporal_window", 3)
        )
        self._pe_modules["hdr"] = HDRFusion(
            exposure_frames=m.get("hdr", {}).get("exposure_frames", 3)
        )
        self._pe_modules["mfnrc"] = MFNRC(
            buffer_size=m.get("mfnrc", {}).get("buffer_size", 3),
            spatial_strength=m.get("mfnrc", {}).get("spatial_strength", 10),
            motion_threshold=m.get("mfnrc", {}).get("motion_threshold", 0.02)
        )
        self._pe_modules["scale"] = Scale(
            algo=m.get("scale", {}).get("algo", "bilinear")
        )
        self._pe_modules["output"] = Output(
            format=m.get("output", {}).get("format", "yuv420_nv12"),
            bit_depth=m.get("output", {}).get("bit_depth", 8)
        )

    @classmethod
    def from_yaml(cls, path):
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return cls(config)

    def _is_module_enabled(self, name):
        module_cfg = self.cfg.get("modules", {}).get(name, {})
        return module_cfg.get("enabled", True)

    def run(self, raw, enable_modules=None, callback=None):
        x = raw.copy()

        for name in self.MODULE_ORDER:
            if enable_modules is not None and name not in enable_modules:
                continue
            if not self._is_module_enabled(name):
                continue
            module = self._modules.get(name)
            if module is None:
                continue
            x = module(x)
            if callback is not None:
                callback(name, x)

        return np.clip(x, 0, 1)

    def run_with_3a(self, raw, pattern="RGGB", callback=None):
        x = raw.copy()
        stat_module = A3AStat()

        x = self._modules["blc"](x)
        if callback is not None:
            callback("blc", x)
        stat_result = stat_module(x, pattern=pattern)

        if self._modules.get("raw_awb") and self._is_module_enabled("raw_awb"):
            if getattr(self._modules["raw_awb"], "mode", "fixed") == "auto":
                self._modules["raw_awb"].gain = self._modules["raw_awb"].compute_gain_from_stat(stat_result["wb"])

        if self._modules.get("dg") and self._is_module_enabled("dg"):
            self._modules["dg"].gain = self._modules["dg"].compute_gain_from_stat(stat_result["ae"])

        for name in self.MODULE_ORDER:
            if name == "blc":
                continue
            if not self._is_module_enabled(name):
                continue
            module = self._modules.get(name)
            if module is None:
                continue
            x = module(x)
            if callback is not None:
                callback(name, x)

        return np.clip(x, 0, 1)

    def run_pe(self, rgb, pe_modules=None):
        x = rgb.copy()
        if pe_modules is None:
            return x

        pe_order = ["yuv_denoise", "hdr", "mfnrc", "scale", "output"]
        for name in pe_order:
            if name not in pe_modules:
                continue
            module = self._pe_modules.get(name)
            if module is None:
                continue
            if name == "hdr":
                continue
            x = module(x)

        return x

    def reset(self):
        if "yuv_denoise" in self._pe_modules:
            self._pe_modules["yuv_denoise"].reset()
        if "mfnrc" in self._pe_modules:
            self._pe_modules["mfnrc"].reset()
