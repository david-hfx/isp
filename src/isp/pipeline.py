from dataclasses import asdict, dataclass
import inspect
import time

import numpy as np
import yaml

from .models.bandwidth import BandwidthModel
from .models.power import PowerModel
from .models.thermal import ThermalModel
from .modules import (
    BLC, DPC, LSC, RAWAWB, A3AStat,
    RAWNR, YUVDenoise, Demosaic, FalseColor, AWB, CCM, DG,
    GammaCorrection, ChromaDenoise, Sharpen, ToneMapping,
    HDRFusion, MFNRC, Scale, Output
)


@dataclass
class TraceEvent:
    """Structured execution trace for one ISP module invocation."""

    name: str
    stage: str
    elapsed_ms: float
    input_shape: tuple | None
    output_shape: tuple | None
    input_dtype: str | None
    output_dtype: str | None
    input_range: tuple | None
    output_range: tuple | None
    ops: int
    bandwidth_bytes: int
    power_mw: float
    temperature_c: float | None
    dvfs: str
    skipped: bool = False

    def to_dict(self):
        return asdict(self)


class ISPipeline:

    MODULE_ORDER = [
        "blc", "dpc", "lsc", "raw_awb", "rawnr",
        "demosaic", "false_color", "awb", "ccm", "dg",
        "gamma", "chroma_denoise", "sharpen", "tone_mapping"
    ]

    PE_ORDER = ["yuv_denoise", "hdr", "mfnrc", "scale", "output"]

    VALID_PATTERNS = {"RGGB", "GRBG", "GBRG", "BGGR"}
    VALID_OUTPUT_FORMATS = {"yuv420_nv12", "yuv420_nv21", "rgb888", "rgb10"}
    RAW_STAGE = {"blc", "dpc", "lsc", "raw_awb", "rawnr"}
    RGB_STAGE = {
        "demosaic", "false_color", "awb", "ccm", "dg",
        "gamma", "chroma_denoise", "sharpen", "tone_mapping",
        "yuv_denoise", "hdr", "mfnrc", "scale", "output",
    }

    MODULE_PASSES = {
        "blc": 2, "dpc": 3, "lsc": 2, "raw_awb": 2, "rawnr": 6,
        "demosaic": 4, "false_color": 4, "awb": 2, "ccm": 2, "dg": 2,
        "gamma": 2, "chroma_denoise": 4, "sharpen": 3, "tone_mapping": 4,
        "yuv_denoise": 4, "hdr": 6, "mfnrc": 6, "scale": 2, "output": 2,
    }

    MODULE_OPS_PER_PIXEL = {
        "blc": 1, "dpc": 5, "lsc": 1, "raw_awb": 2, "rawnr": 50,
        "demosaic": 10, "false_color": 15, "awb": 3, "ccm": 9, "dg": 3,
        "gamma": 3, "chroma_denoise": 30, "sharpen": 27, "tone_mapping": 20,
        "yuv_denoise": 20, "hdr": 12, "mfnrc": 60, "scale": 4, "output": 4,
    }

    def __init__(self, config=None):
        self.cfg = config or {}
        self._validate_config()
        self._modules = {}
        self._pe_modules = {}
        self.trace = []
        self.last_stats = {}

        isp = self.cfg.get("isp", {})
        power_cfg = self.cfg.get("power", {})
        thermal_cfg = self.cfg.get("thermal", {})
        self.fps = isp.get("fps", 30)
        self.bit_depth = isp.get("bit_depth", 10)
        self.bandwidth_model = BandwidthModel(bit_depth=self.bit_depth)
        self.power_model = PowerModel(
            alpha=power_cfg.get("alpha", 1e-6),
            beta=power_cfg.get("beta", 1e-9),
        )
        self.thermal_model = ThermalModel(
            T_ambient=thermal_cfg.get("T_ambient", 25.0),
            Rth=thermal_cfg.get("Rth", 10.0),
            tau=thermal_cfg.get("tau", 60.0),
            T_threshold=thermal_cfg.get("T_threshold", 45.0),
        )

        self._build_modules()
        self._build_pe_modules()

    def _validate_config(self):
        isp = self.cfg.get("isp", {})
        modules = self.cfg.get("modules", {})
        bit_depth = isp.get("bit_depth", 10)
        pattern = isp.get("bayer_pattern", "RGGB").upper()
        resolution = isp.get("resolution")
        fps = isp.get("fps", 30)

        if pattern not in self.VALID_PATTERNS:
            raise ValueError(f"Unsupported Bayer pattern: {pattern}")
        if bit_depth not in (8, 10, 12, 14, 16):
            raise ValueError(f"Unsupported bit depth: {bit_depth}")
        if fps <= 0:
            raise ValueError("FPS must be positive")
        if resolution is not None:
            if len(resolution) != 2 or min(resolution) < 2:
                raise ValueError("resolution must be [width, height] with dimensions >= 2")
        out_fmt = modules.get("output", {}).get("format", "yuv420_nv12")
        if out_fmt not in self.VALID_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output format: {out_fmt}")

    def _build_modules(self):
        m = self.cfg.get("modules", {})
        isp = self.cfg.get("isp", {})
        bit_depth = isp.get("bit_depth", 10)
        pattern = isp.get("bayer_pattern", "RGGB").upper()
        white_level = isp.get("white_level", (1 << bit_depth) - 1)

        self._modules["blc"] = BLC(
            black_level=m.get("blc", {}).get("black_level", 64),
            bit_depth=bit_depth
        )
        self._modules["dpc"] = DPC(
            threshold=m.get("dpc", {}).get("threshold", 50),
            dead_pixels=m.get("dpc", {}).get("dead_pixels", None),
            pattern=pattern
        )
        self._modules["lsc"] = LSC(
            gain_map=m.get("lsc", {}).get("gain_map", None),
            pattern=pattern,
            bit_depth=bit_depth,
        )
        self._modules["raw_awb"] = RAWAWB(
            gain=m.get("raw_awb", {}).get("gain", [1.0, 1.0, 1.0]),
            mode=m.get("raw_awb", {}).get("mode", "fixed"),
            threshold=m.get("raw_awb", {}).get("threshold", 0.1),
            pattern=pattern,
            strength=m.get("raw_awb", {}).get("strength", 1.0),
            bit_depth=bit_depth,
            white_level=white_level,
        )
        self._modules["rawnr"] = RAWNR(
            algo=m.get("rawnr", {}).get("algo", "nlm"),
            h=m.get("rawnr", {}).get("h", 15),
            iso=m.get("rawnr", {}).get("iso", 100),
            bayer_aware=m.get("rawnr", {}).get("bayer_aware", True),
            pattern=m.get("rawnr", {}).get("pattern", pattern),
            preset=m.get("rawnr", {}).get("preset", "quality"),
            bit_depth=bit_depth,
            white_level=white_level,
        )
        self._modules["demosaic"] = Demosaic(
            pattern=pattern,
            algo=m.get("demosaic", {}).get("algo", "bilinear"),
            bit_depth=bit_depth,
            white_level=white_level,
        )
        self._modules["false_color"] = FalseColor(
            strength=m.get("false_color", {}).get("strength", 1.0),
            edge_threshold=m.get("false_color", {}).get("edge_threshold", 0.05)
        )
        self._modules["awb"] = AWB(
            gain=m.get("awb", {}).get("gain", [1.0, 1.0, 1.0]),
            mode=m.get("awb", {}).get("mode", "fixed"),
            threshold=m.get("awb", {}).get("threshold", 0.1),
            gain_clip=m.get("awb", {}).get("gain_clip", [0.5, 3.0]),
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
        with open(path, "r") as f:
            config = yaml.safe_load(f)
        return cls(config)

    def _is_module_enabled(self, name):
        module_cfg = self.cfg.get("modules", {}).get(name, {})
        return module_cfg.get("enabled", True)

    def _thermal_policy(self):
        return self.cfg.get("thermal_policy", {"enabled": False})

    def _should_skip_for_thermal(self, name):
        policy = self._thermal_policy()
        if not policy.get("enabled", False):
            return False
        if self.thermal_model.get_dvfs_target() != "low_power":
            return False
        skip = policy.get("disable_modules", ["rawnr", "mfnrc", "sharpen", "tone_mapping"])
        return name in skip

    @staticmethod
    def _array_info(value):
        if isinstance(value, list):
            if not value:
                return None, None, None
            shapes = tuple(tuple(v.shape) for v in value if hasattr(v, "shape"))
            dtypes = tuple(str(v.dtype) for v in value if hasattr(v, "dtype"))
            mins = [float(np.nanmin(v)) for v in value if hasattr(v, "size") and v.size]
            maxs = [float(np.nanmax(v)) for v in value if hasattr(v, "size") and v.size]
            rng = (min(mins), max(maxs)) if mins and maxs else None
            return shapes, dtypes, rng
        if isinstance(value, dict):
            return None, "dict", None
        if not hasattr(value, "shape"):
            return None, None, None
        rng = None
        if getattr(value, "size", 0):
            rng = (float(np.nanmin(value)), float(np.nanmax(value)))
        return tuple(value.shape), str(value.dtype), rng

    @staticmethod
    def _pixel_count(value):
        if isinstance(value, list):
            return sum(ISPipeline._pixel_count(v) for v in value)
        if not hasattr(value, "shape") or len(value.shape) < 2:
            return 0
        return int(value.shape[0] * value.shape[1])

    @staticmethod
    def _byte_count(value):
        if isinstance(value, list):
            return sum(ISPipeline._byte_count(v) for v in value)
        if isinstance(value, dict):
            return sum(ISPipeline._byte_count(v) for v in value.values())
        if not hasattr(value, "nbytes"):
            return 0
        return int(value.nbytes)

    def _estimate_ops(self, name, value):
        return self._pixel_count(value) * self.MODULE_OPS_PER_PIXEL.get(name, 0)

    def _estimate_bandwidth(self, name, before, after):
        base = self._byte_count(before) + self._byte_count(after)
        if base == 0 and self._pixel_count(after) > 0:
            base = self._pixel_count(after) * self.bandwidth_model.bytes_per_pixel
        passes = self.MODULE_PASSES.get(name, 1)
        return int(base * max(passes, 1) / 2)

    def _record_event(self, event, callback):
        self.trace.append(event)
        if callback is None:
            return
        try:
            params = inspect.signature(callback).parameters
            if len(params) <= 1:
                callback(event)
            else:
                callback(event.name, event)
        except (TypeError, ValueError):
            callback(event)

    def _run_module(self, name, stage, value, module, callback=None, **kwargs):
        in_shape, in_dtype, in_range = self._array_info(value)

        if self._should_skip_for_thermal(name):
            event = TraceEvent(
                name=name, stage=stage, elapsed_ms=0.0,
                input_shape=in_shape, output_shape=in_shape,
                input_dtype=str(in_dtype), output_dtype=str(in_dtype),
                input_range=in_range, output_range=in_range,
                ops=0, bandwidth_bytes=0, power_mw=0.0,
                temperature_c=self.thermal_model.get_temperature(),
                dvfs=self.thermal_model.get_dvfs_target(),
                skipped=True,
            )
            self._record_event(event, callback)
            return value

        start = time.perf_counter()
        out = module(value, **kwargs) if kwargs else module(value)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        out_shape, out_dtype, out_range = self._array_info(out)
        ops = self._estimate_ops(name, value)
        bandwidth = self._estimate_bandwidth(name, value, out)
        power_mw = self.power_model.calc_power(name, *(self._hw_for_power(value, out)), bandwidth)
        temperature = self.thermal_model.step(power_mw, 1.0 / self.fps)
        event = TraceEvent(
            name=name, stage=stage, elapsed_ms=elapsed_ms,
            input_shape=in_shape, output_shape=out_shape,
            input_dtype=str(in_dtype), output_dtype=str(out_dtype),
            input_range=in_range, output_range=out_range,
            ops=ops, bandwidth_bytes=bandwidth, power_mw=power_mw,
            temperature_c=temperature, dvfs=self.thermal_model.get_dvfs_target(),
        )
        self._record_event(event, callback)
        return out

    @staticmethod
    def _hw_for_power(before, after):
        target = after
        if isinstance(target, list) and target:
            target = target[0]
        if isinstance(target, dict):
            target = before
        if isinstance(target, list) and target:
            target = target[0]
        if hasattr(target, "shape") and len(target.shape) >= 2:
            return int(target.shape[0]), int(target.shape[1])
        return 0, 0

    def _prepare_3a(self, raw, pattern):
        stat_module = A3AStat()
        stat_result = stat_module(raw, pattern=pattern)

        raw_awb = self._modules.get("raw_awb")
        if raw_awb and self._is_module_enabled("raw_awb"):
            if getattr(raw_awb, "mode", "fixed") == "auto":
                raw_awb.gain = raw_awb.compute_gain_from_stat(stat_result["wb"])

        dg = self._modules.get("dg")
        if dg and self._is_module_enabled("dg"):
            if getattr(dg, "mode", "fixed") == "auto":
                dg.gain = dg.compute_gain_from_stat(stat_result["ae"])

        awb = self._modules.get("awb")
        if awb and self._is_module_enabled("awb"):
            if getattr(awb, "mode", "fixed") == "auto":
                awb.gain = awb.compute_gain_from_stat(stat_result["wb"])

        return stat_result

    def reset_trace(self):
        self.trace = []
        self.last_stats = {}
        self.bandwidth_model.reset()
        self.power_model.reset()

    def trace_report(self):
        return [event.to_dict() for event in self.trace]

    def stats(self):
        return {
            "module_count": len(self.trace),
            "total_elapsed_ms": sum(e.elapsed_ms for e in self.trace),
            "total_ops": sum(e.ops for e in self.trace),
            "total_bandwidth_bytes": sum(e.bandwidth_bytes for e in self.trace),
            "total_power_mw": self.power_model.total_power(),
            "temperature_c": self.thermal_model.get_temperature(),
            "dvfs": self.thermal_model.get_dvfs_target(),
            "trace": self.trace_report(),
        }

    def run_be(self, raw, enable_modules=None, callback=None, use_3a=False, pattern=None):
        x = raw.copy()
        pattern = pattern or self.cfg.get("isp", {}).get("bayer_pattern", "RGGB")

        if use_3a and self._is_module_enabled("blc"):
            x = self._run_module("blc", "FE", x, self._modules["blc"], callback)
            self._prepare_3a(x, pattern)
            skip_done = {"blc"}
        else:
            skip_done = set()

        for name in self.MODULE_ORDER:
            if name in skip_done:
                continue
            if enable_modules is not None and name not in enable_modules:
                continue
            if not self._is_module_enabled(name):
                continue
            module = self._modules.get(name)
            if module is None:
                continue
            stage = "FE" if name in self.RAW_STAGE else "BE"
            x = self._run_module(name, stage, x, module, callback)

        return np.clip(x, 0, 1).astype(np.float32)

    def run_pe(self, rgb, pe_modules=None, callback=None, scale_target=None, scale_factor=None):
        if pe_modules is None:
            return rgb

        x = [frame.copy() for frame in rgb] if isinstance(rgb, list) else rgb.copy()
        pe_set = set(pe_modules)
        scale_cfg = self.cfg.get("modules", {}).get("scale", {})
        scale_target = scale_target or scale_cfg.get("target_size")
        scale_factor = scale_factor or scale_cfg.get("scale_factor")

        for name in self.PE_ORDER:
            if name not in pe_set:
                continue
            if not self._is_module_enabled(name):
                continue
            module = self._pe_modules.get(name)
            if module is None:
                continue
            if name == "hdr":
                if not isinstance(x, list):
                    raise ValueError("HDR PE module requires a list of RGB frames")
                x = self._run_module(name, "PE", x, module, callback)
            elif name == "scale":
                if scale_target is None and scale_factor is None:
                    continue
                x = self._run_module(
                    name, "PE", x, module, callback,
                    target_size=tuple(scale_target) if scale_target is not None else None,
                    scale_factor=scale_factor,
                )
            else:
                if isinstance(x, list):
                    x = x[-1]
                x = self._run_module(name, "PE", x, module, callback)

        return x

    def run(self, raw, enable_modules=None, pe_modules=None, callback=None, use_3a=False,
            reset_trace=True, scale_target=None, scale_factor=None):
        """Run the ISP.

        Args:
            raw: one Bayer RAW frame or a list of RAW frames for HDR.
            enable_modules: optional BE/FE module allowlist.
            pe_modules: optional PE module list. Include "output" for formatted output.
            callback: receives a TraceEvent; legacy two-argument callbacks receive
                (module_name, TraceEvent).
            use_3a: compute 3A stats after BLC and feed auto AWB/DG modules.
            reset_trace: reset per-run trace and power/bandwidth accounting.
        """
        if reset_trace:
            self.reset_trace()

        if isinstance(raw, list):
            rgb_frames = [
                self.run_be(frame, enable_modules=enable_modules, callback=callback, use_3a=use_3a)
                for frame in raw
            ]
            result = self.run_pe(
                rgb_frames, pe_modules=pe_modules, callback=callback,
                scale_target=scale_target, scale_factor=scale_factor,
            )
        else:
            rgb = self.run_be(raw, enable_modules=enable_modules, callback=callback, use_3a=use_3a)
            result = self.run_pe(
                rgb, pe_modules=pe_modules, callback=callback,
                scale_target=scale_target, scale_factor=scale_factor,
            )

        self.last_stats = self.stats()
        return result

    def run_with_3a(self, raw, pattern="RGGB", callback=None):
        return self.run_be(raw, callback=callback, use_3a=True, pattern=pattern)

    def reset(self):
        if "yuv_denoise" in self._pe_modules:
            self._pe_modules["yuv_denoise"].reset()
        if "mfnrc" in self._pe_modules:
            self._pe_modules["mfnrc"].reset()
        self.thermal_model.reset()
        self.reset_trace()
