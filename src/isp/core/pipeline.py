import inspect
import time

import numpy as np
import yaml

from ..models.bandwidth import BandwidthModel
from ..models.power import PowerModel
from ..models.resource import ResourceEstimate
from ..models.thermal import ThermalModel
from ..operators import (
    BLC, DPC, LSC, RAWAWB, A3AStat,
    RAWNR, YUVDenoise, Demosaic, FalseColor, AWB, CCM, DG,
    GammaCorrection, ChromaDenoise, Sharpen, ToneMapping,
    HDRFusion, MFNRC, Scale, Output
)
from .config import validate_pipeline_config
from .scheduler import (
    MODULE_ORDER, PE_ORDER, RAW_STAGE, RGB_STAGE,
    MODULE_PASSES, MODULE_OPS_PER_PIXEL,
)
from .trace import TraceEvent


class ISPipeline:
    """NumPy/OpenCV ISP pipeline runtime.

    初学者可以把这个类理解成“ISP 调度器”：
    - 它不直接实现每个画质算法；算法在 `operators/` 里。
    - 它负责按 FE -> BE -> PE 的顺序调用模块。
    - 它在每个模块后记录 trace，帮助观察 shape/range/资源成本。
    - 它在一帧结束后汇总资源账本，并推进一次热模型。

    真实芯片中，ISP 是硬件流水线；这里用 Python 模拟数据流和取舍关系。
    """

    MODULE_ORDER = MODULE_ORDER
    PE_ORDER = PE_ORDER
    RAW_STAGE = RAW_STAGE
    RGB_STAGE = RGB_STAGE
    MODULE_PASSES = MODULE_PASSES
    MODULE_OPS_PER_PIXEL = MODULE_OPS_PER_PIXEL

    def __init__(self, config=None):
        self.cfg = config or {}
        validate_pipeline_config(self.cfg)
        self._modules = {}
        self._pe_modules = {}
        self.trace = []
        self.last_stats = {}
        self.last_frame_resource = ResourceEstimate()
        self._frame_start_index = 0

        isp = self.cfg.get("isp", {})
        power_cfg = self.cfg.get("power", {})
        thermal_cfg = self.cfg.get("thermal", {})
        self.fps = isp.get("fps", 30)
        self.bit_depth = isp.get("bit_depth", 10)
        self.bandwidth_model = BandwidthModel(bit_depth=self.bit_depth)
        self.power_model = PowerModel(
            alpha=power_cfg.get("alpha", 1e-6),
            beta=power_cfg.get("beta", 1e-9),
            energy_per_op_nj=power_cfg.get("energy_per_op_nj"),
            energy_per_byte_nj=power_cfg.get("energy_per_byte_nj"),
            static_power_mw=power_cfg.get("static_power_mw", 50.0),
        )
        self.thermal_model = ThermalModel(
            T_ambient=thermal_cfg.get("T_ambient", 25.0),
            Rth=thermal_cfg.get("Rth", 10.0),
            tau=thermal_cfg.get("tau", 60.0),
            T_threshold=thermal_cfg.get("T_threshold", 45.0),
            T_high=thermal_cfg.get("T_high"),
            T_low=thermal_cfg.get("T_low"),
        )

        self._build_modules()
        self._build_pe_modules()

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
            parity_mode=m.get("rawnr", {}).get("parity_mode", False),
        )
        self._modules["demosaic"] = Demosaic(
            pattern=pattern,
            algo=m.get("demosaic", {}).get("algo", "bilinear"),
            bit_depth=bit_depth,
            white_level=white_level,
        )
        self._modules["false_color"] = FalseColor(
            strength=m.get("false_color", {}).get("strength", 1.0),
            edge_threshold=m.get("false_color", {}).get("edge_threshold", 0.05),
            parity_mode=m.get("false_color", {}).get("parity_mode", False),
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
            sigma_space=m.get("chroma_denoise", {}).get("sigma_space", 50),
            parity_mode=m.get("chroma_denoise", {}).get("parity_mode", False),
        )
        self._modules["sharpen"] = Sharpen(
            algo=m.get("sharpen", {}).get("algo", "conv"),
            strength=m.get("sharpen", {}).get("strength", 1.0),
            iso=m.get("sharpen", {}).get("iso", 100),
            noise_adaptive=m.get("sharpen", {}).get("noise_adaptive", True),
            parity_mode=m.get("sharpen", {}).get("parity_mode", False),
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
        """Return whether a module should be skipped by thermal policy.

        这里体现热管理的核心思想：高温时不一定整条 pipeline 停掉，
        而是优先关闭高成本、可降级的画质模块。例如 RAWNR 关掉会更吵，
        sharpen 关掉会更软，但图像仍然能输出。
        """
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
        """Estimate per-frame operations for a module.

        这是教学估算，不是芯片级 cycle 统计。它的用途是比较模块相对成本：
        demosaic/sharpen/NR 通常比 BLC/AWB 这类简单逐像素操作更重。
        """
        return self._pixel_count(value) * self.MODULE_OPS_PER_PIXEL.get(name, 0)

    def _estimate_bandwidth(self, name, before, after):
        """Estimate bytes touched by a module for one output frame.

        带宽常常比计算更容易被初学者忽略。图像算法不是只“算一下”：
        每个模块都要从内存读图、写结果，有些算法还要多次访问邻域或帧缓存。
        """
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
        """Run one ISP module and append a TraceEvent.

        注意：这里不会推进热模型。模块级 trace 只记录“这一模块估计用了多少
        ops/bytes/power”。真正的温度变化在 `_finalize_frame_resources()` 中
        按输出帧统一推进一次，这样更接近“平均功耗驱动温升”的物理直觉。
        """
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
        self.bandwidth_model.add_bytes(name, bandwidth)
        resource = self.power_model.estimate(
            name,
            ops_per_frame=ops,
            bytes_per_frame=bandwidth,
            fps=self.fps,
            include_static=False,
        )
        event = TraceEvent(
            name=name, stage=stage, elapsed_ms=elapsed_ms,
            input_shape=in_shape, output_shape=out_shape,
            input_dtype=str(in_dtype), output_dtype=str(out_dtype),
            input_range=in_range, output_range=out_range,
            ops=ops, bandwidth_bytes=bandwidth, power_mw=resource.avg_power_mw,
            temperature_c=self.thermal_model.get_temperature(), dvfs=self.thermal_model.get_dvfs_target(),
            ops_per_frame=resource.ops_per_frame,
            bytes_per_frame=resource.bytes_per_frame,
            bandwidth_mb_s=resource.bandwidth_mb_s,
            compute_power_mw=resource.compute_power_mw,
            memory_power_mw=resource.memory_power_mw,
            static_power_mw=resource.static_power_mw,
            avg_power_mw=resource.avg_power_mw,
            energy_mj=resource.energy_mj,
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
        self.last_frame_resource = ResourceEstimate()
        self._frame_start_index = 0
        self.bandwidth_model.reset()
        self.power_model.reset()

    def trace_report(self):
        return [event.to_dict() for event in self.trace]

    def stats(self):
        frame_resource = self.last_frame_resource
        if frame_resource.ops_per_frame == 0 and frame_resource.bytes_per_frame == 0 and self.trace:
            frame_resource = ResourceEstimate(
                ops_per_frame=sum(e.ops_per_frame or e.ops for e in self.trace),
                bytes_per_frame=sum(e.bytes_per_frame or e.bandwidth_bytes for e in self.trace),
                bandwidth_mb_s=self.bandwidth_model.bandwidth_mb_s(
                    sum(e.bytes_per_frame or e.bandwidth_bytes for e in self.trace), self.fps
                ),
                avg_power_mw=sum(e.avg_power_mw or e.power_mw for e in self.trace),
                energy_mj=sum(e.energy_mj for e in self.trace),
            )
        return {
            "module_count": len(self.trace),
            "total_elapsed_ms": sum(e.elapsed_ms for e in self.trace),
            "total_ops": frame_resource.ops_per_frame,
            "total_bandwidth_bytes": frame_resource.bytes_per_frame,
            "total_power_mw": frame_resource.avg_power_mw,
            "frame_ops": frame_resource.ops_per_frame,
            "frame_bandwidth_bytes": frame_resource.bytes_per_frame,
            "bandwidth_mb_s": frame_resource.bandwidth_mb_s,
            "frame_power_mw_avg": frame_resource.avg_power_mw,
            "frame_energy_mj": frame_resource.energy_mj,
            "compute_power_mw": frame_resource.compute_power_mw,
            "memory_power_mw": frame_resource.memory_power_mw,
            "static_power_mw": frame_resource.static_power_mw,
            "temperature_c": self.thermal_model.get_temperature(),
            "dvfs": self.thermal_model.get_dvfs_target(),
            "trace": self.trace_report(),
        }

    def _finalize_frame_resources(self):
        """Aggregate module costs and advance thermal state once per output frame.

        温度不是每个模块单独跳一下，而是这一帧的平均功耗在一个帧周期内持续
        作用的结果。HDR 多帧会累计更多 ops/bytes，但仍然对应一个输出帧周期。
        """
        frame_events = self.trace[self._frame_start_index:]
        ops = sum(event.ops_per_frame or event.ops for event in frame_events)
        bytes_per_frame = sum(event.bytes_per_frame or event.bandwidth_bytes for event in frame_events)
        self.last_frame_resource = self.power_model.estimate_frame(
            ops_per_frame=ops,
            bytes_per_frame=bytes_per_frame,
            fps=self.fps,
        )
        self.thermal_model.step(self.last_frame_resource.avg_power_mw, 1.0 / self.fps)
        self._frame_start_index = len(self.trace)
        return self.last_frame_resource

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

    def run_be_with_intermediates(self, raw, enable_modules=None, callback=None,
                                   use_3a=False, pattern=None):
        """Run BE pipeline and capture intermediate outputs at each stage.

        Returns (final_rgb, intermediates_dict) where intermediates_dict maps
        module name to a dict with:
          - data: numpy array (the module's output)
          - stage: "FE" or "BE"
          - is_bayer: True if output is still in Bayer RAW domain (2D)
          - shape: tuple
          - dtype: str
          - range: (min, max) tuple
        """
        intermediates = {}
        raw_copy = raw.copy()
        pattern = pattern or self.cfg.get("isp", {}).get("bayer_pattern", "RGGB")

        intermediates["input"] = {
            "data": raw_copy.copy(),
            "stage": "RAW",
            "is_bayer": True,
            "shape": raw_copy.shape,
            "dtype": str(raw_copy.dtype),
            "range": (float(np.nanmin(raw_copy)), float(np.nanmax(raw_copy))),
        }

        x = raw_copy
        skip_done = set()

        if use_3a and self._is_module_enabled("blc"):
            x = self._run_module("blc", "FE", x, self._modules["blc"], callback)
            intermediates["blc"] = {
                "data": x.copy(),
                "stage": "FE",
                "is_bayer": True,
                "shape": x.shape,
                "dtype": str(x.dtype),
                "range": (float(np.nanmin(x)), float(np.nanmax(x))),
            }
            self._prepare_3a(x, pattern)
            skip_done = {"blc"}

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
            is_bayer = name in self.RAW_STAGE
            intermediates[name] = {
                "data": x.copy(),
                "stage": stage,
                "is_bayer": is_bayer,
                "shape": x.shape,
                "dtype": str(x.dtype),
                "range": (float(np.nanmin(x)), float(np.nanmax(x))),
            }

        final = np.clip(x, 0, 1).astype(np.float32)
        return final, intermediates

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

        self._finalize_frame_resources()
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
