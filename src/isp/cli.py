"""ISP Pipeline Simulator CLI.

Unified command-line interface for running the pipeline, generating
visualizations, benchmarking, and comparing outputs.

Usage:
  python -m isp.cli run [--input RAW_FILE] [--scene SCENE]
  python -m isp.cli viz [--input RAW_FILE] [--scene SCENE] [--output PATH]
  python -m isp.cli bench [--scene SCENE] [--resolution RES] [--iterations N]
  python -m isp.cli compare --input RAW_FILE
  python -m isp.cli profile [--scene SCENE] [--duration S]
"""

import argparse
import os
import sys
import time

import numpy as np
import yaml

from isp.core.pipeline import ISPipeline
from isp.core.visualizer import PipelineVisualizer


def _generate_test_raw(H=1080, W=1920, bit_depth=10):
    np.random.seed(42)
    max_val = (1 << bit_depth) - 1
    raw = np.random.randint(0, max_val // 4, (H, W), dtype=np.uint16)
    raw = raw + (max_val // 2)
    return np.clip(raw, 0, max_val).astype(np.uint16)


def _load_real_raw(path):
    try:
        from isp.io.raw_loader import load_raw_metadata
        meta = load_raw_metadata(path)
        return meta.raw_image, meta
    except ImportError:
        print("Warning: rawpy not available, falling back to synthetic RAW")
        return None, None
    except Exception as e:
        print(f"Error: cannot load {path}: {e}")
        sys.exit(1)


def _apply_scene(pipeline, scene):
    profiles = pipeline.cfg.get("profiles", {})
    scene_cfg = profiles.get(scene, {})
    if scene_cfg:
        if "modules" in scene_cfg:
            modules_val = scene_cfg["modules"]
            if isinstance(modules_val, dict):
                for name, mod_cfg in modules_val.items():
                    pipeline.cfg.setdefault("modules", {}).setdefault(name, {}).update(mod_cfg)
            elif isinstance(modules_val, list):
                all_modules = pipeline.cfg.get("modules", {})
                for name in all_modules:
                    all_modules[name]["enabled"] = name in modules_val
        pipeline._build_modules()
        pipeline._build_pe_modules()


def cmd_run(args):
    pipeline = ISPipeline.from_yaml(args.config)

    if args.scene:
        _apply_scene(pipeline, args.scene)

    if args.input:
        raw, meta = _load_real_raw(args.input)
        if raw is None:
            raw = _generate_test_raw(args.height, args.width)
    else:
        raw = _generate_test_raw(args.height, args.width)

    print(f"Input RAW: {raw.shape}, dtype={raw.dtype}")

    start = time.perf_counter()
    rgb = pipeline.run(raw)
    elapsed = (time.perf_counter() - start) * 1000

    print(f"Output RGB: {rgb.shape}, dtype={rgb.dtype}")
    print(f"Output range: [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"Time: {elapsed:.2f} ms")

    stats = pipeline.stats()
    print(f"Modules executed: {stats['module_count']}")
    print(f"Total ops: {stats['frame_ops']:,}")
    print(f"Temperature: {stats['temperature_c']:.2f} C")
    print(f"DVFS: {stats['dvfs']}")

    return 0


def cmd_viz(args):
    pipeline = ISPipeline.from_yaml(args.config)

    if args.scene:
        _apply_scene(pipeline, args.scene)

    meta = None
    if args.input:
        raw, meta = _load_real_raw(args.input)
        if raw is None:
            raw = _generate_test_raw(args.height, args.width)
    else:
        raw = _generate_test_raw(args.height, args.width)

    print(f"Input RAW: {raw.shape}, dtype={raw.dtype}")

    resolution = pipeline.cfg.get("isp", {}).get("resolution", [args.width, args.height])
    bit_depth = pipeline.cfg.get("isp", {}).get("bit_depth", 10)
    bayer = pipeline.cfg.get("isp", {}).get("bayer_pattern", "RGGB")

    final_rgb, intermediates = pipeline.run_be_with_intermediates(raw)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    title = "ISP Pipeline"
    if args.scene:
        title += f" — {args.scene.upper()} Profile"
    if args.input:
        title += f" — {os.path.basename(args.input)}"

    viz = PipelineVisualizer()
    viz.generate_html(
        intermediates, pipeline.trace, args.output,
        title=title,
        resolution=resolution,
        bit_depth=bit_depth,
        bayer_pattern=bayer,
    )

    print(f"Visualization saved to: {args.output}")
    print(f"Open: file://{os.path.abspath(args.output)}")
    return 0


def cmd_bench(args):
    resolutions = {
        "480p": (480, 640),
        "720p": (720, 1280),
        "1080p": (1080, 1920),
        "4k": (2160, 3840),
    }
    H, W = resolutions.get(args.resolution, (720, 1280))

    scenes = [args.scene] if args.scene else ["preview", "night", "hdr", "video"]

    print(f"Benchmark: {W}x{H}, {args.iterations} iterations")
    print(f"{'Scene':<10} {'Time (ms)':>12} {'Ops/frame':>15} {'Power (mW)':>12} {'Temp (C)':>10}")
    print("-" * 65)

    for scene in scenes:
        pipeline = ISPipeline.from_yaml(args.config)
        _apply_scene(pipeline, scene)

        raw = _generate_test_raw(H, W)
        times = []
        for _ in range(args.iterations):
            start = time.perf_counter()
            pipeline.run(raw, reset_trace=False)
            times.append((time.perf_counter() - start) * 1000)

        avg_time = sum(times) / len(times)
        stats = pipeline.stats()
        print(
            f"{scene:<10} {avg_time:>11.2f} ms "
            f"{stats['frame_ops']:>14,} "
            f"{stats['frame_power_mw_avg']:>11.2f} "
            f"{stats['temperature_c']:>9.2f}"
        )

    return 0


def cmd_compare(args):
    if not args.input:
        print("Error: --input is required for compare")
        return 1

    import subprocess
    example_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "examples", "compare_metrics.py"
    )
    cmd = [sys.executable, example_path, "--input", args.input]
    if args.output_dir:
        cmd.extend(["--output-dir", args.output_dir])
    result = subprocess.run(cmd)
    return result.returncode


def cmd_profile(args):
    pipeline = ISPipeline.from_yaml(args.config)

    if args.scene:
        _apply_scene(pipeline, args.scene)

    pipeline.thermal_model.reset()
    pipeline.reset_trace()

    fps = pipeline.cfg.get("isp", {}).get("fps", 30)
    H, W = args.height, args.width
    total_frames = int(args.duration * fps)

    print(f"Thermal profile: {W}x{H} @ {fps} FPS, {args.duration}s ({total_frames} frames)")
    print(f"{'Frame':>6} {'Time (ms)':>10} {'Power (mW)':>11} {'Temp (C)':>9} {'DVFS':>8}")
    print("-" * 55)

    raw = _generate_test_raw(H, W)
    temps = []

    for i in range(total_frames):
        start = time.perf_counter()
        pipeline.run(raw, reset_trace=False)
        elapsed = (time.perf_counter() - start) * 1000
        stats = pipeline.stats()

        temps.append(stats["temperature_c"])
        if i % max(1, total_frames // 10) == 0 or i == total_frames - 1:
            print(
                f"{i:>6} {elapsed:>9.2f} ms "
                f"{stats['frame_power_mw_avg']:>10.2f} "
                f"{stats['temperature_c']:>8.2f} "
                f"{stats['dvfs']:>8}"
            )

    print(f"\nFinal temperature: {temps[-1]:.2f} C")
    print(f"DVFS triggered: {'yes' if any(t > pipeline.thermal_model.T_high for t in temps) else 'no'}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="ISP Pipeline Simulator CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  isp run
  isp run --input data/sample_canon.cr2 --scene night
  isp viz --output outputs/pipeline.html
  isp viz --input data/sample_canon.cr2
  isp bench --scene preview --resolution 1080p --iterations 5
  isp compare --input data/sample_canon.cr2
  isp profile --scene video --duration 30
        """,
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run pipeline on synthetic or real RAW")
    p_run.add_argument("--input", type=str, help="Path to real RAW file")
    p_run.add_argument("--height", type=int, default=1080)
    p_run.add_argument("--width", type=int, default=1920)
    p_run.add_argument("--scene", choices=["preview", "night", "hdr", "video"])
    p_run.add_argument("--config", default="configs/default.yaml")

    p_viz = sub.add_parser("viz", help="Generate pipeline visualization HTML")
    p_viz.add_argument("--input", type=str, help="Path to real RAW file")
    p_viz.add_argument("--height", type=int, default=1080)
    p_viz.add_argument("--width", type=int, default=1920)
    p_viz.add_argument("--scene", choices=["preview", "night", "hdr", "video"])
    p_viz.add_argument("--output", default="outputs/pipeline_viz.html")
    p_viz.add_argument("--config", default="configs/default.yaml")

    p_bench = sub.add_parser("bench", help="Benchmark across scenes/resolutions")
    p_bench.add_argument("--scene", choices=["preview", "night", "hdr", "video"])
    p_bench.add_argument("--resolution", default="720p", choices=["480p", "720p", "1080p", "4k"])
    p_bench.add_argument("--iterations", type=int, default=3)
    p_bench.add_argument("--config", default="configs/default.yaml")

    p_compare = sub.add_parser("compare", help="Compare NumPy vs Torch vs reference")
    p_compare.add_argument("--input", required=True, type=str, help="Path to real RAW file")
    p_compare.add_argument("--output-dir", type=str, default="outputs")

    p_profile = sub.add_parser("profile", help="Thermal profile simulation")
    p_profile.add_argument("--height", type=int, default=1080)
    p_profile.add_argument("--width", type=int, default=1920)
    p_profile.add_argument("--scene", choices=["preview", "night", "hdr", "video"], default="video")
    p_profile.add_argument("--duration", type=float, default=30.0)
    p_profile.add_argument("--config", default="configs/default.yaml")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 1

    handlers = {
        "run": cmd_run,
        "viz": cmd_viz,
        "bench": cmd_bench,
        "compare": cmd_compare,
        "profile": cmd_profile,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
