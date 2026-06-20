"""Generate an HTML visualization of the ISP pipeline stages.

用途：展示 ISP pipeline 每阶段对图像的转换效果（清晰度、颜色、资源开销），
生成一个自包含的 HTML 页面可在浏览器中直接打开。

用法：
  # 合成 RAW 输入
  python examples/visualize_pipeline.py

  # 真实 RAW 文件
  python examples/visualize_pipeline.py --input data/sample_canon.cr2

  # 指定场景配置
  python examples/visualize_pipeline.py --scene night

  # 自定义输出路径
  python examples/visualize_pipeline.py --output outputs/my_viz.html

  # 自定义分辨率
  python examples/visualize_pipeline.py --height 720 --width 1280
"""

import argparse
import os
import sys

import numpy as np

from isp.pipeline import ISPipeline
from isp.core.visualizer import PipelineVisualizer


def generate_test_raw(H=1080, W=1920, bit_depth=10):
    np.random.seed(42)
    max_val = (1 << bit_depth) - 1
    raw = np.random.randint(0, max_val // 4, (H, W), dtype=np.uint16)
    raw = raw + (max_val // 2)
    return np.clip(raw, 0, max_val).astype(np.uint16)


def load_real_raw(path):
    try:
        from isp.io.raw_loader import load_raw_metadata
        meta = load_raw_metadata(path)
        return meta.raw_image, meta
    except ImportError:
        print("Warning: rawpy not available, falling back to synthetic RAW")
        return None, None


def main():
    parser = argparse.ArgumentParser(
        description="Generate ISP pipeline stage visualization HTML"
    )
    parser.add_argument("--input", type=str, help="Path to real RAW file (CR2, NEF, DNG, etc.)")
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--scene", type=str, default=None,
                        choices=["preview", "night", "hdr", "video"],
                        help="Scene profile to use")
    parser.add_argument("--output", type=str, default="outputs/pipeline_viz.html",
                        help="Output HTML path")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Pipeline config YAML")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    pipeline = ISPipeline.from_yaml(args.config)

    if args.scene:
        profiles = pipeline.cfg.get("profiles", {})
        scene_cfg = profiles.get(args.scene, {})
        if scene_cfg:
            if "modules" in scene_cfg:
                pipeline.cfg.setdefault("modules", {}).update(scene_cfg["modules"])
            pipeline._build_modules()
            pipeline._build_pe_modules()

    meta = None
    if args.input:
        raw, meta = load_real_raw(args.input)
        if raw is None:
            raw = generate_test_raw(args.height, args.width)
    else:
        raw = generate_test_raw(args.height, args.width)

    print(f"Input RAW: {raw.shape}, dtype={raw.dtype}")

    resolution = pipeline.cfg.get("isp", {}).get("resolution", [args.width, args.height])
    bit_depth = pipeline.cfg.get("isp", {}).get("bit_depth", 10)
    bayer = pipeline.cfg.get("isp", {}).get("bayer_pattern", "RGGB")

    final_rgb, intermediates = pipeline.run_be_with_intermediates(raw)

    print(f"Output RGB: {final_rgb.shape}, dtype={final_rgb.dtype}")
    print(f"Output range: [{final_rgb.min():.3f}, {final_rgb.max():.3f}]")

    stats = pipeline.stats()
    trace_events = pipeline.trace

    print(f"\nStages captured: {len(intermediates)}")
    print(f"Trace events: {len(trace_events)}")

    title = "ISP Pipeline"
    if args.scene:
        title += f" — {args.scene.upper()} Profile"
    if args.input:
        title += f" — {os.path.basename(args.input)}"

    viz = PipelineVisualizer()
    viz.generate_html(
        intermediates, trace_events, args.output,
        title=title,
        resolution=resolution,
        bit_depth=bit_depth,
        bayer_pattern=bayer,
    )

    print(f"\nVisualization saved to: {args.output}")
    print(f"Open it in a browser: file://{os.path.abspath(args.output)}")

    assert final_rgb.shape == (raw.shape[0], raw.shape[1], 3), "Shape mismatch"
    assert not np.isnan(final_rgb).any(), "NaN detected"
    assert 0 <= final_rgb.min() and final_rgb.max() <= 1, "Range out of [0,1]"
    print("\nPipeline validation PASSED")


if __name__ == "__main__":
    main()
