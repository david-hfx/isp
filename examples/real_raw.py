import argparse
import os
import time

import cv2
import numpy as np
import rawpy

from isp.backends.parity import build_real_raw_config
from isp.io.raw_loader import load_raw_metadata
from isp.utils.metrics import ImageMetrics


TARGET_COLORFULNESS = 30.0


def apply_saturation_boost(rgb, saturation):
    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    rgb_out = luminance[:, :, np.newaxis] + saturation * (rgb - luminance[:, :, np.newaxis])
    return np.clip(rgb_out, 0, 1)


def compute_saturation_boost(rgb, target_cf=TARGET_COLORFULNESS):
    base_cf = ImageMetrics.evaluate(rgb)['colorfulness']
    if base_cf < 1.0:
        return 3.0
    if base_cf >= target_cf:
        return 1.0
    lo, hi = 1.0, 8.0
    for _ in range(10):
        mid = (lo + hi) / 2.0
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        test_rgb = np.clip(lum[:, :, np.newaxis] + mid * (rgb - lum[:, :, np.newaxis]), 0, 1)
        test_cf = ImageMetrics.evaluate(test_rgb)['colorfulness']
        if test_cf < target_cf:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2.0, 2)


def load_raw(path):
    meta = load_raw_metadata(path)
    print(f"  Camera RAW: shape={meta.raw_image.shape}, dtype={meta.raw_image.dtype}")
    print(f"  Black level: avg={meta.black_level}")
    print(f"  White level: {meta.white_level}")
    print(f"  Bayer pattern: {meta.pattern} (raw_pattern={meta.raw_pattern})")
    print(f"  Color desc: {meta.color_desc}")
    print(f"  Pixel aspect: {meta.pixel_aspect}")
    print(f"  Camera WB: {meta.camera_whitebalance}")
    print(f"  Value range: [{meta.raw_image.min()}, {meta.raw_image.max()}]")
    print(f"  Estimated bit depth: {meta.bit_depth}")
    print(f"  WB gains: R={meta.r_gain:.3f}, G=1.000, B={meta.b_gain:.3f}")
    print(f"  Computed DG gain: {meta.dg_gain:.3f}")
    print("  CCM (sRGB @ inv(rgb_xyz), row-normalized):")
    for row in meta.ccm:
        print(f"    [{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}]")
    return meta.as_legacy_tuple()


def run_numpy_pipeline(raw_image, pattern, black_level, white_level, bit_depth, r_gain, b_gain, dg_gain,
                       pixel_aspect=1.0, ccm_numpy=None, parity_mode=True):
    from isp.pipeline import ISPipeline

    config = build_real_raw_config(
        raw_image, pattern, black_level, white_level, bit_depth,
        r_gain, b_gain, dg_gain, pixel_aspect, ccm_numpy, parity_mode=parity_mode,
    )

    pipeline = ISPipeline(config)

    start = time.perf_counter()
    rgb = pipeline.run_with_3a(raw_image, pattern=pattern)
    elapsed = time.perf_counter() - start

    needs_upsample = pixel_aspect is not None and abs(pixel_aspect - 1.0) > 0.01
    if needs_upsample:
        h, w = rgb.shape[:2]
        new_h = round(h / pixel_aspect)
        rgb = cv2.resize(rgb, (w, new_h), interpolation=cv2.INTER_LANCZOS4)
        blurred = cv2.GaussianBlur(rgb, (0, 0), 0.8)
        rgb = np.clip(rgb + 1.5 * (rgb - blurred), 0, 1)

    sat = compute_saturation_boost(rgb)
    rgb = apply_saturation_boost(rgb, sat)
    print(f"  Auto saturation boost: {sat:.2f}")

    print(f"  NumPy Pipeline (with 3A): {elapsed:.3f}s")
    print(f"  Output: shape={rgb.shape}, dtype={rgb.dtype}, range=[{rgb.min():.3f}, {rgb.max():.3f}]")

    metrics = ImageMetrics.evaluate(rgb)
    print(f"  Metrics: colorfulness={metrics['colorfulness']:.2f}, "
          f"noise={metrics['noise_level']:.2f}, brightness={metrics['mean_brightness']:.3f}, "
          f"R/G={metrics['channel_ratio']['R/G']:.3f}, B/G={metrics['channel_ratio']['B/G']:.3f}")

    return rgb, elapsed


def run_torch_pipeline(raw_image, pattern, black_level, white_level, bit_depth, r_gain, b_gain, dg_gain,
                       pixel_aspect=1.0, ccm_torch=None, parity_mode=True):
    import torch
    from isp.pipeline_torch import TorchISP

    config = build_real_raw_config(
        raw_image, pattern, black_level, white_level, bit_depth,
        r_gain, b_gain, dg_gain, pixel_aspect, ccm_torch, parity_mode=parity_mode,
    )

    model = TorchISP(config)
    model.eval()

    x = torch.from_numpy(raw_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        start = time.perf_counter()
        y = model(x)
        elapsed = time.perf_counter() - start

    rgb = y.squeeze(0).permute(1, 2, 0).numpy()

    needs_upsample = pixel_aspect is not None and abs(pixel_aspect - 1.0) > 0.01
    if needs_upsample:
        h, w = rgb.shape[:2]
        new_h = round(h / pixel_aspect)
        rgb = cv2.resize(rgb, (w, new_h), interpolation=cv2.INTER_LANCZOS4)
        blurred = cv2.GaussianBlur(rgb, (0, 0), 0.8)
        rgb = np.clip(rgb + 1.5 * (rgb - blurred), 0, 1)

    sat = compute_saturation_boost(rgb)
    rgb = apply_saturation_boost(rgb, sat)
    print(f"  Auto saturation boost: {sat:.2f}")

    print(f"  PyTorch Pipeline: {elapsed:.3f}s")
    print(f"  Output: shape={rgb.shape}, dtype={rgb.dtype}, range=[{rgb.min():.3f}, {rgb.max():.3f}]")

    metrics = ImageMetrics.evaluate(rgb)
    print(f"  Metrics: colorfulness={metrics['colorfulness']:.2f}, "
          f"noise={metrics['noise_level']:.2f}, brightness={metrics['mean_brightness']:.3f}, "
          f"R/G={metrics['channel_ratio']['R/G']:.3f}, B/G={metrics['channel_ratio']['B/G']:.3f}")

    return rgb, elapsed


def save_image(rgb, output_path):
    rgb_uint8 = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, bgr)
    print(f"  Saved: {output_path}")


def save_rawpy_reference(path, output_path):
    with rawpy.imread(path) as raw:
        rgb = raw.postprocess()
    metrics = ImageMetrics.evaluate(rgb.astype(np.float32) / 255.0)
    print(f"  Reference Metrics: colorfulness={metrics['colorfulness']:.2f}, "
          f"noise={metrics['noise_level']:.2f}, brightness={metrics['mean_brightness']:.3f}, "
          f"R/G={metrics['channel_ratio']['R/G']:.3f}, B/G={metrics['channel_ratio']['B/G']:.3f}")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, bgr)
    print(f"  Reference (rawpy): {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run ISP Pipeline on real RAW images")
    parser.add_argument("input_path", nargs="?", default=None, help="Path to RAW file (NEF/CR2/ARW/DNG)")
    parser.add_argument("--input", type=str, default=None, help="Path to RAW file (NEF/CR2/ARW/DNG)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--quality-mode", action="store_true",
                        help="Enable approximate quality modules. Default is parity mode for NumPy/Torch comparison.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    raw_files = []
    input_path = args.input or args.input_path
    if input_path:
        raw_files = [input_path]
    else:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
        for ext in ["*.nef", "*.NEF", "*.cr2", "*.CR2", "*.arw", "*.ARW", "*.dng", "*.DNG"]:
            import glob
            raw_files.extend(glob.glob(os.path.join(data_dir, ext)))

    if not raw_files:
        print("No RAW files found! Please place RAW files in data/ directory or use --input")
        return

    print(f"Found {len(raw_files)} RAW file(s)\n")

    for raw_path in raw_files:
        basename = os.path.splitext(os.path.basename(raw_path))[0]
        print(f"{'='*60}")
        print(f"Processing: {raw_path}")
        print(f"{'='*60}")

        print("\n[1/4] Loading RAW image...")
        raw_image, pattern, bl, wl, bit_depth, r_gain, b_gain, dg_gain, pixel_aspect, ccm_numpy, ccm_torch = load_raw(raw_path)

        print("\n[2/4] Running NumPy Pipeline...")
        try:
            rgb_numpy, time_numpy = run_numpy_pipeline(
                raw_image, pattern, bl, wl, bit_depth, r_gain, b_gain, dg_gain,
                pixel_aspect, ccm_numpy=ccm_numpy, parity_mode=not args.quality_mode,
            )
            numpy_path = os.path.join(args.output_dir, f"{basename}_numpy.png")
            save_image(rgb_numpy, numpy_path)
        except Exception as e:
            print(f"  NumPy Pipeline FAILED: {e}")
            import traceback
            traceback.print_exc()
            time_numpy = None

        print("\n[3/4] Running PyTorch Pipeline...")
        try:
            rgb_torch, time_torch = run_torch_pipeline(
                raw_image, pattern, bl, wl, bit_depth, r_gain, b_gain, dg_gain,
                pixel_aspect, ccm_torch=ccm_torch, parity_mode=not args.quality_mode,
            )
            torch_path = os.path.join(args.output_dir, f"{basename}_torch.png")
            save_image(rgb_torch, torch_path)
        except Exception as e:
            print(f"  PyTorch Pipeline FAILED: {e}")
            import traceback
            traceback.print_exc()
            time_torch = None

        print("\n[4/4] Generating rawpy reference...")
        try:
            ref_path = os.path.join(args.output_dir, f"{basename}_reference.png")
            save_rawpy_reference(raw_path, ref_path)
        except Exception as e:
            print(f"  Reference FAILED: {e}")

        print(f"\n{'─'*40}")
        print(f"Quality Comparison for {basename}:")
        try:
            ref_rgb = cv2.imread(ref_path, cv2.IMREAD_COLOR)
            ref_rgb = cv2.cvtColor(ref_rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if 'rgb_numpy' in dir():
                np_metrics = ImageMetrics.evaluate_with_ref(rgb_numpy, ref_rgb)
                print(f"  NumPy  vs Ref: PSNR={np_metrics['psnr']:.2f} dB, SSIM={np_metrics['ssim']:.4f}")
            if 'rgb_torch' in dir():
                torch_metrics = ImageMetrics.evaluate_with_ref(rgb_torch, ref_rgb)
                print(f"  Torch  vs Ref: PSNR={torch_metrics['psnr']:.2f} dB, SSIM={torch_metrics['ssim']:.4f}")
        except Exception as e:
            print(f"  PSNR/SSIM comparison failed: {e}")
        print(f"\nTiming for {basename}:")
        if time_numpy:
            print(f"  NumPy:   {time_numpy:.3f}s")
        if time_torch:
            print(f"  PyTorch: {time_torch:.3f}s")
        print()

    print("Done! Check the outputs/ directory for results.")


if __name__ == "__main__":
    main()
