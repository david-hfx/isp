import argparse
import os
import time

import cv2
import numpy as np
import rawpy

from isp.utils.metrics import ImageMetrics


PATTERN_MAP = {
    (0, 1, 3, 2): "RGGB",
    (1, 0, 2, 3): "GRBG",
    (3, 2, 0, 1): "GBRG",
    (2, 3, 1, 0): "BGGR",
}

CCM_D65 = [
    [1.20, -0.05, -0.05],
    [-0.03, 1.10, -0.05],
    [-0.03, -0.10, 1.15],
]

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
    raw = rawpy.imread(path)
    raw_image = raw.raw_image_visible.copy()
    dtype = raw_image.dtype

    black_level = raw.black_level_per_channel
    if black_level is None:
        black_level = [0, 0, 0, 0]
    bl = int(np.mean(black_level))

    white_level = raw.camera_white_level_per_channel
    if white_level is not None and white_level[0] is not None:
        wl = int(np.mean([x for x in white_level if x is not None]))
    elif hasattr(raw, 'white_level') and raw.white_level is not None and raw.white_level > 0:
        wl = raw.white_level
    else:
        wl = int(raw_image.max())

    pattern_tuple = tuple(raw.raw_pattern.flatten())
    pattern = PATTERN_MAP.get(pattern_tuple, "RGGB")

    color_desc = raw.color_desc.decode()
    pixel_aspect = raw.sizes.pixel_aspect
    if pixel_aspect is None or pixel_aspect == 0:
        pixel_aspect = 1.0

    rgb_xyz = raw.rgb_xyz_matrix[:3, :3].astype(np.float64)
    XYZ_TO_SRGB = np.array([
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ])

    ccm_numpy = XYZ_TO_SRGB @ np.linalg.inv(rgb_xyz)
    for i in range(3):
        row_sum = ccm_numpy[i].sum()
        if abs(row_sum) > 1e-8:
            ccm_numpy[i] /= row_sum

    ccm_torch = XYZ_TO_SRGB @ np.linalg.inv(rgb_xyz)
    for i in range(3):
        row_sum = ccm_torch[i].sum()
        if abs(row_sum) > 1e-8:
            ccm_torch[i] /= row_sum

    camera_wb = raw.camera_whitebalance
    print(f"  Camera RAW: shape={raw_image.shape}, dtype={dtype}")
    print(f"  Black level: {black_level} (avg={bl})")
    print(f"  White level: {white_level} (avg={wl})")
    print(f"  Bayer pattern: {pattern} (raw_pattern={pattern_tuple})")
    print(f"  Color desc: {color_desc}")
    print(f"  Pixel aspect: {pixel_aspect}")
    print(f"  Camera WB: {camera_wb}")
    print(f"  Value range: [{raw_image.min()}, {raw_image.max()}]")

    bit_depth = 0
    tmp = wl
    while tmp > 0:
        bit_depth += 1
        tmp >>= 1
    bit_depth = max(bit_depth, 10)
    print(f"  Estimated bit depth: {bit_depth}")

    if pattern == "RGGB":
        R_ch = raw_image[0::2, 0::2].astype(np.float64)
        G1_ch = raw_image[0::2, 1::2].astype(np.float64)
        G2_ch = raw_image[1::2, 0::2].astype(np.float64)
        B_ch = raw_image[1::2, 1::2].astype(np.float64)
    elif pattern == "BGGR":
        B_ch = raw_image[0::2, 0::2].astype(np.float64)
        G1_ch = raw_image[0::2, 1::2].astype(np.float64)
        G2_ch = raw_image[1::2, 0::2].astype(np.float64)
        R_ch = raw_image[1::2, 1::2].astype(np.float64)
    elif pattern == "GRBG":
        G1_ch = raw_image[0::2, 0::2].astype(np.float64)
        R_ch = raw_image[0::2, 1::2].astype(np.float64)
        B_ch = raw_image[1::2, 0::2].astype(np.float64)
        G2_ch = raw_image[1::2, 1::2].astype(np.float64)
    elif pattern == "GBRG":
        G1_ch = raw_image[0::2, 0::2].astype(np.float64)
        B_ch = raw_image[0::2, 1::2].astype(np.float64)
        R_ch = raw_image[1::2, 0::2].astype(np.float64)
        G2_ch = raw_image[1::2, 1::2].astype(np.float64)
    else:
        R_ch = raw_image[0::2, 0::2].astype(np.float64)
        G1_ch = raw_image[0::2, 1::2].astype(np.float64)
        G2_ch = raw_image[1::2, 0::2].astype(np.float64)
        B_ch = raw_image[1::2, 1::2].astype(np.float64)

    R_blc = R_ch - bl
    G_blc = (G1_ch + G2_ch) / 2.0 - bl
    B_blc = B_ch - bl

    use_camera_wb = False
    if camera_wb is not None and len(camera_wb) >= 4:
        g1_val = camera_wb[1] if camera_wb[1] > 0 else 0
        g2_val = camera_wb[3] if len(camera_wb) > 3 and camera_wb[3] > 0 else 0
        g_val = g1_val if g1_val > 0 else g2_val
        if g_val > 0 and camera_wb[0] > 0 and camera_wb[2] > 0:
            r_gain = camera_wb[0] / g_val
            b_gain = camera_wb[2] / g_val
            use_camera_wb = True

    if not use_camera_wb:
        G_mean = max(G_blc.mean(), 1e-8)
        r_gain = G_mean / max(R_blc.mean(), 1e-8)
        b_gain = G_mean / max(B_blc.mean(), 1e-8)

    r_gain = min(max(r_gain, 0.5), 4.0)
    b_gain = min(max(b_gain, 0.5), 4.0)

    raw_max_after_blc = max(float(raw_image.astype(np.float32).max() - bl), 1.0)
    estimated_brightness = G_blc.mean() / raw_max_after_blc
    dg_gain = 0.45 / max(estimated_brightness, 0.01)
    dg_gain = min(max(dg_gain, 0.5), 8.0)

    wb_source = "camera" if use_camera_wb else "gray-world"
    print(f"  RAW channel stats (after BLC): R_mean={R_blc.mean():.1f}, G_mean={G_blc.mean():.1f}, B_mean={B_blc.mean():.1f}")
    print(f"  WB gains ({wb_source}): R={r_gain:.3f}, G=1.000, B={b_gain:.3f}")
    print(f"  Computed DG gain: {dg_gain:.3f}")
    print(f"  R/G ratio (before WB): {R_blc.mean()/max(G_blc.mean(),1e-8):.3f}, B/G ratio: {B_blc.mean()/max(G_blc.mean(),1e-8):.3f}")
    print(f"  NumPy CCM (sRGB @ inv(rgb_xyz), row-normalized):")
    for row in ccm_numpy:
        print(f"    [{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}]")
    print(f"  PyTorch CCM (sRGB @ inv(rgb_xyz), row-normalized):")
    for row in ccm_torch:
        print(f"    [{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}]")

    return raw_image, pattern, bl, wl, bit_depth, r_gain, b_gain, dg_gain, pixel_aspect, ccm_numpy, ccm_torch


def run_numpy_pipeline(raw_image, pattern, black_level, white_level, bit_depth, r_gain, b_gain, dg_gain, pixel_aspect=1.0, ccm_numpy=None):
    from isp.pipeline import ISPipeline

    sharpen_enabled = not (pixel_aspect is not None and abs(pixel_aspect - 1.0) > 0.01)

    config = {
        "isp": {
            "bit_depth": bit_depth,
            "bayer_pattern": pattern,
            "resolution": list(raw_image.shape[::-1]),
            "fps": 30,
        },
        "modules": {
            "blc": {"black_level": black_level, "enabled": True},
            "dpc": {"threshold": max(50, int((white_level - black_level) * 0.05)), "enabled": True},
            "lsc": {"enabled": True},
            "raw_awb": {"gain": [1.0, 1.0, 1.0], "mode": "fixed", "strength": 1.0, "enabled": True},
            "rawnr": {"algo": "nlm", "h": 3, "iso": 200, "bayer_aware": True, "pattern": pattern, "enabled": False},
            "demosaic": {"algo": "edge_aware", "enabled": True},
            "false_color": {"strength": 0.8, "edge_threshold": 0.03, "enabled": True},
            "awb": {"gain": [r_gain, 1.0, b_gain], "enabled": True},
            "ccm": {"matrix": ccm_numpy if ccm_numpy is not None else CCM_D65, "enabled": True},
            "dg": {"gain": dg_gain, "mode": "fixed", "enabled": True},
            "gamma": {"value": 2.2, "enabled": True},
            "chroma_denoise": {"d": 7, "sigma_color": 5, "sigma_space": 5, "enabled": True},
            "sharpen": {"algo": "usm", "strength": 0.5, "iso": 200, "noise_adaptive": True, "enabled": sharpen_enabled},
            "tone_mapping": {"algo": "global", "target_brightness": 0.45, "enabled": True},
        },
    }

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


def run_torch_pipeline(raw_image, pattern, black_level, white_level, bit_depth, r_gain, b_gain, dg_gain, pixel_aspect=1.0, ccm_torch=None):
    import torch
    from isp.pipeline_torch import TorchISP

    config = {
        "isp": {
            "bit_depth": bit_depth,
            "bayer_pattern": pattern,
        },
        "modules": {
            "blc": {"black_level": black_level},
            "dpc": {"threshold": max(50, int((white_level - black_level) * 0.05))},
            "raw_awb": {"gain": [1.0, 1.0, 1.0], "strength": 1.0},
            "rawnr": {"h": 8, "iso": 200},
            "demosaic": {"algo": "edge_aware"},
            "false_color": {"strength": 0.8, "edge_threshold": 0.03},
            "awb": {"gain": [r_gain, 1.0, b_gain]},
            "ccm": {"matrix": ccm_torch if ccm_torch is not None else CCM_D65},
            "dg": {"gain": dg_gain},
            "gamma": {"value": 2.2},
            "chroma_denoise": {"sigma_color": 10, "sigma_space": 10},
            "sharpen": {"algo": "usm", "strength": 0.5, "iso": 200, "noise_adaptive": True},
            "tone_mapping": {"target_brightness": 0.45},
        },
    }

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
    parser.add_argument("--input", type=str, default=None, help="Path to RAW file (NEF/CR2/ARW/DNG)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    raw_files = []
    if args.input:
        raw_files = [args.input]
    else:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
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
            rgb_numpy, time_numpy = run_numpy_pipeline(raw_image, pattern, bl, wl, bit_depth, r_gain, b_gain, dg_gain, pixel_aspect, ccm_numpy=ccm_numpy)
            numpy_path = os.path.join(args.output_dir, f"{basename}_numpy.png")
            save_image(rgb_numpy, numpy_path)
        except Exception as e:
            print(f"  NumPy Pipeline FAILED: {e}")
            import traceback
            traceback.print_exc()
            time_numpy = None

        print("\n[3/4] Running PyTorch Pipeline...")
        try:
            rgb_torch, time_torch = run_torch_pipeline(raw_image, pattern, bl, wl, bit_depth, r_gain, b_gain, dg_gain, pixel_aspect, ccm_torch=ccm_torch)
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
