"""Pixel-level color comparison tool for NumPy, PyTorch, and rawpy reference ISP pipeline outputs."""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from skimage.color import rgb2lab as _sk_rgb2lab
    from skimage.metrics import structural_similarity as _sk_ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def load_image_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float64) / 255.0


def rgb_to_lab_approx(rgb):
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    X = linear[:,:,0] * 0.4124564 + linear[:,:,1] * 0.3575761 + linear[:,:,2] * 0.1804375
    Y = linear[:,:,0] * 0.2126729 + linear[:,:,1] * 0.7151522 + linear[:,:,2] * 0.0721750
    Z = linear[:,:,0] * 0.0193339 + linear[:,:,1] * 0.1191920 + linear[:,:,2] * 0.9503041
    X, Y, Z = X / 0.95047, Y / 1.0, Z / 1.08883
    def f(t):
        return np.where(t > 0.008856, t ** (1/3), 7.787 * t + 16/116)
    L = 116 * f(Y) - 16
    a = 500 * (f(X) - f(Y))
    b = 200 * (f(Y) - f(Z))
    return np.stack([L, a, b], axis=-1)


def rgb_to_lab(rgb):
    if HAS_SKIMAGE:
        lab = _sk_rgb2lab(rgb)
        return lab
    return rgb_to_lab_approx(rgb)


def compute_delta_e(lab1, lab2):
    diff = lab1 - lab2
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def compute_mse(img1, img2):
    return float(np.mean((img1 - img2) ** 2))


def compute_psnr(mse, max_val=1.0):
    if mse < 1e-12:
        return float("inf")
    return float(10.0 * np.log10(max_val ** 2 / mse))


def compute_ssim(img1, img2):
    if HAS_SKIMAGE:
        ssim_val = _sk_ssim(img1, img2, channel_axis=-1, data_range=1.0)
        return float(ssim_val)
    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
    num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def compute_luminance_chrominance(img):
    Y = 0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]
    Cb = (img[:,:,2] - Y) * 0.565 + 0.5
    Cr = (img[:,:,0] - Y) * 0.713 + 0.5
    return Y, Cb, Cr


def compute_zone_stats(delta_e, grid_size=8):
    h, w = delta_e.shape
    zone_h = h // grid_size
    zone_w = w // grid_size
    stats = []
    for row in range(grid_size):
        row_stats = []
        for col in range(grid_size):
            zone = delta_e[row*zone_h:(row+1)*zone_h, col*zone_w:(col+1)*zone_w]
            avg_de = float(np.mean(zone))
            max_de = float(np.max(zone))
            row_stats.append({"avg_de": avg_de, "max_de": max_de})
        stats.append(row_stats)
    return stats


def compute_color_shift(img1, img2, grid_size=8):
    h, w = img1.shape[:2]
    zone_h = h // grid_size
    zone_w = w // grid_size
    diff = img1 - img2
    shifts = []
    for row in range(grid_size):
        row_shifts = []
        for col in range(grid_size):
            zone_diff = diff[row*zone_h:(row+1)*zone_h, col*zone_w:(col+1)*zone_w]
            mean_diff = np.mean(zone_diff, axis=(0, 1))
            row_shifts.append(mean_diff)
        shifts.append(row_shifts)
    return shifts


def compare_pair(name_a, name_b, img_a, img_b, output_dir, basename):
    h, w = img_a.shape[:2]
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (w, h), interpolation=cv2.INTER_LINEAR)

    diff_rgb = np.abs(img_a - img_b)
    diff_r = diff_rgb[:,:,0]
    diff_g = diff_rgb[:,:,1]
    diff_b = diff_rgb[:,:,2]

    lab_a = rgb_to_lab(img_a)
    lab_b = rgb_to_lab(img_b)
    delta_e = compute_delta_e(lab_a, lab_b)

    lum_a, cb_a, cr_a = compute_luminance_chrominance(img_a)
    lum_b, cb_b, cr_b = compute_luminance_chrominance(img_b)
    lum_diff = np.abs(lum_a - lum_b)
    chrom_diff = np.sqrt((cb_a - cb_b) ** 2 + (cr_a - cr_b) ** 2)

    mse = compute_mse(img_a, img_b)
    psnr = compute_psnr(mse)
    ssim = compute_ssim(img_a, img_b)
    avg_de = float(np.mean(delta_e))
    max_de = float(np.max(delta_e))
    p95_de = float(np.percentile(delta_e, 95))

    avg_lum_diff = float(np.mean(lum_diff))
    avg_chrom_diff = float(np.mean(chrom_diff))
    avg_r_diff = float(np.mean(diff_r))
    avg_g_diff = float(np.mean(diff_g))
    avg_b_diff = float(np.mean(diff_b))

    zone_stats = compute_zone_stats(delta_e, grid_size=8)
    color_shifts = compute_color_shift(img_a, img_b, grid_size=8)

    return {
        "name_a": name_a,
        "name_b": name_b,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
        "avg_de": avg_de,
        "max_de": max_de,
        "p95_de": p95_de,
        "avg_lum_diff": avg_lum_diff,
        "avg_chrom_diff": avg_chrom_diff,
        "avg_r_diff": avg_r_diff,
        "avg_g_diff": avg_g_diff,
        "avg_b_diff": avg_b_diff,
        "zone_stats": zone_stats,
        "color_shifts": color_shifts,
    }


def print_zone_table(zone_stats, grid_size=8):
    header = "Zone |" + "|".join(f"  Col {c:>2} " for c in range(grid_size))
    print(header)
    print("-" * len(header))
    for row in range(grid_size):
        cells = []
        for col in range(grid_size):
            avg = zone_stats[row][col]["avg_de"]
            cells.append(f"{avg:6.2f}")
        print(f" R{row:>2} |" + "|".join(f" {c:>6s} " for c in cells))


def print_color_shift_table(color_shifts, grid_size=8):
    header = "Zone |" + "|".join(f"  Col {c:>2}         " for c in range(grid_size))
    print(header)
    print("-" * len(header))
    for row in range(grid_size):
        cells = []
        for col in range(grid_size):
            s = color_shifts[row][col]
            cells.append(f"({s[0]:+.2f},{s[1]:+.2f},{s[2]:+.2f})")
        print(f" R{row:>2} |" + "|".join(f" {c:>18s} " for c in cells))


def print_report(results, basename):
    print(f"\n{'='*70}")
    print(f"  ISP Pipeline Comparison Report: {basename}")
    print(f"{'='*70}")

    for r in results:
        a = r["name_a"]
        b = r["name_b"]
        print(f"\n--- {a} vs {b} ---")
        print(f"  {'Metric':<25s} {'Value':>12s}")
        print(f"  {'-'*37}")
        print(f"  {'MSE':<25s} {r['mse']:>12.6f}")
        print(f"  {'PSNR (dB)':<25s} {r['psnr']:>12.2f}")
        print(f"  {'SSIM':<25s} {r['ssim']:>12.4f}")
        print(f"  {'Average ΔE':<25s} {r['avg_de']:>12.2f}")
        print(f"  {'Max ΔE':<25s} {r['max_de']:>12.2f}")
        print(f"  {'95th percentile ΔE':<25s} {r['p95_de']:>12.2f}")
        print(f"  {'Avg luminance diff':<25s} {r['avg_lum_diff']:>12.4f}")
        print(f"  {'Avg chrominance diff':<25s} {r['avg_chrom_diff']:>12.4f}")
        print(f"  {'Avg R diff':<25s} {r['avg_r_diff']:>12.4f}")
        print(f"  {'Avg G diff':<25s} {r['avg_g_diff']:>12.4f}")
        print(f"  {'Avg B diff':<25s} {r['avg_b_diff']:>12.4f}")

        overall_shift = np.mean([r["color_shifts"][i][j]
                                 for i in range(8) for j in range(8)], axis=0)
        print(f"\n  Overall color shift (R, G, B): ({overall_shift[0]:+.4f}, {overall_shift[1]:+.4f}, {overall_shift[2]:+.4f})")

        print(f"\n  Zone Average ΔE (8x8 grid):")
        print_zone_table(r["zone_stats"])

        print(f"\n  Zone Color Shift (ΔR, ΔG, ΔB) (8x8 grid):")
        print_color_shift_table(r["color_shifts"])


def find_stage_images(stage_dir, basename, label):
    if not os.path.isdir(stage_dir):
        return {}
    prefix = f"{basename}_{label}_"
    result = {}
    for filename in os.listdir(stage_dir):
        if not filename.startswith(prefix) or not filename.endswith(".png"):
            continue
        stage = filename[len(prefix):-4]
        result[stage] = os.path.join(stage_dir, filename)
    return result


def compare_stage_images(stage_dir, basename, output_dir=None, psnr_threshold=35.0, ssim_threshold=0.98):
    numpy_stages = find_stage_images(stage_dir, basename, "numpy")
    torch_stages = find_stage_images(stage_dir, basename, "torch")
    common = [stage for stage in numpy_stages.keys() if stage in torch_stages]
    if not common:
        return []

    rows = []
    for stage in common:
        img_numpy = load_image_rgb(numpy_stages[stage])
        img_torch = load_image_rgb(torch_stages[stage])
        result = compare_pair(f"numpy_{stage}", f"torch_{stage}", img_numpy, img_torch, output_dir, basename)
        rows.append({
            "stage": stage,
            "psnr": result["psnr"],
            "ssim": result["ssim"],
            "avg_de": result["avg_de"],
            "p95_de": result["p95_de"],
            "failed": result["psnr"] < psnr_threshold or result["ssim"] < ssim_threshold,
        })
    return rows


def print_stage_report(rows):
    if not rows:
        print("\nNo stage images found for module-level comparison.")
        return
    print("\n--- NumPy vs Torch Stage Comparison ---")
    print(f"  {'Stage':<22s} {'PSNR':>8s} {'SSIM':>8s} {'Avg ΔE':>8s} {'P95 ΔE':>8s}")
    print(f"  {'-'*60}")
    first_failed = None
    for row in rows:
        marker = " *" if row["failed"] else ""
        print(f"  {row['stage']:<22s} {row['psnr']:>8.2f} {row['ssim']:>8.4f} "
              f"{row['avg_de']:>8.2f} {row['p95_de']:>8.2f}{marker}")
        if row["failed"] and first_failed is None:
            first_failed = row
    if first_failed is not None:
        print(f"\n  First stage above threshold: {first_failed['stage']}")


def main():
    parser = argparse.ArgumentParser(description="Pixel-level color comparison for ISP pipeline outputs")
    parser.add_argument("--input", type=str, required=True,
                        help="RAW image path (e.g., data/sample_canon.cr2). "
                             "Basename is used to find output images.")
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="Directory containing pipeline outputs and where comparison results are saved")
    parser.add_argument("--stage-dir", type=str, default=None,
                        help="Optional directory containing {basename}_{numpy|torch}_{stage}.png stage images")
    args = parser.parse_args()

    basename = os.path.splitext(os.path.basename(args.input))[0]
    output_dir = os.path.abspath(args.output_dir)
    stage_dir = os.path.abspath(args.stage_dir) if args.stage_dir else os.path.join(output_dir, "stages")

    numpy_path = os.path.join(output_dir, f"{basename}_numpy.png")
    torch_path = os.path.join(output_dir, f"{basename}_torch.png")
    reference_path = os.path.join(output_dir, f"{basename}_reference.png")

    missing = []
    for label, p in [("numpy", numpy_path), ("torch", torch_path), ("reference", reference_path)]:
        if not os.path.isfile(p):
            missing.append((label, p))

    if missing:
        print("ERROR: Missing output images:")
        for label, p in missing:
            print(f"  {label}: {p}")
        print("\nPlease run the ISP pipelines first to generate output images.")
        sys.exit(1)

    print(f"Loading images for '{basename}'...")
    img_numpy = load_image_rgb(numpy_path)
    img_torch = load_image_rgb(torch_path)
    img_reference = load_image_rgb(reference_path)

    print(f"  numpy:     {img_numpy.shape}")
    print(f"  torch:     {img_torch.shape}")
    print(f"  reference: {img_reference.shape}")

    results = []

    print("\nComparing numpy vs reference...")
    results.append(compare_pair("numpy", "reference", img_numpy, img_reference, output_dir, basename))

    print("Comparing torch vs reference...")
    results.append(compare_pair("torch", "reference", img_torch, img_reference, output_dir, basename))

    print("Comparing numpy vs torch...")
    results.append(compare_pair("numpy", "torch", img_numpy, img_torch, output_dir, basename))

    print_report(results, basename)
    stage_rows = compare_stage_images(stage_dir, basename)
    print_stage_report(stage_rows)


if __name__ == "__main__":
    main()
