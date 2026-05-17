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


def make_delta_e_heatmap(delta_e, max_val=None):
    if max_val is None:
        max_val = max(np.percentile(delta_e, 99), 1.0)
    norm = np.clip(delta_e / max_val, 0, 1)
    norm_uint8 = (norm * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return heatmap_rgb


def make_channel_diff_image(diff, max_val=None):
    if max_val is None:
        max_val = max(np.percentile(np.abs(diff), 99), 0.01)
    norm = np.clip(diff / max_val * 0.5 + 0.5, 0, 1)
    return norm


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


def save_rgb_image(rgb, path):
    rgb_uint8 = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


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

    de_heatmap = make_delta_e_heatmap(delta_e)
    prefix = f"compare_{basename}_{name_a}_vs_{name_b}"
    save_rgb_image(de_heatmap, os.path.join(output_dir, f"{prefix}_delta_e.png"))

    r_vis = make_channel_diff_image(diff_r)
    g_vis = make_channel_diff_image(diff_g)
    b_vis = make_channel_diff_image(diff_b)
    channel_vis = np.stack([r_vis, g_vis, b_vis], axis=-1)
    save_rgb_image(channel_vis, os.path.join(output_dir, f"{prefix}_channel_diff.png"))

    lum_vis = make_delta_e_heatmap(lum_diff)
    save_rgb_image(lum_vis, os.path.join(output_dir, f"{prefix}_lum_diff.png"))

    chrom_vis = make_delta_e_heatmap(chrom_diff)
    save_rgb_image(chrom_vis, os.path.join(output_dir, f"{prefix}_chrom_diff.png"))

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


def main():
    parser = argparse.ArgumentParser(description="Pixel-level color comparison for ISP pipeline outputs")
    parser.add_argument("--input", type=str, required=True,
                        help="RAW image path (e.g., data/sample_canon.cr2). "
                             "Basename is used to find output images.")
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="Directory containing pipeline outputs and where comparison results are saved")
    args = parser.parse_args()

    basename = os.path.splitext(os.path.basename(args.input))[0]
    output_dir = os.path.abspath(args.output_dir)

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

    print(f"\nComparison heatmaps saved to: {output_dir}/")
    print("  - compare_{basename}_{a}_vs_{b}_delta_e.png    (ΔE heatmap)")
    print("  - compare_{basename}_{a}_vs_{b}_channel_diff.png (R/G/B channel diff)")
    print("  - compare_{basename}_{a}_vs_{b}_lum_diff.png     (luminance diff heatmap)")
    print("  - compare_{basename}_{a}_vs_{b}_chrom_diff.png   (chrominance diff heatmap)")


if __name__ == "__main__":
    main()
