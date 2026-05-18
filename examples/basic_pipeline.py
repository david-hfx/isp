"""Basic ISP pipeline example."""

import argparse

import numpy as np

from isp.pipeline import ISPipeline


def generate_test_raw(H=1080, W=1920, bit_depth=10, pattern="RGGB"):
    """Generate synthetic Bayer RAW for testing."""
    np.random.seed(42)
    max_val = (1 << bit_depth) - 1
    raw = np.random.randint(0, max_val // 4, (H, W), dtype=np.uint16)
    raw = raw + (max_val // 2)
    return np.clip(raw, 0, max_val).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    args = parser.parse_args()

    print("=== Basic ISP Pipeline Demo ===")

    pipeline = ISPipeline.from_yaml("configs/default.yaml")
    print(f"Resolution: {pipeline.cfg.get('isp', {}).get('resolution')}")
    print(f"Bit depth: {pipeline.cfg.get('isp', {}).get('bit_depth')}")
    print(f"Bayer pattern: {pipeline.cfg.get('isp', {}).get('bayer_pattern')}")

    raw = generate_test_raw(args.height, args.width)
    print(f"\nInput RAW shape: {raw.shape}, dtype: {raw.dtype}")

    rgb = pipeline.run(raw)
    print(f"Output RGB shape: {rgb.shape}, dtype: {rgb.dtype}")
    print(f"Output range: [{rgb.min():.3f}, {rgb.max():.3f}]")

    assert rgb.shape == (args.height, args.width, 3), "Shape mismatch"
    assert not np.isnan(rgb).any(), "NaN detected"
    assert 0 <= rgb.min() and rgb.max() <= 1, "Range out of [0,1]"

    print("\nPipeline test PASSED")


if __name__ == "__main__":
    main()
