"""Basic ISP pipeline example.

这个脚本是最适合初学者的入口：
1. 生成一张假的 Bayer RAW 图像。
2. 送入 `ISPipeline.run()`。
3. 观察输出 RGB，以及可选的逐模块 trace。

RAW 看起来只是一个二维数组，但它并不是灰度图；每个像素只记录
R/G/B 其中一种颜色。ISP pipeline 的核心任务，就是把这个二维
Bayer 数据逐步校正、去马赛克、调色，最终变成可显示的 RGB 图像。
"""

import argparse

import numpy as np

from isp.pipeline import ISPipeline


def generate_test_raw(H=1080, W=1920, bit_depth=10, pattern="RGGB"):
    """Generate synthetic Bayer RAW for testing.

    真实 sensor 输出通常是 10/12/14 bit。这里用较亮的基础电平加少量
    随机噪声，模拟“有光照但不饱和”的 RAW 输入。
    """
    np.random.seed(42)
    max_val = (1 << bit_depth) - 1
    raw = np.random.randint(0, max_val // 4, (H, W), dtype=np.uint16)
    raw = raw + (max_val // 2)
    return np.clip(raw, 0, max_val).astype(np.uint16)


def print_trace(pipeline):
    """Print a beginner-friendly summary of module execution.

    Trace 可以回答三个学习问题：
    - 数据在哪个阶段从 RAW 变成 RGB？
    - 哪些模块更耗算力和带宽？
    - 当前帧估算功耗和温度是多少？
    """
    stats = pipeline.stats()
    print("\n=== Module Trace ===")
    print(f"{'Stage':<5} {'Module':<16} {'Out shape':<18} {'Range':<17} {'Ops':>10} {'Bytes':>10} {'Power':>9}")
    print("-" * 94)
    for event in stats["trace"]:
        out_shape = str(event["output_shape"])
        out_range = event["output_range"]
        if out_range is None:
            range_text = "-"
        else:
            range_text = f"{out_range[0]:.3f}..{out_range[1]:.3f}"
        skipped = " (skip)" if event["skipped"] else ""
        print(
            f"{event['stage']:<5} {event['name'] + skipped:<16} {out_shape:<18} "
            f"{range_text:<17} {event['ops_per_frame']:>10,d} "
            f"{event['bytes_per_frame']:>10,d} {event['avg_power_mw']:>8.2f}mW"
        )

    print("\n=== Frame Resource Summary ===")
    print(f"Frame ops:          {stats['frame_ops']:,}")
    print(f"Frame bandwidth:    {stats['frame_bandwidth_bytes']:,} bytes/frame")
    print(f"Bandwidth rate:     {stats['bandwidth_mb_s']:.2f} MB/s")
    print(f"Average power:      {stats['frame_power_mw_avg']:.2f} mW")
    print(f"Frame energy:       {stats['frame_energy_mj']:.4f} mJ")
    print(f"Temperature:        {stats['temperature_c']:.2f} C")
    print(f"DVFS:               {stats['dvfs']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print beginner-friendly per-module shape/range/resource trace.",
    )
    args = parser.parse_args()

    print("=== Basic ISP Pipeline Demo ===")
    print("Learning goal: RAW(Bayer) -> FE -> BE -> RGB, and observe module cost.")

    pipeline = ISPipeline.from_yaml("configs/default.yaml")
    print(f"Resolution: {pipeline.cfg.get('isp', {}).get('resolution')}")
    print(f"Bit depth: {pipeline.cfg.get('isp', {}).get('bit_depth')}")
    print(f"Bayer pattern: {pipeline.cfg.get('isp', {}).get('bayer_pattern')}")

    raw = generate_test_raw(args.height, args.width)
    print(f"\nInput RAW shape: {raw.shape}, dtype: {raw.dtype}")

    rgb = pipeline.run(raw)
    print(f"Output RGB shape: {rgb.shape}, dtype: {rgb.dtype}")
    print(f"Output range: [{rgb.min():.3f}, {rgb.max():.3f}]")
    if args.show_trace:
        print_trace(pipeline)

    assert rgb.shape == (args.height, args.width, 3), "Shape mismatch"
    assert not np.isnan(rgb).any(), "NaN detected"
    assert 0 <= rgb.min() and rgb.max() <= 1, "Range out of [0,1]"

    print("\nPipeline test PASSED")


if __name__ == "__main__":
    main()
