"""Bandwidth accounting for ISP modules.

初学者常把“算法复杂度”只理解为计算量，其实图像 pipeline 还非常依赖内存访问：
一张 4K 图像即使只读写一次，也会搬运大量 bytes。

本模型的主单位是 `bytes_per_frame`。如果要看每秒带宽，再用 FPS 推导：
`bandwidth_mb_s = bytes_per_frame * fps / 1e6`。
"""


class BandwidthModel:
    """Track per-module memory traffic in bytes per frame."""

    BYTES_PER_PIXEL = {8: 1, 10: 2, 12: 2, 14: 2, 16: 2}

    def __init__(self, bit_depth=10):
        self.bit_depth = bit_depth
        self.bytes_per_pixel = self.BYTES_PER_PIXEL.get(bit_depth, 2)
        self.stats = {}

    def add(self, module, H, W, passes=1):
        """Record estimated traffic for an image-sized module.

        This method is kept for compatibility with older callers.
        `passes` 可以理解为读写次数；降噪/多帧类模块通常 passes 更高。
        """
        bytes_per_frame = int(H * W * self.bytes_per_pixel * passes)
        return self.add_bytes(module, bytes_per_frame)

    def add_bytes(self, module, bytes_per_frame):
        bytes_per_frame = int(max(bytes_per_frame, 0))
        self.stats[module] = self.stats.get(module, 0) + bytes_per_frame
        return bytes_per_frame

    def bandwidth_mb_s(self, bytes_per_frame=None, fps=30):
        if bytes_per_frame is None:
            bytes_per_frame = self.total()
        return float(bytes_per_frame) * float(fps) / 1_000_000.0

    def total(self):
        return int(sum(self.stats.values()))

    def reset(self):
        self.stats = {}

    def report(self, fps=None):
        lines = []
        for module, bytes_per_frame in self.stats.items():
            line = f"{module}: {bytes_per_frame:,} bytes/frame ({bytes_per_frame/1024:.1f} KB/frame)"
            if fps is not None:
                line += f", {self.bandwidth_mb_s(bytes_per_frame, fps):.2f} MB/s"
            lines.append(line)
        total = self.total()
        total_line = f"TOTAL: {total:,} bytes/frame ({total/1024:.1f} KB/frame)"
        if fps is not None:
            total_line += f", {self.bandwidth_mb_s(total, fps):.2f} MB/s"
        lines.append(total_line)
        return "\n".join(lines)
