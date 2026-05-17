import numpy as np


class DPC:
    def __init__(self, threshold=50, dead_pixels=None, pattern="RGGB"):
        if pattern not in ("RGGB", "GRBG", "GBRG", "BGGR"):
            raise ValueError(f"Unsupported Bayer pattern: {pattern}")
        self.threshold = threshold
        self.dead_pixels = dead_pixels or []
        self.pattern = pattern

    def __call__(self, raw):
        result = raw.copy()
        H, W = raw.shape
        padded = np.pad(raw, 2, mode="reflect")

        shifts = [
            (-2, -2), (-2, 0), (-2, 2),
            (0, -2),           (0, 2),
            (2, -2),  (2, 0),  (2, 2),
        ]

        neighbors = np.stack(
            [padded[2 + dr:2 + dr + H, 2 + dc:2 + dc + W] for dr, dc in shifts],
            axis=-1,
        )

        n = neighbors.shape[-1]
        mid = n // 2
        partitioned = np.partition(neighbors, mid, axis=-1)
        median = partitioned[..., mid].astype(np.float64)
        if n % 2 == 0:
            median = (partitioned[..., mid - 1].astype(np.float64) + median) / 2.0

        if np.issubdtype(raw.dtype, np.integer):
            median = np.round(median).astype(raw.dtype)

        diff = np.abs(raw.astype(np.float64) - median.astype(np.float64))
        dead_mask = diff > self.threshold
        result[dead_mask] = median[dead_mask]

        for r, c in self.dead_pixels:
            if 0 <= r < H and 0 <= c < W:
                result[r, c] = median[r, c]

        return result
