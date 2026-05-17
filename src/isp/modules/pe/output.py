"""Output（输出格式化）模块.

功能说明：
- ISP 最终输出通常是 YUV 格式（YUV420 NV12/NV21）
- 或者 RGB888/RGB10
- 本模块负责将处理完成的 RGB 图像转换为目标格式

格式说明：
1. YUV420 NV12：
   - Y 平面：H × W（亮度）
   - UV 交错：H/2 × W/2 × 2（色度，U 和 V 交错存储）
   - 格式：YYYYYYYY UVUV

2. YUV420 NV21：
   - Y 平面：H × W
   - VU 交错：H/2 × W/2 × 2（V 和 U 交错存储）
   - 格式：YYYYYYYY VUVU

3. RGB888：
   - 24bit 每像素
   - R:8bit, G:8bit, B:8bit

4. RGB10：
   - 30bit 每像素（用于 HDR）
   - R:10bit, G:10bit, B:10bit

输出：
- 输入：RGB (H, W, 3)，float32 [0, 1]
- 输出：目标格式的图像数据
"""

import numpy as np
import cv2


class Output:
    """输出格式化（Output Formatting）模块.

    将处理完成的 RGB 图像转换为目标输出格式。

    Attributes:
        format: 输出格式
               - "yuv420_nv12": YUV420 NV12
               - "yuv420_nv21": YUV420 NV21
               - "rgb888": RGB888
               - "rgb10": RGB10 (HDR)
        bit_depth: 输出位深，默认 8bit
    """

    def __init__(self, format="yuv420_nv12", bit_depth=8):
        """初始化 Output 模块.

        Args:
            format: 输出格式
            bit_depth: 输出位深
        """
        self.format = format
        self.bit_depth = bit_depth

    def rgb_to_yuv420(self, rgb):
        """将 RGB 转换为 YUV420 NV12/NV21.

        转换公式（ITU-R BT.601）：
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        U = -0.169 * R - 0.331 * G + 0.500 * B + 128
        V = 0.500 * R - 0.419 * G - 0.081 * B + 128

        Args:
            rgb: RGB 图像 (H, W, 3)，float32，值范围 [0, 1]

        Returns:
            y: Y 平面 (H, W)，uint8
            uv: UV 交错 (H/2, W/2, 2)，uint8
        """
        # RGB to YUV 转换矩阵
        rgb_uint8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

        # OpenCV 的 BGR to YUV 转换
        yuv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2YUV)

        # 分离 Y 和 UV
        Y = yuv[:, :, 0]

        # UV 下采样 2x2（取 U 和 V 的平均值）
        UV = yuv[:, :, 1:3]

        # 2x2 合并为交错格式
        H, W = Y.shape
        UV_half = np.zeros((H // 2, W // 2, 2), dtype=np.uint8)
        UV_half[:, :, 0] = UV[0::2, 0::2, 0]  # U
        UV_half[:, :, 1] = UV[0::2, 0::2, 1]  # V

        return Y, UV_half

    def __call__(self, rgb):
        """执行输出格式化.

        Args:
            rgb: RGB 图像 (H, W, 3)，float32，值范围 [0, 1]

        Returns:
            dict: 包含 format 和数据
            - format: 输出格式
            - yuv: (Y, UV) 如果是 YUV 格式
            - rgb: 如果是 RGB 格式
        """
        if self.format == "yuv420_nv12":
            Y, UV = self.rgb_to_yuv420(rgb)
            # NV12: UV 顺序是 U then V
            uv_interleaved = np.zeros((UV.shape[0], UV.shape[1] * 2), dtype=np.uint8)
            uv_interleaved[:, 0::2] = UV[:, :, 0]  # U
            uv_interleaved[:, 1::2] = UV[:, :, 1]  # V
            return {"format": self.format, "Y": Y, "UV": uv_interleaved}

        elif self.format == "yuv420_nv21":
            Y, UV = self.rgb_to_yuv420(rgb)
            # NV21: UV 顺序是 V then U
            uv_interleaved = np.zeros((UV.shape[0], UV.shape[1] * 2), dtype=np.uint8)
            uv_interleaved[:, 0::2] = UV[:, :, 1]  # V
            uv_interleaved[:, 1::2] = UV[:, :, 0]  # U
            return {"format": self.format, "Y": Y, "UV": uv_interleaved}

        elif self.format == "rgb888":
            rgb_uint8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            return {"format": self.format, "rgb": rgb_uint8}

        elif self.format == "rgb10":
            # RGB10: 转换到 10bit
            rgb_10bit = np.clip(rgb, 0, 1) * 1023
            return {"format": self.format, "rgb": rgb_10bit.astype(np.uint16)}

        else:
            raise ValueError(f"Unsupported format: {self.format}")