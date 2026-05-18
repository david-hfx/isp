"""CCM (Color Correction Matrix) 色彩校正矩阵模块.

功能说明：
- 相机 sensor 的 R/G/B 响应曲线与人眼的并不完全一致
- CCM（色彩校正矩阵）通过线性变换将 sensor 的原始色彩映射到目标色彩空间（如 sRGB）
- 这是一个 3x3 矩阵，对每个像素进行线性变换

原理：
对于每个像素 [R, G, B]（行向量），乘以 CCM 矩阵：

[R']   [m11 m12 m13]   [R]
[G'] = [m21 m22 m23] * [G]
[B']   [m31 m32 m33]   [B]

等价于：output = input @ CCM.T（因为 NumPy 矩阵乘法规则）

注意：
- CCM 通常由相机标定得到，不同 sensor 不同镜头都不同
- 单位矩阵表示不做色彩校正
"""

import numpy as np


class CCM:
    """色彩校正矩阵（Color Correction Matrix）.

    通过 3x3 矩阵对 RGB 像素进行线性色彩空间转换。

    Attributes:
        matrix: 3x3 色彩校正矩阵，类型 float32
               默认为单位矩阵（不做校正）
    """

    def __init__(self, matrix=None):
        """初始化 CCM 模块.

        Args:
            matrix: 3x3 矩阵，可选
                   传入 None 则使用单位矩阵（直通）
        """
        if matrix is None:
            matrix = np.eye(3, dtype=np.float32)  # 3x3 单位矩阵
        self.matrix = np.array(matrix, dtype=np.float32)

    def __call__(self, img):
        """执行色彩校正.

        Args:
            img: RGB 图像，形状 (H, W, 3)，float32，值范围 [0, 1]

        Returns:
            校正后的 RGB 图像，形状类型不变

        实现细节：
            - 将图像展平为 (H*W, 3) 的 2D 数组
            - 用矩阵乘法 @ CCM.T 进行变换
            - 再 reshape 回 (H, W, 3)
        """
        H, W, _ = img.shape
        # 展平：reshape(-1, 3) 将 HxWx3 变成 (H*W, 3)
        img_flat = img.reshape(-1, 3)
        # 矩阵乘法：每行 [R,G,B] 乘以 CCM.T
        # 注意是 CCM.T（转置），因为我们用行向量约定
        result = np.dot(img_flat, self.matrix.T)
        # 恢复形状
        return result.reshape(H, W, 3)
