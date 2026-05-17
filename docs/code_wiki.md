# ISP Pipeline 模拟框架 — Code Wiki

---

## 目录

- [1. 项目概述](#1-项目概述)
- [2. 整体架构](#2-整体架构)
  - [2.1 三段式架构总览](#21-三段式架构总览)
  - [2.2 数据流全景图](#22-数据流全景图)
  - [2.3 目录结构](#23-目录结构)
- [3. 核心入口：ISPipeline](#3-核心入口ispipeline)
- [4. FE 前端模块](#4-fe-前端模块)
  - [4.1 BLC — 黑电平校正](#41-blc--黑电平校正)
  - [4.2 LSC — 镜头阴影校正](#42-lsc--镜头阴影校正)
  - [4.3 3A 统计系统](#43-3a-统计系统)
- [5. BE 后端模块](#5-be-后端模块)
  - [5.1 RAWNR — RAW 域降噪](#51-rawnr--raw-域降噪)
  - [5.2 YUVDenoise — YUV 域时域降噪](#52-yuvdenoise--yuv-域时域降噪)
  - [5.3 Demosaic — 去马赛克](#53-demosaic--去马赛克)
  - [5.4 AWB — 自动白平衡](#54-awb--自动白平衡)
  - [5.5 CCM — 色彩校正矩阵](#55-ccm--色彩校正矩阵)
  - [5.6 GammaCorrection — 伽马校正](#56-gammacorrection--伽马校正)
  - [5.7 Sharpen — 锐化](#57-sharpen--锐化)
- [6. PE 后处理模块](#6-pe-后处理模块)
  - [6.1 HDRFusion — HDR 多帧融合](#61-hdrfusion--hdr-多帧融合)
  - [6.2 MFNRC — 多帧降噪](#62-mfnrc--多帧降噪)
  - [6.3 Scale — 图像缩放](#63-scale--图像缩放)
  - [6.4 Output — 输出格式化](#64-output--输出格式化)
- [7. 功耗/热/带宽模型](#7-功耗热带宽模型)
  - [7.1 PowerModel — 功耗模型](#71-powermodel--功耗模型)
  - [7.2 BandwidthModel — 带宽模型](#72-bandwidthmodel--带宽模型)
  - [7.3 ThermalModel — 热模型](#73-thermalmodel--热模型)
  - [7.4 模型联动关系](#74-模型联动关系)
- [8. 工具模块](#8-工具模块)
  - [8.1 BayerConverter — Bayer 格式工具](#81-bayerconverter--bayer-格式工具)
- [9. PyTorch 版本](#9-pytorch-版本)
- [10. 配置系统](#10-配置系统)
- [11. 依赖关系](#11-依赖关系)
- [12. 测试体系](#12-测试体系)
- [13. 示例程序](#13-示例程序)
- [14. 项目运行方式](#14-项目运行方式)
- [15. 数据变换汇总](#15-数据变换汇总)
- [16. 关键设计决策](#16-关键设计决策)

---

## 1. 项目概述

本项目是一个 **ISP（Image Signal Processor）Pipeline 模拟框架**，用 Python + NumPy/OpenCV 实现，模拟真实手机相机 ISP 的数据处理流程。项目采用业界标准的 **FE/BE/PE 三段式架构**（参考海思麒麟、高通 Snapdragon ISP 公开资料设计），并包含功耗、带宽和热响应模型，可用于：

- 理解 ISP 各模块的功能和数据流
- 评估不同算法的功耗和性能 tradeoff
- 模拟热-算法联动，辅助 DVFS 策略设计
- ISP vs NPU offload 决策分析

**技术栈**：Python 3.14 / NumPy / OpenCV / PyTorch / SciPy / PyYAML / pytest

---

## 2. 整体架构

### 2.1 三段式架构总览

```
RAW (Bayer) → FE (Front-End) → BE (Back-End) → PE (Post-Engine) → Output
```

| 阶段 | 全称 | 核心功能 | 代表模块 |
|------|------|---------|---------|
| **FE** | Front-End 前端 | Sensor 接口、暗电流校正、3A 统计 | BLC、LSC、AEStat、WBStat、AFStat |
| **BE** | Back-End 后端 | 核心图像处理、降噪、去马赛克、色彩管线 | RAWNR、Demosaic、YUVDenoise、AWB、CCM、Gamma、Sharpen |
| **PE** | Post-Engine 后处理 | 多帧融合、HDR、后处理、输出格式化 | HDRFusion、MFNRC、Scale、Output |

### 2.2 数据流全景图

```
RAW (Bayer)         [H, W]           uint8/uint16      [0, 2^n-1]
    │
    ▼
  BLC               [H, W]           uint16             [0, max-black_level]
    │
    ▼
  LSC               [H, W]           uint16             [0, max*gain]
    │
    ▼
  RAWNR             [H, W]           uint16             [0, max]
    │
    ▼
  Demosaic          [H, W, 3]        float32            [0.0, 1.0]     ← 关键变换点
    │
    ▼
  YUVDenoise        [H, W, 3]        float32            [0.0, 1.0]
    │
    ▼
  AWB               [H, W, 3]        float32            [0.0, ~1.5]
    │
    ▼
  CCM               [H, W, 3]        float32            [0.0, ~1.5]
    │
    ▼
  Gamma             [H, W, 3]        float32            [0.0, 1.0]
    │
    ▼
  Sharpen           [H, W, 3]        float32            [0.0, 1.0]
    │
    ▼  (PE 阶段可选)
  HDRFusion         [H, W, 3]        float32            [0.0, 1.0]
    │
    ▼
  MFNRC             [H, W, 3]        float32            [0.0, 1.0]
    │
    ▼
  Scale             [H', W', 3]      float32            [0.0, 1.0]
    │
    ▼
  Output            (格式相关)        uint8/uint16       [0, 255] / [0, 1023]
```

### 2.3 目录结构

```
isp/
├── src/isp/                        # 核心源码
│   ├── __init__.py                 # 包入口，导出 ISPipeline
│   ├── pipeline.py                 # ISP Pipeline 核心类
│   ├── pipeline_torch.py           # PyTorch 版本（FLOPs 统计）
│   ├── modules/                    # ISP 处理模块
│   │   ├── __init__.py             # 统一导出所有模块
│   │   ├── fe/                     # FE 前端模块
│   │   │   ├── blc.py              # 黑电平校正
│   │   │   ├── lsc.py              # 镜头阴影校正
│   │   │   └── stat_3a.py          # 3A 统计 (AE/WB/AF)
│   │   ├── be/                     # BE 后端模块
│   │   │   ├── raw_nr.py           # RAW 域降噪
│   │   │   ├── yuv_denoise.py      # YUV 域时域降噪
│   │   │   ├── demosaic.py         # 去马赛克
│   │   │   ├── awb.py              # 自动白平衡
│   │   │   ├── ccm.py              # 色彩校正矩阵
│   │   │   ├── gamma.py            # 伽马校正
│   │   │   └── sharpen.py          # 锐化
│   │   └── pe/                     # PE 后处理模块
│   │       ├── hdr.py              # HDR 融合
│   │       ├── mfnrc.py            # 多帧降噪
│   │       ├── scale.py            # 缩放
│   │       └── output.py           # 输出格式化
│   ├── models/                     # 功耗/热/带宽模型
│   │   ├── power.py                # 功耗模型
│   │   ├── bandwidth.py            # 带宽模型
│   │   └── thermal.py              # 热模型
│   └── utils/                      # 工具模块
│       └── bayer.py                # Bayer 格式处理
├── tests/                          # 测试
│   ├── test_pipeline.py            # Pipeline 端到端测试
│   ├── test_modules.py             # 模块单元测试
│   ├── test_models.py              # 模型测试
│   └── test_new_modules.py         # 新模块测试
├── configs/
│   └── default.yaml                # 默认配置文件
├── examples/                       # 示例程序
│   ├── basic_pipeline.py           # 基础 Pipeline 示例
│   ├── scene_simulation.py         # 多场景仿真
│   └── thermal_profile.py          # 热仿真可视化
├── docs/                           # 文档
├── requirements.txt                # 依赖清单
└── AGENTS.md                       # 开发指南
```

---

## 3. 核心入口：ISPipeline

**文件**：[pipeline.py](file:///Users/xuhongfei/Code/isp/src/isp/pipeline.py)

`ISPipeline` 是整个框架的核心入口类，负责组装和调度所有 ISP 模块。

### 类签名

```python
class ISPipeline:
    def __init__(self, config=None)
    @classmethod
    def from_yaml(cls, path) -> ISPipeline
    def run(self, raw, enable_modules=None) -> np.ndarray
    def reset(self)
```

### 关键方法说明

| 方法 | 功能 | 参数 | 返回值 |
|------|------|------|--------|
| `__init__(config)` | 根据配置字典初始化所有模块 | `config`: 包含 `isp` 和 `modules` 两部分的字典 | — |
| `from_yaml(path)` | 从 YAML 文件创建 Pipeline 实例 | `path`: YAML 配置文件路径 | `ISPipeline` 实例 |
| `run(raw, enable_modules)` | 执行完整 ISP 流水线 | `raw`: Bayer RAW 图像 (H, W)；`enable_modules`: 启用的模块列表，None 表示全部 | RGB 图像 (H, W, 3)，float32，[0, 1] |
| `reset()` | 重置有状态模块（如 YUVDenoise 的帧缓冲） | — | — |

### 模块执行顺序

Pipeline 内部硬编码了模块执行顺序（不可更改）：

```python
module_order = ["blc", "lsc", "rawnr", "demosaic", "yuv_denoise", "awb", "ccm", "gamma", "sharpen"]
```

### 使用示例

```python
from src.isp.pipeline import ISPipeline

pipeline = ISPipeline.from_yaml("configs/default.yaml")
raw = ...  # Bayer RAW 图像
rgb = pipeline.run(raw)

pipeline.reset()  # 新视频序列开始时重置
```

---

## 4. FE 前端模块

FE 阶段负责 Sensor 接口处理和 3A 统计，数据格式保持 RAW 域（uint16 单通道）。

### 4.1 BLC — 黑电平校正

**文件**：[blc.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/fe/blc.py)

**功能**：减去 sensor 暗电流偏移值，使黑色像素输出为 0。

**核心公式**：`output = clip(input - black_level, 0, max_value)`

| 属性 | 说明 |
|------|------|
| `black_level` | 黑色电平值，默认 64（10bit sensor） |
| `bit_depth` | 位深度，默认 10 |
| `max_value` | 最大像素值 = 2^bit_depth - 1 |

**输入/输出**：

| | Shape | Dtype | 值范围 |
|--|-------|-------|--------|
| 输入 | (H, W) | uint8/uint16/float32 | [0, 2^n-1] |
| 输出 | (H, W) | 同输入 | [0, max_value] |

### 4.2 LSC — 镜头阴影校正

**文件**：[lsc.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/fe/lsc.py)

**功能**：通过增益图补偿镜头边缘亮度衰减。

**核心公式**：`output = clip(input * gain_map, 0, max)`

| 属性 | 说明 |
|------|------|
| `gain_map` | 增益图 (H, W)，中心 1.0，边缘 > 1.0；None 时直通 |

**注意**：当前默认 `gain_map=None`（直通模式），实际项目需从标定数据加载。

### 4.3 3A 统计系统

**文件**：[stat_3a.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/fe/stat_3a.py)

3A 统计模块从 RAW 图像中提取统计信息，**不改变图像数据**，仅供上层 3A 算法使用。

#### AEStat — 自动曝光统计

| 属性 | 说明 |
|------|------|
| `zones` | 分区网格大小，默认 8×8 |
| `bin_count` | 直方图 bin 数量，默认 256 |

**输出字典**：

| 字段 | 类型 | 说明 |
|------|------|------|
| `histogram` | ndarray (256,) | 全局亮度直方图 |
| `zone_avg` | ndarray (zones, zones) | 分区亮度均值 |
| `global_avg` | float | 全局平均亮度 |
| `zones` | int | 分区数 |

#### WBStat — 自动白平衡统计

| 属性 | 说明 |
|------|------|
| `zones` | 分区网格大小，默认 8×8 |

**调用签名**：`__call__(self, raw, pattern="RGGB")`

**输出字典**：

| 字段 | 类型 | 说明 |
|------|------|------|
| `zone_R_avg` | ndarray (zones, zones) | R 通道分区均值 |
| `zone_G_avg` | ndarray (zones, zones) | G 通道分区均值 |
| `zone_B_avg` | ndarray (zones, zones) | B 通道分区均值 |
| `global_R/G/B` | float | 各通道全局均值 |
| `zones` | int | 分区数 |

**Bayer 通道提取**：支持 RGGB / GRBG / GBRG / BGGR 四种排列，通过步长切片 `raw[r::2, c::2]` 提取 R、G1、G2、B 四个通道，G 通道取 G1/G2 均值。

#### AFStat — 自动对焦统计

| 属性 | 说明 |
|------|------|
| `zones` | 分区网格大小，默认 10×10 |

**算法**：Sobel 梯度幅值均值法 — 清晰图像梯度大，模糊图像梯度小。

**输出字典**：

| 字段 | 类型 | 说明 |
|------|------|------|
| `sharpness` | ndarray (zones, zones) | 分区锐度矩阵 |
| `global_sharpness` | float | 全局锐度 |
| `center_sharpness` | float | 中心区域锐度（用于判断对焦位置） |
| `zones` | int | 分区数 |

#### A3AStat — 3A 综合统计

整合 AE、WB、AF 三个统计模块，一次调用输出全部统计信息。

**调用签名**：`__call__(self, raw, pattern="RGGB")`

**输出字典**：`{"ae": ..., "wb": ..., "af": ...}`

---

## 5. BE 后端模块

BE 阶段是 ISP 的核心处理部分，包含降噪、去马赛克、色彩管线等关键算法。

### 5.1 RAWNR — RAW 域降噪

**文件**：[raw_nr.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/raw_nr.py)

**功能**：在 Demosaic 之前对 RAW 图像进行降噪，此时噪声尚未扩散到 RGB 三通道，降噪效果更好。

| 属性 | 说明 |
|------|------|
| `algo` | 算法类型：`"bilateral"` / `"nlm"` / `"guided"` |
| `h` | 滤波强度参数 |
| `template_window` | NLM 模板窗口大小，默认 7 |
| `search_window` | NLM 搜索窗口大小，默认 21 |

**三种算法对比**：

| 算法 | 原理 | 优点 | 缺点 | 适用场景 |
|------|------|------|------|---------|
| `bilateral` | 双边滤波：空间+亮度加权 | 保边降噪 | 噪声抑制一般 | 快速预览 |
| `nlm` | 非局部均值：搜索相似块加权 | 降噪效果好 | 计算量大 | 高 ISO 夜景 |
| `guided` | 引导滤波：线性变换模型 | 保边+高效 | 需要引导图 | 平衡场景 |

**数据类型处理**：内部先将 uint16 归一化到 uint8 处理，再还原为 uint16，保留原始 dtype。

**输入/输出**：

| | Shape | Dtype | 值范围 |
|--|-------|-------|--------|
| 输入 | (H, W) | uint8/uint16 | [0, max] |
| 输出 | (H, W) | 同输入 | [0, max] |

### 5.2 YUVDenoise — YUV 域时域降噪

**文件**：[yuv_denoise.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/yuv_denoise.py)

**功能**：在 Demosaic 之后利用多帧时间相关性进行降噪，带运动检测避免拖影。

| 属性 | 说明 |
|------|------|
| `temporal_window` | 帧缓冲窗口大小，默认 3 |
| `_frame_buffer` | 内部状态，存储历史帧 |

**算法流程**：

1. 将当前帧加入帧缓冲
2. 计算当前帧与参考帧的差值（帧差法）
3. 差值 < 阈值 → 静止区域 → 多帧平均
4. 差值 > 阈值 → 运动区域 → 使用当前帧
5. 运动掩膜经高斯模糊平滑过渡

**关键方法**：

| 方法 | 功能 |
|------|------|
| `__call__(img, frame_idx=0)` | 执行时域降噪 |
| `reset()` | 清空帧缓冲区（新场景开始时调用） |

**状态性**：此模块是有状态的，帧缓冲在连续调用中累积。新视频序列开始时需调用 `reset()`。

### 5.3 Demosaic — 去马赛克

**文件**：[demosaic.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/demosaic.py)

**功能**：将 Bayer 格式 RAW 图转换为 RGB 彩色图。**这是 Pipeline 中数据变换最大的步骤**。

| 属性 | 说明 |
|------|------|
| `pattern` | Bayer 排列模式：`"RGGB"` / `"GRBG"` / `"GBRG"` / `"BGGR"` |
| `algo` | 去马赛克算法：`"bilinear"` / `"edge_aware"` |

**两种算法对比**：

| 算法 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| `bilinear` | 周围同色像素平均 | 简单快速 | 彩色摩尔纹 |
| `edge_aware` | 沿边缘方向插值 | 减少摩尔纹 | 计算量更大 |

**关键变换**：

| | Shape | Dtype | 值范围 |
|--|-------|-------|--------|
| 输入 | (H, W) | uint8/uint16/float32 | [0, max] |
| 输出 | (H, W, 3) | float32 | [0.0, 1.0] |

**uint16 处理策略**：根据实际数据范围缩放到 [0, 255] 再转 uint8，保留相对亮度关系。

### 5.4 AWB — 自动白平衡

**文件**：[awb.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/awb.py)

**功能**：调整 R/G/B 三通道增益，消除光源色偏，使白色物体呈现白色。

| 属性 | 说明 |
|------|------|
| `mode` | 模式：`"fixed"`（固定增益）/ `"auto"`（自动计算） |
| `gain` | 三通道增益数组 (3,)，默认 [1.0, 1.0, 1.0] |
| `threshold` | 白点检测阈值，默认 0.1 |

**核心公式**：`output = input * gain`

**白点检测法算法**（`compute_gain_from_stat`）：

1. 遍历每个分区，计算 R/G 和 B/G 比率
2. 找到比率接近 1.0 的分区（白点候选）
3. 对白点候选取平均，计算增益：`R_gain = G_mean / R_mean`，`B_gain = G_mean / B_mean`
4. 增益限制在 [0.5, 3.0] 范围内

**关键方法**：

| 方法 | 功能 |
|------|------|
| `__call__(img, wb_stat=None)` | 执行白平衡；auto 模式下可传入 wb_stat 自动计算增益 |
| `compute_gain_from_stat(wb_stat)` | 根据 WB 统计计算增益 |
| `update_gain(wb_stat)` | 更新增益（用于连续处理） |

### 5.5 CCM — 色彩校正矩阵

**文件**：[ccm.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/ccm.py)

**功能**：通过 3×3 矩阵将 sensor 原始色彩映射到目标色彩空间（如 sRGB）。

**核心公式**：`output = input @ CCM.T`

| 属性 | 说明 |
|------|------|
| `matrix` | 3×3 色彩校正矩阵，默认单位矩阵（直通） |

**实现细节**：将 (H, W, 3) 展平为 (H\*W, 3)，矩阵乘法后再 reshape 回原形状。

### 5.6 GammaCorrection — 伽马校正

**文件**：[gamma.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/gamma.py)

**功能**：通过幂函数调整亮度响应曲线，使其符合人眼视觉特性和显示器标准。

**核心公式**：`output = input^(1/gamma)`

| 属性 | 说明 |
|------|------|
| `gamma` | 伽马值，默认 2.2（标准显示器 gamma） |

**效果**：gamma > 1 时暗部提亮，将 AWB/CCM 后可能超出 [0, 1] 的值映射回 [0, 1]。

### 5.7 Sharpen — 锐化

**文件**：[sharpen.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/be/sharpen.py)

**功能**：增强图像边缘，使画面更清晰。通常在降噪之后进行。

| 属性 | 说明 |
|------|------|
| `algo` | 算法：`"conv"` / `"usm"` |
| `strength` | 锐化强度，默认 1.0 |

**两种算法对比**：

| 算法 | 原理 | 公式 |
|------|------|------|
| `conv` | 锐化卷积核 | `output = conv(input, [[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]) * strength` |
| `usm` | 反锐化遮罩 | `output = input + strength * (input - GaussianBlur(input))` |

**注意**：锐化会放大噪声，输出经 clip 到 [0, 1]。

---

## 6. PE 后处理模块

PE 阶段负责多帧融合、HDR、缩放和输出格式化，这些模块不在主 Pipeline 的 `run()` 中自动执行，需单独调用。

### 6.1 HDRFusion — HDR 多帧融合

**文件**：[hdr.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/pe/hdr.py)

**功能**：融合多帧不同曝光的图像，扩展动态范围。

| 属性 | 说明 |
|------|------|
| `exposure_frames` | 曝光帧数，默认 3（欠曝/正常/过曝） |

**算法流程**：

1. 对每帧计算亮度直方图（`analyze_histogram`）
2. 分析直方图分布，判断暗部/亮部表现
3. 全局权重融合：欠曝帧暗区权重高，过曝帧亮区权重低
4. 分块融合（`local_blend`）：4×4 块，每块根据局部统计选择权重，减少接缝

**关键方法**：

| 方法 | 功能 |
|------|------|
| `analyze_histogram(img)` | 分析亮度直方图，返回 histogram/brightness/dark_ratio/bright_ratio |
| `local_blend(frames)` | 分块融合，减少接缝 |
| `__call__(frames)` | 执行 HDR 融合，输入 3 帧 RGB float32 [0,1] |

### 6.2 MFNRC — 多帧降噪

**文件**：[mfnrc.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/pe/mfnrc.py)

**功能**：结合时域和空域滤波的多帧降噪，带运动检测避免拖影。

| 属性 | 说明 |
|------|------|
| `buffer_size` | 帧缓冲大小，默认 3 |
| `spatial_strength` | 空域降噪强度（NLM h 值），默认 10 |
| `motion_threshold` | 运动检测阈值，默认 0.02 |

**算法流程**：

1. 当前帧加入帧缓冲
2. 时域降噪（`_temporal_denoise`）：多帧加权平均，参考帧权重 0.8，其他帧根据差异调整
3. 运动检测（`_detect_motion`）：帧差法 + 高斯模糊平滑
4. 运动区域使用当前帧，静止区域使用时域结果
5. 空域降噪（`_spatial_denoise`）：NLM 逐通道处理

**关键方法**：

| 方法 | 功能 |
|------|------|
| `__call__(frame, use_temporal=True)` | 执行多帧降噪 |
| `reset()` | 清空帧缓冲区 |

### 6.3 Scale — 图像缩放

**文件**：[scale.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/pe/scale.py)

**功能**：将图像缩放到目标分辨率，用于预览/视频模式。

| 属性 | 说明 |
|------|------|
| `algo` | 插值算法：`"nearest"` / `"bilinear"` / `"bicubic"` / `"lanczos"` |

**调用签名**：`__call__(self, img, target_size=None, scale_factor=None)`

- `target_size`：目标尺寸 (H_out, W_out)，优先级高于 scale_factor
- `scale_factor`：缩放因子，如 0.5 缩小一半
- 输出尺寸确保为偶数

### 6.4 Output — 输出格式化

**文件**：[output.py](file:///Users/xuhongfei/Code/isp/src/isp/modules/pe/output.py)

**功能**：将处理完成的 RGB 图像转换为目标输出格式。

| 属性 | 说明 |
|------|------|
| `format` | 输出格式 |
| `bit_depth` | 输出位深，默认 8 |

**支持格式**：

| 格式 | 说明 | 输出结构 |
|------|------|---------|
| `yuv420_nv12` | YUV420 NV12（U 先 V 后） | `{"format", "Y"(H,W), "UV"(H/2, W)}` |
| `yuv420_nv21` | YUV420 NV21（V 先 U 后） | `{"format", "Y"(H,W), "UV"(H/2, W)}` |
| `rgb888` | RGB 24bit | `{"format", "rgb"(H,W,3) uint8}` |
| `rgb10` | RGB 30bit（HDR） | `{"format", "rgb"(H,W,3) uint16}` |

**RGB→YUV 转换**：使用 ITU-R BT.601 标准，通过 OpenCV 的 `cv2.cvtColor` 实现。

---

## 7. 功耗/热/带宽模型

### 7.1 PowerModel — 功耗模型

**文件**：[power.py](file:///Users/xuhongfei/Code/isp/src/isp/models/power.py)

**功能**：基于运算量（OPS）和带宽估算各模块功耗。

**核心公式**：`power = α × OPS + β × Bandwidth × 1e6`

| 属性 | 说明 |
|------|------|
| `alpha` | 计算功耗系数，默认 1e-6（mW per OPS） |
| `beta` | 带宽功耗系数，默认 1e-9（mW per MB/s） |
| `stats` | 字典，存储每个模块的功耗统计 |

**每模块 MAC 运算量估算**（`MODULE_OPS`）：

| 模块 | 每像素 OPS | 说明 |
|------|-----------|------|
| blc | 1 | 减法 |
| lsc | 1 | 乘法 |
| demosaic | 10 | 插值 |
| denoise | 50 | NLM 搜索 |
| awb | 3 | 3 通道乘法 |
| ccm | 9 | 3×3 矩阵乘法 |
| gamma | 3 | 幂运算 |
| sharpen | 27 | 卷积核 |

**关键方法**：

| 方法 | 功能 |
|------|------|
| `calc_ops(module, H, W)` | 计算模块 MAC 运算量 |
| `calc_power(module, H, W, bandwidth)` | 计算模块功耗（mW） |
| `total_power()` | 总功耗 |
| `report()` | 生成功耗报告字符串 |
| `reset()` | 重置统计 |

### 7.2 BandwidthModel — 带宽模型

**文件**：[bandwidth.py](file:///Users/xuhongfei/Code/isp/src/isp/models/bandwidth.py)

**功能**：统计每个模块的数据传输量。

**核心公式**：`bandwidth = H × W × bytes_per_pixel × passes`

| 属性 | 说明 |
|------|------|
| `bit_depth` | 位深度，默认 10 |
| `bytes_per_pixel` | 每像素字节数，10/12/14bit 均为 2 |
| `stats` | 字典，存储每个模块的带宽统计 |

**关键方法**：

| 方法 | 功能 |
|------|------|
| `add(module, H, W, passes=1)` | 记录模块带宽，返回 bytes/帧 |
| `total()` | 总带宽 |
| `report()` | 生成带宽报告字符串 |
| `reset()` | 重置统计 |

### 7.3 ThermalModel — 热模型

**文件**：[thermal.py](file:///Users/xuhongfei/Code/isp/src/isp/models/thermal.py)

**功能**：模拟芯片温度随时间变化，基于 RC 热阻模型。

**核心公式**：`T(t) = T_ambient + P × Rth × (1 - e^(-t/τ))`

| 属性 | 说明 |
|------|------|
| `T_ambient` | 环境温度，默认 25.0°C |
| `Rth` | 热阻，默认 10.0°C/W |
| `tau` | 热时间常数，默认 60.0s |
| `T_threshold` | 温度阈值，默认 45.0°C |
| `T_current` | 当前温度 |
| `_history` | 温度历史记录 |

**关键方法**：

| 方法 | 功能 |
|------|------|
| `step(power_mw, dt)` | 模拟一步热响应，返回更新后温度 |
| `get_temperature()` | 获取当前温度 |
| `get_dvfs_target()` | 获取 DVFS 模式：`"performance"` 或 `"low_power"` |
| `get_history()` | 获取温度历史 |
| `reset()` | 重置到环境温度 |

**DVFS 逻辑**：当前温度 > T_threshold 时返回 `"low_power"`，否则返回 `"performance"`。

### 7.4 模型联动关系

三个模型协同工作，形成 **热-算法联动**：

```
BandwidthModel          PowerModel           ThermalModel
     │                      │                      │
     │  bandwidth(bytes)    │  power(mW)           │
     └──────────────────────>│                      │
                            │                      │
                            └──────────────────────>│
                                                   │
                                                   ▼
                                              温度变化 + DVFS 决策
```

**典型使用流程**：

```python
bw = BandwidthModel(bit_depth=10)
power = PowerModel(alpha=1e-6, beta=1e-9)
thermal = ThermalModel(T_ambient=25.0, Rth=10.0, tau=60.0)

for module in ["blc", "lsc", "demosaic", ...]:
    b = bw.add(module, H, W)
    p = power.calc_power(module, H, W, b)

for frame in range(frames):
    T = thermal.step(power.total_power(), dt=1/fps)
    dvfs = thermal.get_dvfs_target()
```

---

## 8. 工具模块

### 8.1 BayerConverter — Bayer 格式工具

**文件**：[bayer.py](file:///Users/xuhongfei/Code/isp/src/isp/utils/bayer.py)

**功能**：提供 Bayer RAW 与 4 通道表示之间的转换功能。

**常量**：

| 常量 | 说明 |
|------|------|
| `BAYER_PATTERNS` | 支持的模式列表：`["RGGB", "GRBG", "GBRG", "BGGR"]` |
| `CV_BAYER_CVT_CODES` | OpenCV Bayer 转换码映射表 |

**静态方法**：

| 方法 | 功能 | 输入 | 输出 |
|------|------|------|------|
| `to_4ch(raw, pattern)` | Bayer → 4 通道 | (H, W) | (H/2, W/2, 4)，通道顺序 R, G1, G2, B |
| `from_4ch(img_4ch, pattern)` | 4 通道 → Bayer | (H/2, W/2, 4) | (H, W) |
| `demosaic(raw, pattern, target)` | OpenCV 去马赛克 | (H, W) | (H, W, 3) |

---

## 9. PyTorch 版本

**文件**：[pipeline_torch.py](file:///Users/xuhongfei/Code/isp/src/isp/pipeline_torch.py)

提供基于 PyTorch 的 ISP Pipeline 实现，主要用于 **FLOPs 统计** 和 **GPU 加速**。

### 类结构

| 类 | 功能 | 对应 NumPy 模块 |
|----|------|----------------|
| `TorchBLC` | 黑电平校正 | BLC |
| `TorchCCM` | 色彩校正矩阵 | CCM |
| `TorchGamma` | 伽马校正 | GammaCorrection |
| `TorchSharpen` | 锐化（Conv/USM） | Sharpen |
| `TorchISP` | PyTorch Pipeline 主类 | ISPipeline |

### TorchISP 特有方法

| 方法 | 功能 |
|------|------|
| `forward(x)` | 前向传播：BLC → CCM → Gamma → Sharpen |
| `count_flops(H, W)` | 估算各模块 FLOPs |

**FLOPs 估算**：

| 模块 | FLOPs |
|------|-------|
| BLC | H × W × 1 |
| CCM | H × W × 9 |
| Gamma | H × W × 3 |
| Sharpen (conv) | H × W × 27 |
| Sharpen (usm) | H × W × 10 |

**注意**：PyTorch 版本输入格式为 (B, C, H, W) 的 4D 张量，与 NumPy 版本的 (H, W) / (H, W, 3) 不同。

---

## 10. 配置系统

**配置文件**：[default.yaml](file:///Users/xuhongfei/Code/isp/configs/default.yaml)

```yaml
isp:
  resolution: [1920, 1080]    # 输出分辨率
  fps: 30                     # 帧率
  bit_depth: 10               # 位深度（10/12/14）
  bayer_pattern: RGGB         # Bayer 排列模式

modules:
  blc:
    black_level: 64           # 黑电平值
    enabled: true
  lsc:
    enabled: true
  demosaic:
    enabled: true
    algo: bilinear            # bilinear / edge_aware
  awb:
    enabled: true
    gain: [1.0, 1.0, 1.0]    # R/G/B 增益
  ccm:
    enabled: true
    matrix: [[1,0,0],[0,1,0],[0,0,1]]  # 3×3 矩阵
  gamma:
    enabled: true
    value: 2.2                # 伽马值
  sharpen:
    enabled: true
    algo: conv                # conv / usm
    strength: 1.0
  denoise:
    enabled: true
    raw_algo: nlm             # nlm / bilateral / guided
    yuv_algo: temporal
    temporal_window: 3

power:
  alpha: 1e-6                 # 计算功耗系数
  beta: 1e-9                  # 带宽功耗系数

thermal:
  T_ambient: 25.0             # 环境温度 (°C)
  Rth: 10.0                   # 热阻 (°C/W)
  tau: 60.0                   # 热时间常数 (s)
  T_threshold: 45.0           # 降频阈值 (°C)
```

**加载方式**：

```python
pipeline = ISPipeline.from_yaml("configs/default.yaml")
```

---

## 11. 依赖关系

**文件**：[requirements.txt](file:///Users/xuhongfei/Code/isp/requirements.txt)

| 依赖 | 版本要求 | 用途 |
|------|---------|------|
| numpy | >= 1.24.0 | 核心数值计算 |
| opencv-python | >= 4.7.0 | 图像处理（Demosaic、降噪、缩放、色彩转换） |
| pyyaml | >= 6.0 | 配置文件解析 |
| pytest | >= 7.0.0 | 测试框架 |
| torch | >= 2.0.0 | PyTorch 版本 Pipeline |
| torchvision | >= 0.15.0 | PyTorch 视觉工具 |
| scipy | >= 1.10.0 | 科学计算 |

**模块间依赖关系图**：

```
ISPipeline
├── modules.fe.BLC          ← numpy
├── modules.fe.LSC          ← numpy
├── modules.fe.AEStat       ← numpy
├── modules.fe.WBStat       ← numpy
├── modules.fe.AFStat       ← numpy
├── modules.be.RAWNR        ← numpy, cv2
├── modules.be.YUVDenoise   ← numpy, cv2
├── modules.be.Demosaic     ← numpy, cv2
├── modules.be.AWB          ← numpy
├── modules.be.CCM          ← numpy
├── modules.be.GammaCorrection ← numpy
├── modules.be.Sharpen      ← numpy, cv2
├── modules.pe.HDRFusion    ← numpy, cv2
├── modules.pe.MFNRC        ← numpy, cv2
├── modules.pe.Scale        ← numpy, cv2
├── modules.pe.Output       ← numpy, cv2
├── models.PowerModel       ← numpy
├── models.BandwidthModel   ← numpy
├── models.ThermalModel     ← numpy
└── utils.BayerConverter    ← numpy, cv2

TorchISP
├── TorchBLC                ← torch
├── TorchCCM                ← torch, numpy
├── TorchGamma              ← torch
└── TorchSharpen            ← torch
```

---

## 12. 测试体系

### 测试文件概览

| 文件 | 测试范围 | 测试数量 |
|------|---------|---------|
| [test_pipeline.py](file:///Users/xuhongfei/Code/isp/tests/test_pipeline.py) | Pipeline 端到端 | 3 |
| [test_modules.py](file:///Users/xuhongfei/Code/isp/tests/test_modules.py) | BE 模块单元测试 | 11 |
| [test_models.py](file:///Users/xuhongfei/Code/isp/tests/test_models.py) | 功耗/热/带宽模型 | 7 |
| [test_new_modules.py](file:///Users/xuhongfei/Code/isp/tests/test_new_modules.py) | 3A/RAWNR/HDR/MFNRC/Scale/Output | 11 |

### 测试详情

**test_pipeline.py**：

| 测试函数 | 验证内容 |
|---------|---------|
| `test_pipeline_basic` | 完整流水线输出形状 (H,W,3)、dtype float32、值范围 [0,1]、无 NaN |
| `test_pipeline_enable_modules` | 部分模块启用功能 |
| `test_pipeline_different_patterns` | RGGB/GRBG/GBRG/BGGR 四种模式 |

**test_modules.py**：

| 测试函数 | 验证内容 |
|---------|---------|
| `test_blc` | BLC 减法正确性 |
| `test_lsc` | LSC 直通模式 |
| `test_lsc_with_gain` | LSC 增益校正 |
| `test_demosaic_bilinear` | Bilinear 输出形状和范围 |
| `test_demosaic_edge_aware` | Edge-aware 输出形状 |
| `test_awb` | AWB 增益乘法 |
| `test_ccm` | CCM 矩阵乘法 |
| `test_gamma` | Gamma 幂运算 |
| `test_sharpen_conv` | Conv 锐化 |
| `test_sharpen_usm` | USM 锐化 |
| `test_yuv_denoise_*` | 时域降噪 + reset |

**test_models.py**：

| 测试函数 | 验证内容 |
|---------|---------|
| `test_bandwidth_model` | 带宽计算公式正确性 |
| `test_bandwidth_model_total` | 多模块带宽累加 |
| `test_power_model` | 功耗非负 |
| `test_power_model_total` | 多模块功耗累加 |
| `test_thermal_model_step` | 温度上升 |
| `test_thermal_model_convergence` | 稳态温度收敛 |
| `test_thermal_dvfs` | DVFS 阈值触发 |
| `test_thermal_reset` | 重置到环境温度 |

**test_new_modules.py**：

| 测试函数 | 验证内容 |
|---------|---------|
| `test_ae_stat` | AE 统计输出字段和形状 |
| `test_wb_stat` | WB 统计输出字段和形状 |
| `test_af_stat` | AF 统计输出字段和形状 |
| `test_a3a_stat` | 3A 综合统计 |
| `test_awb_auto` | AWB 自动增益计算 |
| `test_raw_nr_nlm` | RAW NLM 降噪 |
| `test_raw_nr_bilateral` | RAW 双边滤波 |
| `test_hdr_fusion` | HDR 融合输出 |
| `test_mfnrc` | MFNRC 降噪 + reset |
| `test_scale` | 缩放因子和目标尺寸 |
| `test_output_yuv420` | YUV420 NV12 输出 |
| `test_output_rgb888` | RGB888 输出 |

---

## 13. 示例程序

### basic_pipeline.py

**功能**：从 YAML 配置文件创建 Pipeline，生成合成 RAW 数据，执行完整流水线。

**关键步骤**：
1. `ISPipeline.from_yaml("configs/default.yaml")` 加载配置
2. 生成 10bit 合成 Bayer RAW（随机噪声 + 基础电平）
3. `pipeline.run(raw)` 执行流水线
4. 验证输出形状、dtype、值范围

### scene_simulation.py

**功能**：多场景仿真，对比不同场景的功耗和温度表现。

**预定义场景**：

| 场景 | ISO | 功耗热点 | 预期功耗 |
|------|-----|---------|---------|
| preview | 100 | demosaic | 200 mW |
| night | 3200 | denoise | 500 mW |
| hdr | 1600 | tone_mapping/multi_frame | 400 mW |
| video | 800 | temporal_nr | 350 mW |

**输出**：表格形式展示各场景的分辨率、FPS、ISO、带宽、功耗、温度和 DVFS 状态。

### thermal_profile.py

**功能**：热仿真可视化，绘制不同场景下温度随时间的变化曲线。

**输出**：`outputs/thermal_profile.png`，包含 4 种场景的温度曲线和 45°C 热阈值线。

---

## 14. 项目运行方式

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行测试

```bash
pytest tests/ -v
```

### 运行示例

```bash
python examples/basic_pipeline.py
python examples/scene_simulation.py
python examples/thermal_profile.py
```

### 快速验证

```python
from src.isp.pipeline import ISPipeline
import numpy as np

pipeline = ISPipeline()
raw = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
rgb = pipeline.run(raw)
print(f"Output: shape={rgb.shape}, dtype={rgb.dtype}, range=[{rgb.min():.3f}, {rgb.max():.3f}]")
```

---

## 15. 数据变换汇总

| 阶段 | Shape | Dtype | 值范围 | 关键变换 |
|------|-------|-------|--------|---------|
| RAW 输入 | (H, W) | uint8/uint16 | [0, 2^n-1] | Sensor 原始输出 |
| BLC | (H, W) | 同输入 | [0, max-bl] | 减去暗电流偏移 |
| LSC | (H, W) | 同输入 | [0, max×gain] | 乘以增益图 |
| RAWNR | (H, W) | 同输入 | [0, max] | RAW 域空域降噪 |
| **Demosaic** | **(H, W, 3)** | **float32** | **[0, 1]** | **插值 + 归一化（关键变换点）** |
| YUVDenoise | (H, W, 3) | float32 | [0, 1] | 时域降噪 + 运动检测 |
| AWB | (H, W, 3) | float32 | [0, ~1.5] | R/G/B 通道增益 |
| CCM | (H, W, 3) | float32 | [0, ~1.5] | 3×3 矩阵乘法 |
| Gamma | (H, W, 3) | float32 | [0, 1] | 幂函数映射 |
| Sharpen | (H, W, 3) | float32 | [0, 1] | 卷积/USM 增强 |
| HDRFusion | (H, W, 3) | float32 | [0, 1] | 多帧加权融合 |
| MFNRC | (H, W, 3) | float32 | [0, 1] | 时域+空域降噪 |
| Scale | (H', W', 3) | float32 | [0, 1] | 图像缩放 |
| Output | (格式相关) | uint8/uint16 | [0, 255/1023] | 格式化输出 |

---

## 16. 关键设计决策

### 16.1 为什么 Demosaic 后转 float32？

1. 后续 AWB、CCM 需要浮点运算
2. 归一化到 [0, 1] 便于模块间接口统一
3. 避免不同位深度（10/12/14bit）混用问题

### 16.2 为什么 AWB/CCM 后值可能 > 1.0？

白平衡增益和 CCM 矩阵可能增强某些通道，这不是 bug，而是必要的色彩处理。Gamma 校正会将值映射回 [0, 1]。

### 16.3 为什么 PE 模块不在主 Pipeline 中？

PE 模块（HDR、MFNRC、Scale、Output）处理多帧或特殊格式，与单帧 Pipeline 的执行模式不同，需单独调用。

### 16.4 为什么 RAWNR 在 Demosaic 之前？

RAW 域降噪时噪声尚未扩散到 RGB 三通道，降噪效果更好，但只能利用当前帧信息。

### 16.5 模块统一接口设计

所有模块均实现 `__call__` 方法，使其可像函数一样调用。有状态模块（YUVDenoise、MFNRC）额外提供 `reset()` 方法。

### 16.6 已知限制

- Demosaic 对 uint16 输入需缩放到 uint8 处理，高光信息可能损失
- LSC 默认直通模式，需从标定数据加载 gain_map
- 热模型为简化 RC 模型，未考虑多热源和热耦合
