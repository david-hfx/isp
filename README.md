# ISP Pipeline Simulator

模块化 ISP（Image Signal Processor）模拟器，支持 FE/BE/PE 三段式架构，包含功耗和热模型。

## 核心特性

- **FE/BE/PE 三段式架构**：参考海思麒麟、高通 Snapdragon ISP 设计
- **模块化 pipeline**：可配置模块（BLC、LSC、Demosaic、AWB、CCM、Gamma、Sharpen）
- **多种算法实现**：
  - Demosaic：Bilinear / Edge-aware
  - RAW 降噪：NLM / Bilateral / Guided
  - 锐化：Convolution / USM
- **3A 统计系统**：AE/WB/AF 统计与白点检测 AWB
- **多帧处理**：HDR 直方图融合、MFNRC 多帧降噪
- **硬件模型**：带宽统计、功耗估算、热响应模拟
- **PyTorch 支持**：GPU 加速、FLOPs 统计
- **多场景 profile**：预览、夜景、HDR、视频
- **执行追踪**：模块耗时、带宽、功耗、温度、DVFS 状态

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行测试（36个）
pytest tests/ -v

# 运行示例
python examples/basic_pipeline.py
python examples/scene_simulation.py
python examples/thermal_profile.py

# 运行轻量性能基准
python examples/benchmark_pipeline.py --scene preview --resolution 720p --iterations 3
```

## 项目结构

```
isp/
├── src/isp/
│   ├── pipeline.py           # 主流水线
│   ├── pipeline_torch.py    # PyTorch 版本
│   └── modules/
│       ├── __init__.py
│       ├── fe/               # FE 前端模块
│       │   ├── __init__.py
│       │   ├── blc.py        # 黑电平校正
│       │   ├── lsc.py        # 镜头阴影校正
│       │   └── stat_3a.py    # 3A统计 (AE/WB/AF)
│       ├── be/               # BE 后端模块
│       │   ├── __init__.py
│       │   ├── raw_nr.py     # RAW域降噪
│       │   ├── yuv_denoise.py # YUV域时域降噪
│       │   ├── demosaic.py   # 去马赛克
│       │   ├── awb.py        # 自动白平衡
│       │   ├── ccm.py        # 色彩校正矩阵
│       │   ├── gamma.py      # 伽马校正
│       │   └── sharpen.py    # 锐化
│       └── pe/               # PE 后处理模块
│           ├── __init__.py
│           ├── hdr.py        # HDR融合
│           ├── mfnrc.py      # 多帧降噪
│           ├── scale.py      # 缩放
│           └── output.py      # 输出格式化
├── tests/                    # 单元测试
├── configs/                  # YAML 配置
├── docs/                     # 文档
│   ├── isppipeline.md        # 数据流详解
│   └── isp_architecture.md   # 架构设计文档
└── examples/                # 示例
```

## ISP Pipeline 数据流

```
RAW (Bayer) → FE → BE → PE → Output

FE (Front-End):   BLC → LSC → 3A统计
BE (Back-End):    RAWNR → Demosaic → YUVDenoise → AWB → CCM → Gamma → Sharpen
PE (Post-Engine): HDR → MFNRC → Scale → Output
```

## 配置说明

编辑 `configs/default.yaml` 可配置：
- 分辨率 / FPS / Bit depth
- 各模块算法开关
- 功耗系数 (alpha/beta)
- 热阈值 (T_threshold, Rth, tau)
- PE 输出链路和 thermal-aware 降级策略

## 模块列表

| 阶段 | 模块 | 功能 |
|------|------|------|
| **FE** | AEStat/WBStat/AFStat | 3A 统计 |
| **FE** | BLC/LSC | 黑电平、镜头阴影校正 |
| **BE** | RAWNR | RAW 域 NLM/Bilateral/Guided 降噪 |
| **BE** | YUVDenoise | YUV 域时域降噪（带运动检测） |
| **BE** | Demosaic | Bilinear/Edge-aware 去马赛克 |
| **BE** | AWB | 白点检测自动白平衡 |
| **BE** | CCM/Gamma/Sharpen | 色彩校正、伽马、锐化 |
| **PE** | HDRFusion | 直方图分析 HDR 融合 |
| **PE** | MFNRC | 多帧降噪（时域+空域） |
| **PE** | Scale | 图像缩放 |
| **PE** | Output | YUV420/RGB 输出 |

## 测试

```bash
# 运行全部测试
pytest tests/ -v

# 运行特定测试
pytest tests/test_new_modules.py -v
```
