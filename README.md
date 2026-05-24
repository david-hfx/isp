# ISP Pipeline Simulator

工程化 ISP（Image Signal Processor）学习模拟器，按 `FE -> BE -> PE` 三段式数据流组织，提供 NumPy/OpenCV 主路径、可选 Torch 后端、真实 RAW 示例、执行追踪、功耗/带宽/热模型和 parity 对比工具。

这个项目的目标是帮助你理解两件事：

- 一张 Bayer RAW 图像如何经过 ISP pipeline 变成可显示的 RGB/YUV 图像。
- 相机持续工作导致温度升高时，工程上可以通过哪些算法降级手段控制热。

所有功耗和热数据都是教学估算模型，不代表某颗真实芯片的校准数据。

## 快速开始

```bash
# 安装依赖
.venv/bin/python -m pip install -r requirements.txt

# 运行完整测试
.venv/bin/python -m pytest tests/ -q

# 单帧 pipeline 示例
.venv/bin/python examples/basic_pipeline.py

# 打印逐模块 trace，观察 shape/range/ops/bytes/power
.venv/bin/python examples/basic_pipeline.py --height 32 --width 32 --show-trace

# 轻量 benchmark
.venv/bin/python examples/benchmark_pipeline.py --scene preview --resolution 720p --iterations 3

# 热曲线学习示例
.venv/bin/python examples/thermal_profile.py

# 真实 RAW 处理
.venv/bin/python examples/real_raw.py data/sample_canon.cr2
```

## 推荐学习路线

1. 跑 `examples/basic_pipeline.py --height 32 --width 32 --show-trace`  
   观察 RAW 输入从 `(H, W)` 变成 RGB `(H, W, 3)`，并看每个模块的资源代价。

2. 阅读 [Pipeline Dataflow](docs/pipeline_dataflow.md)  
   理解 FE 做传感器/RAW 校正，BE 做核心画质处理，PE 做多帧和输出格式。

3. 跑 `examples/thermal_profile.py`  
   对比 preview/night/hdr/video 的温升趋势，理解为什么夜景和 HDR 更容易热。

4. 阅读 [Thermal Strategy](docs/thermal_strategy.md)  
   学习高温时常见手段：降 FPS、降分辨率、关闭 RAWNR/MFNRC、降低 sharpen/tone mapping。

5. 跑 `examples/real_raw.py data/sample_canon.cr2`  
   用真实 RAW 看 NumPy/Torch/reference 三路输出差异。

## 初学者需要先知道的几个概念

- **RAW**：传感器刚读出的原始数据，通常是 10/12/14 bit，不是普通 RGB 图片。
- **Bayer**：每个像素只采 R/G/B 中一个颜色，需要 demosaic 才能得到 RGB。
- **Demosaic**：根据邻近像素插值补齐缺失颜色，是 RAW 到 RGB 的关键步骤。
- **3A**：AE 自动曝光、AWB 自动白平衡、AF 自动对焦，通常依赖统计信息。
- **DVFS**：Dynamic Voltage and Frequency Scaling，高温时降低频率/电压以减少发热。
- **Thermal policy**：温度过高时关闭或降级高成本模块，换取更低功耗。

## 公开 API

这些入口保持兼容，不应在重构中删除：

```python
from isp.pipeline import ISPipeline
from isp.pipeline_torch import TorchISP
from isp.modules import BLC, RAWNR, Demosaic, AWB, CCM, GammaCorrection
```

新的 canonical 入口用于内部实现和新代码：

```python
from isp.core.pipeline import ISPipeline
from isp.backends.torch_pipeline import TorchISP
from isp.backends.parity import build_real_raw_config
from isp.io.raw_loader import load_raw_metadata
from isp.operators.raw import BLC, RAWNR, Demosaic
```

## 目录结构

```text
src/isp/
├── core/                  # 配置校验、trace、调度常量、NumPy pipeline 主实现
├── backends/              # Torch 后端与 NumPy/Torch parity helper
├── operators/             # RAW、stats、color、detail、post 算子
├── models/                # bandwidth / power / thermal 模型
├── io/                    # real RAW 读取与 metadata 解析
├── utils/                 # Bayer 与图像指标工具
├── pipeline.py            # 兼容 shim
├── pipeline_torch.py      # 兼容 shim
└── modules/               # 旧 FE/BE/PE import path 兼容 shim
```

测试按范围拆分：

```text
tests/
├── unit/
├── integration/
├── parity/
└── fixtures/
```

示例脚本：

```text
examples/
├── basic_pipeline.py
├── benchmark_pipeline.py
├── real_raw.py
├── compare_metrics.py
└── thermal_profile.py
```

旧命令 `examples/run_real_raw.py` 和 `examples/compare_pipeline.py` 保留为薄 wrapper。

## Pipeline 数据流

```text
RAW (Bayer)
  -> FE: BLC, DPC, LSC, RAWAWB, 3A stats
  -> BE: RAWNR, Demosaic, FalseColor, AWB, CCM, DG, Gamma, ChromaDenoise, Sharpen, ToneMapping
  -> PE: HDR, MFNRC, YUVDenoise, Scale, Output
```

`ISPipeline.run()` 支持单帧 RAW，也支持 HDR 多帧 RAW list。`run_be()` 和 `run_pe()` 可用于分段调试。每个模块会产生 `TraceEvent`，记录耗时、shape/dtype/range、ops、bytes/frame、动态功耗和 DVFS 状态；每个输出帧结束后汇总帧级功耗并推进热模型一次。

## 文档

- [Architecture](docs/architecture.md)：新目录结构和兼容边界
- [Pipeline Dataflow](docs/pipeline_dataflow.md)：FE/BE/PE 数据流与 trace
- [Learning Guide](docs/learning_guide.md)：适合初学者的学习路线
- [Thermal Strategy](docs/thermal_strategy.md)：热模型和降热策略说明
- [Code Wiki](docs/code_wiki.md)：模块索引和开发约定

## 生成物

`outputs/`、`__pycache__/`、`.pytest_cache/`、`*.egg-info` 等生成物不纳入版本控制。`data/sample.*` 可作为本地测试/示例 RAW fixture，体积较大时提交前需要确认用途。
