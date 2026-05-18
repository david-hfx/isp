# ISP Pipeline Simulator

工程化 ISP（Image Signal Processor）模拟器，按 `FE -> BE -> PE` 三段式数据流组织，提供 NumPy/OpenCV 主路径、可选 Torch 后端、真实 RAW 示例、执行追踪、功耗/带宽/热模型和 parity 对比工具。

## 快速开始

```bash
# 安装依赖
.venv/bin/python -m pip install -r requirements.txt

# 运行完整测试
.venv/bin/python -m pytest tests/ -q

# 单帧 pipeline 示例
.venv/bin/python examples/basic_pipeline.py

# 轻量 benchmark
.venv/bin/python examples/benchmark_pipeline.py --scene preview --resolution 720p --iterations 3

# 真实 RAW 处理
.venv/bin/python examples/real_raw.py data/sample_canon.cr2
```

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

`ISPipeline.run()` 支持单帧 RAW，也支持 HDR 多帧 RAW list。`run_be()` 和 `run_pe()` 可用于分段调试。每个模块会产生 `TraceEvent`，记录耗时、shape/dtype/range、估算 ops、带宽、功耗、温度和 DVFS 状态。

## 文档

- [Architecture](docs/architecture.md)：新目录结构和兼容边界
- [Pipeline Dataflow](docs/pipeline_dataflow.md)：FE/BE/PE 数据流与 trace
- [Code Wiki](docs/code_wiki.md)：模块索引和开发约定

## 生成物

`outputs/`、`__pycache__/`、`.pytest_cache/`、`*.egg-info` 等生成物不纳入版本控制。`data/sample.*` 可作为本地测试/示例 RAW fixture，体积较大时提交前需要确认用途。
