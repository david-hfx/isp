# AGENTS.md instructions for /Users/xuhongfei/Code/isp

## 项目定位

这是一个工程化 ISP Pipeline 模拟器。把 ISP 视为一条可配置的数据流：

```text
RAW (Bayer) -> FE -> BE -> PE -> Output
```

当前重点是保持 NumPy/OpenCV CPU 主路径稳定、Torch 后端可选、真实 RAW 示例可运行，并让功耗/带宽/热模型与 pipeline trace 绑定。资源模型使用帧级账本：模块只记录 ops/bytes/power 估算，每个输出帧结束后只推进一次 thermal step。

## 目录职责

- `src/isp/core/`：核心调度与公共结构。`pipeline.py` 是 NumPy `ISPipeline` 主实现；`config.py` 做启动校验；`trace.py` 定义 `TraceEvent`；`scheduler.py` 放模块顺序、stage 和估算常量。
- `src/isp/backends/`：非 NumPy 主后端。`torch_pipeline.py` 定义 `TorchISP`；`parity.py` 生成 NumPy/Torch 对齐配置。
- `src/isp/operators/`：算法算子真实实现。按 `raw/`、`stats/`、`color/`、`detail/`、`post/` 分域组织。
- `src/isp/models/`：`bandwidth.py`、`power.py`、`thermal.py`。
- `src/isp/io/`：真实 RAW 读取、metadata、WB、CCM、bit depth、pixel aspect 解析。
- `src/isp/utils/`：Bayer pattern 工具与图像指标。
- `src/isp/pipeline.py`、`src/isp/pipeline_torch.py`、`src/isp/modules/`：兼容 shim，只做 re-export，不放重复实现。
- `examples/`：只依赖公开 API、`isp.io` 或 `isp.backends.parity`，不要复制配置构建逻辑。
- `tests/unit/`、`tests/integration/`、`tests/parity/`、`tests/fixtures/`：按测试范围放置。

## 兼容规则

必须保持这些公开导入路径可用：

```python
from isp.pipeline import ISPipeline
from isp.pipeline_torch import TorchISP
from isp.modules import BLC, RAWNR, Demosaic
from isp.modules.fe import BLC, LSC
from isp.modules.be import RAWNR, AWB
from isp.modules.pe import HDRFusion, Output
```

新代码优先使用 canonical path：

```python
from isp.core.pipeline import ISPipeline
from isp.backends.torch_pipeline import TorchISP
from isp.operators.raw import BLC, RAWNR, Demosaic
```

迁移或新增模块时，真实实现放在 `operators/` 或对应 canonical 目录；旧 `modules/` 文件保持极简转发。

## 开发命令

```bash
# 完整测试
.venv/bin/python -m pytest tests/ -q

# Torch/parity 相关测试
.venv/bin/python -m pytest tests/parity/ -q

# Torch pipeline 单文件测试
.venv/bin/python -m pytest tests/parity/test_torch_pipeline.py -q

# 示例
.venv/bin/python examples/basic_pipeline.py
.venv/bin/python examples/benchmark_pipeline.py --scene preview --resolution 720p --iterations 1
.venv/bin/python examples/compare_metrics.py --input data/sample_canon.cr2 --output-dir outputs
```

Torch 相关测试必须使用 `.venv/bin/python`，不要假设系统 Python 已安装 `torch`。

## 代码约束

- 不提交 `outputs/`、`__pycache__/`、`.pytest_cache/`、`*.egg-info`、本地虚拟环境或临时图片。
- `data/sample.*` 是真实 RAW 示例/测试 fixture。新增大文件前先确认用途和体量。
- 不改变公开类名：`ISPipeline`、`TraceEvent`、`TorchISP`、各模块类名保持稳定。
- 不把 rawpy reference 当作严格逐像素 ground truth；它是视觉参考。NumPy/Torch parity 才是严格对齐目标。
- 新增配置字段时同步更新 `src/isp/core/config.py` 校验、README 和相关 docs。
- 性能优化优先 NumPy/OpenCV CPU 路径，避免默认引入新的重依赖。
- 修改 models 时保持单位清晰：带宽以 `bytes_per_frame` 为主，`bandwidth_mb_s` 由 FPS 派生；热模型按输出帧推进，不在每个模块后推进。

## 验收标准

提交前至少运行：

```bash
.venv/bin/python -m pytest tests/ -q
```

如果改到 Torch 后端、parity helper、real RAW 示例或 compare 工具，再运行：

```bash
.venv/bin/python -m pytest tests/parity/ -q
```
