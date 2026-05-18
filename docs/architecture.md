# Architecture

代码库按“核心调度 / 算法算子 / 后端实现 / IO / 工具文档”组织，同时保留旧公开入口。

## 分层

```text
src/isp/
├── core/
│   ├── config.py
│   ├── trace.py
│   ├── scheduler.py
│   └── pipeline.py
├── backends/
│   ├── torch_pipeline.py
│   └── parity.py
├── operators/
│   ├── raw/
│   ├── stats/
│   ├── color/
│   ├── detail/
│   └── post/
├── models/
├── io/
├── utils/
├── pipeline.py
├── pipeline_torch.py
└── modules/
```

`core.pipeline.ISPipeline` 是 NumPy/OpenCV 主实现。它负责配置读取、模块实例化、FE/BE/PE 调度、trace 记录，以及功耗/热模型推进。

`operators/` 只放算法算子。算子应尽量无全局状态；需要跨帧状态的模块，例如 `MFNRC` 和 `YUVDenoise`，必须提供 `reset()`。

`backends/torch_pipeline.py` 是可选 Torch 实现。Torch parity 的目标是先对齐 NumPy，而不是直接追 rawpy reference。

## 兼容层

这些文件是兼容 shim：

- `src/isp/pipeline.py`
- `src/isp/pipeline_torch.py`
- `src/isp/modules/**`

shim 文件只做 re-export。真实实现不要写回旧路径，避免同一个模块出现两份行为。

## 配置边界

`src/isp/core/config.py` 校验：

- Bayer pattern：`RGGB`、`GRBG`、`GBRG`、`BGGR`
- bit depth：`10`、`12`、`14`、`16`
- output format：`rgb888`、`rgb16`、`yuv420`、`yuv420_nv12`
- 分辨率、white/black level、zone 可整除性和 HDR/PE 组合

新增配置时，优先在这里补校验，避免非法配置进入 pipeline 后才以 OpenCV 或 NumPy 异常暴露。

## 生成物

`outputs/` 是运行示例和真实 RAW 工具的输出目录，不纳入版本控制。对比工具只输出指标报告；历史上的 `compare_*` 可视化图片生成逻辑已删除。
