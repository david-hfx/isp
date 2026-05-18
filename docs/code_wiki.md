# Code Wiki

## 模块索引

| 领域 | Canonical path | 兼容 path | 代表类 |
| --- | --- | --- | --- |
| RAW | `isp.operators.raw` | `isp.modules.fe` / `isp.modules.be` | `BLC`, `DPC`, `LSC`, `RAWAWB`, `RAWNR`, `Demosaic` |
| 3A Stats | `isp.operators.stats` | `isp.modules.fe.stat_3a` | `AEStat`, `WBStat`, `AFStat`, `A3AStat` |
| Color | `isp.operators.color` | `isp.modules.be` | `AWB`, `CCM`, `DG`, `GammaCorrection`, `FalseColor`, `ChromaDenoise`, `ToneMapping` |
| Detail | `isp.operators.detail` | `isp.modules.be.sharpen` | `Sharpen` |
| Post | `isp.operators.post` | `isp.modules.pe` / `isp.modules.be.yuv_denoise` | `HDRFusion`, `MFNRC`, `YUVDenoise`, `Scale`, `Output` |
| Core | `isp.core` | `isp.pipeline` | `ISPipeline`, `TraceEvent` |
| Torch | `isp.backends.torch_pipeline` | `isp.pipeline_torch` | `TorchISP` |
| RAW IO | `isp.io.raw_loader` | none | `RawMetadata`, `load_raw_metadata` |

## 添加新算子

1. 把真实实现放入 `src/isp/operators/<domain>/`。
2. 从对应 `operators/<domain>/__init__.py` 导出。
3. 如果属于旧公开 API，给 `src/isp/modules/...` 增加极简 re-export shim。
4. 在 `src/isp/core/pipeline.py` 中实例化模块，在 `src/isp/core/scheduler.py` 中补充调度顺序和估算常量。
5. 在 `tests/unit/` 增加算子测试；如果影响 pipeline 行为，在 `tests/integration/` 或 `tests/parity/` 增加覆盖。
6. 更新 README、`docs/architecture.md` 或 `docs/pipeline_dataflow.md`。

## Torch / NumPy Parity

`isp.backends.parity.build_real_raw_config()` 是 real RAW 示例和 parity 测试共用的配置构建入口。不要在 example 或测试里复制一份 NumPy/Torch 配置逻辑。

Parity mode 默认关闭当前差异较大的近似模块，例如 `rawnr`、`false_color`、`chroma_denoise` 和 `sharpen`，先对齐基础链路：

```text
BLC -> DPC -> LSC -> RAWAWB -> Demosaic -> AWB -> CCM -> DG -> Gamma -> ToneMapping
```

rawpy reference 只作为视觉参考，不作为严格逐像素 CI 门槛。

## 测试命令

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest tests/parity/ -q
```

测试当前覆盖旧 import path、新 canonical path、端到端 pipeline、Torch parity 行为、配置 helper 和示例 smoke。
