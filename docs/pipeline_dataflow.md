# Pipeline Dataflow

主数据流：

```text
RAW (Bayer) -> FE -> BE -> PE -> Output
```

## FE

Front-End 处理 RAW 域校正与统计：

- `BLC`：黑电平校正
- `DPC`：坏点校正
- `LSC`：镜头阴影校正，支持低分辨率 gain map 插值和 Bayer 四通道增益
- `RAWAWB`：RAW 域白平衡
- `AEStat`、`WBStat`、`AFStat`、`A3AStat`：3A 统计

## BE

Back-End 处理 RAW 到 RGB 的核心图像管线：

- `RAWNR`：RAW 域 NLM / Bilateral / Guided 降噪
- `Demosaic`：Bilinear / Edge-aware
- `FalseColor`
- `AWB`
- `CCM`
- `DG`
- `GammaCorrection`
- `ChromaDenoise`
- `Sharpen`
- `ToneMapping`

BE 输出归一化 RGB float 图像。

## PE

Post-Engine 处理多帧、输出尺寸和格式：

- `HDRFusion`：多曝光帧融合
- `MFNRC`：多帧降噪
- `YUVDenoise`：YUV 时域降噪
- `Scale`
- `Output`

`ISPipeline.run(raw)` 接收单帧 Bayer RAW；`ISPipeline.run([raw0, raw1, raw2], pe_modules=["hdr", ...])` 接收多帧 HDR 输入。需要分段调试时使用 `run_be()` 和 `run_pe()`。

## Trace

每个模块生成一个 `TraceEvent`：

- 模块名和 stage
- elapsed time
- 输入/输出 shape、dtype、range
- 估算 ops
- 估算 bandwidth bytes
- power mW
- temperature 和 DVFS 状态
- thermal policy 是否跳过模块

`pipeline.trace_report()` 返回可序列化 dict 列表；`pipeline.stats()` 返回累计耗时、ops、带宽、功耗、温度和完整 trace。

## Thermal Policy

当 thermal model 进入 `low_power`，并且 `thermal_policy.enabled=true`，pipeline 会按配置关闭部分高成本模块。默认降级候选：

```text
rawnr, mfnrc, sharpen, tone_mapping
```

该策略只影响调度，不改变模块实现本身。
