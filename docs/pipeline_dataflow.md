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

学习重点：

- 输入仍是二维 Bayer RAW，shape 通常是 `(H, W)`。
- FE 尽量在 RAW 域修正 sensor 和镜头问题，因为这时还没有插值扩展成 3 通道，计算量相对更低。
- BLC/LSC/DPC 这类模块通常是“让数据更干净”，不会改变图像通道数。
- 3A 统计不一定改变图像本身，它更像是给后续曝光、白平衡、对焦算法提供测量数据。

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

学习重点：

- `Demosaic` 是形状变化最大的节点：`(H, W)` Bayer RAW 变成 `(H, W, 3)` RGB。
- RAWNR 放在 demosaic 前，是因为噪声还保持在 sensor/Bayer 结构中；但它通常更耗算力。
- AWB/CCM/Gamma 是色彩链路：白平衡先修正光源偏色，CCM 再把 sensor 色彩映射到目标色彩空间，Gamma 让亮度更适合显示。
- Sharpen 和 ToneMapping 是画质增强，高温时可以降级，因为它们影响“好不好看”多于“能不能看”。

## PE

Post-Engine 处理多帧、输出尺寸和格式：

- `HDRFusion`：多曝光帧融合
- `MFNRC`：多帧降噪
- `YUVDenoise`：YUV 时域降噪
- `Scale`
- `Output`

`ISPipeline.run(raw)` 接收单帧 Bayer RAW；`ISPipeline.run([raw0, raw1, raw2], pe_modules=["hdr", ...])` 接收多帧 HDR 输入。需要分段调试时使用 `run_be()` 和 `run_pe()`。

学习重点：

- PE 常常处理“多帧”或“输出格式”，例如 HDR/MFNRC/Scale/Output。
- 多帧模块更容易带来热问题，因为它们不仅算得多，还要读写更多帧缓存。
- Scale 降低分辨率可以明显减少后续显示/编码链路成本，是常见降热手段。

## Trace

每个模块生成一个 `TraceEvent`：

- 模块名和 stage
- elapsed time
- 输入/输出 shape、dtype、range
- 估算 `ops_per_frame`
- 估算 `bytes_per_frame` 和 `bandwidth_mb_s`
- 模块动态功耗和能量估算
- 当前 temperature 和 DVFS 状态
- thermal policy 是否跳过模块

`pipeline.trace_report()` 返回可序列化 dict 列表；`pipeline.stats()` 返回帧级 `frame_ops`、`frame_bandwidth_bytes`、`bandwidth_mb_s`、`frame_power_mw_avg`、`frame_energy_mj`、温度和完整 trace。

初学者读 trace 时建议先看三列：

1. `output_shape`：确认数据形态在哪一步发生变化。
2. `bytes_per_frame`：理解为什么高分辨率和多帧会增加带宽。
3. `avg_power_mw`：理解哪些模块是热热点。

## Thermal Policy

模块执行阶段只做资源记账，不直接推进温度。每次 `ISPipeline.run()` 完成一个输出帧后，pipeline 汇总该帧资源账本，并用 `frame_power_mw_avg` 调用一次 thermal step。HDR 多帧会累计多帧 BE 成本，但 thermal 时间仍按一个输出帧周期推进。

当 thermal model 进入 `low_power`，并且 `thermal_policy.enabled=true`，pipeline 会按配置关闭部分高成本模块。thermal model 使用 `T_high` / `T_low` hysteresis，超过高阈值进入 low power，低于低阈值恢复 performance。默认降级候选：

```text
rawnr, mfnrc, sharpen, tone_mapping
```

该策略只影响调度，不改变模块实现本身。
