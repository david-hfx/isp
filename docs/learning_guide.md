# ISP Pipeline Learning Guide

这份文档按“先跑起来，再理解”的方式组织。你不需要先懂所有算法；先观察数据怎么流动，再回头看每个模块为什么存在。

## 1. 先看一帧 RAW 如何变成 RGB

运行：

```bash
.venv/bin/python examples/basic_pipeline.py --height 32 --width 32 --show-trace
```

重点观察：

- 输入 RAW shape 是 `(H, W)`，只有一个通道。
- `demosaic` 后输出 shape 变成 `(H, W, 3)`。
- `range` 会从 sensor 码值逐步变成 `[0, 1]` 的浮点 RGB。
- `ops_per_frame` 和 `bytes_per_frame` 可以帮助你判断哪个模块更重。

学习问题：

- 为什么 RAW 不是普通灰度图？
- 哪一步真正把 Bayer RAW 变成 RGB？
- 哪些模块在 RAW 域，哪些模块在 RGB 域？

## 2. 理解 FE / BE / PE 三段式

```text
RAW -> FE -> BE -> PE -> Output
```

- FE：Front-End，离 sensor 最近，负责黑电平、坏点、镜头阴影、3A 统计。
- BE：Back-End，核心画质链路，负责降噪、去马赛克、白平衡、色彩、gamma、锐化。
- PE：Post-Engine，偏后处理，负责 HDR、多帧降噪、缩放和输出格式。

这种分层的好处是：不同阶段处理的数据形态不同，热和性能优化手段也不同。

## 3. 看 trace，而不是只看最终图片

`pipeline.stats()["trace"]` 是学习 ISP 的窗口。一个模块 trace 包含：

- `stage`：FE/BE/PE。
- `input_shape` / `output_shape`：数据形状如何变化。
- `input_range` / `output_range`：数值范围如何变化。
- `ops_per_frame`：估算每帧计算量。
- `bytes_per_frame`：估算每帧内存访问量。
- `avg_power_mw`：该模块的动态功耗估算。
- `skipped`：是否因为 thermal policy 被跳过。

注意：这些资源数据是教学估算，用来比较模块相对成本，不用于预测真实手机芯片功耗。

## 4. 理解热问题

运行：

```bash
.venv/bin/python examples/thermal_profile.py
```

观察：

- preview 通常功耗较低，但持续运行。
- night 因为 RAWNR/MFNRC 更重，平均功耗更高。
- HDR 因为多帧融合，短时间峰值更高。
- video 因为连续运行，温度会累积。

热问题本质是平均功耗和散热能力之间的平衡。温度不是单帧决定的，而是持续功耗随时间积累的结果。

## 5. 高温时可以做什么

常见手段按对画质/体验影响从小到大排列：

1. 降低高成本模块强度，例如 RAWNR、MFNRC、sharpen。
2. 关闭部分后处理，例如 tone mapping 或 false color。
3. 降低输出分辨率或预览分辨率。
4. 降低 FPS。
5. 切换到更轻量的场景 profile。

这个仓库的默认 thermal policy 会优先跳过：

```text
rawnr, mfnrc, sharpen, tone_mapping
```

原因是这些模块通常计算/带宽成本高，而且降级后图像仍能保持基本可用。

## 6. 用真实 RAW 对比

运行：

```bash
.venv/bin/python examples/real_raw.py data/sample_canon.cr2
.venv/bin/python examples/compare_metrics.py --input data/sample_canon.cr2 --output-dir outputs
```

你会看到 NumPy/Torch/reference 三路输出。rawpy reference 不是绝对真值，它有自己的 demosaic、色彩和 tone 策略；这个项目更关注 pipeline 结构和相对行为。
