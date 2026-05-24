# Thermal Strategy

这份文档解释 ISP 为什么会热，以及高温时有哪些工程手段。

## 1. 热从哪里来

ISP 模块消耗功耗主要来自两部分：

- 计算：例如 demosaic、RAWNR、MFNRC、sharpen 需要大量像素运算。
- 内存访问：每个模块都要读写图像，分辨率越高、pass 越多，带宽越大。

本项目用帧级资源账本估算：

```text
bytes_per_frame -> bandwidth_mb_s = bytes_per_frame * fps / 1e6
ops_per_frame   -> compute_power_mw
bytes_per_frame -> memory_power_mw
```

这不是芯片实测值，而是帮助你理解“为什么某些模块更热”的相对模型。

## 2. 温度为什么会累积

热模型使用简化 RC 模型：

```text
T_infinity = T_ambient + power_w * Rth
T_new = T_infinity - (T_infinity - T_current) * exp(-dt / tau)
```

直觉：

- `power_mw` 越高，最终平衡温度越高。
- `Rth` 越大，散热越差。
- `tau` 越大，温度变化越慢。
- 视频这类持续负载，即使单帧不重，也会慢慢把温度推高。

Pipeline 中模块只记录资源账本；每个输出帧结束后，热模型只推进一次。

## 3. DVFS 和 hysteresis

DVFS 是 Dynamic Voltage and Frequency Scaling。温度高时降低频率/电压，减少功耗。

本项目使用两个阈值：

- `T_high`：超过后进入 `low_power`。
- `T_low`：低于后恢复 `performance`。

为什么要两个阈值？如果只有一个阈值，温度在阈值附近波动时，系统会频繁开关策略。`T_high/T_low` hysteresis 可以避免这种抖动。

## 4. 为什么优先降级这些模块

默认 thermal policy：

```text
rawnr, mfnrc, sharpen, tone_mapping
```

选择原因：

- `rawnr`：RAW 域降噪昂贵，夜景高 ISO 下尤其重；降低它会增加噪声但能明显省算力。
- `mfnrc`：多帧降噪需要帧缓存和运动检测，计算与带宽都高；视频/夜景中容易成为热点。
- `sharpen`：锐化是增强细节的后处理，高温时关闭后图像会变软，但基本可用。
- `tone_mapping`：局部 tone mapping 可能较重；降级为简单曲线或关闭可降低后处理成本。

## 5. 常见热管理手段

按推荐优先级：

1. 降低高成本算法强度：RAWNR、MFNRC、sharpen。
2. 切换 fast preset：例如 fast RAWNR、简化 demosaic。
3. 减少多帧数量：HDR/MFNRC 从 3 帧降到 2 帧或单帧。
4. 降低预览分辨率：减少每帧像素数。
5. 降低 FPS：减少每秒处理帧数。
6. 降级输出格式或关闭部分后处理。

这些手段本质都是在画质、实时性和温度之间做取舍。

## 6. 如何在项目中观察

运行：

```bash
.venv/bin/python examples/basic_pipeline.py --height 32 --width 32 --show-trace
.venv/bin/python examples/thermal_profile.py
.venv/bin/python examples/scene_simulation.py
```

重点看：

- `frame_power_mw_avg`
- `frame_bandwidth_bytes`
- `bandwidth_mb_s`
- `temperature_c`
- `dvfs`
- trace 中哪些模块 `skipped=True`

如果你想模拟更激进的高温策略，可以在 `configs/default.yaml` 调低 `thermal.T_high`，或在 `thermal_policy.disable_modules` 中加入更多模块。
