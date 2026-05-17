# ISP Pipeline 模拟框架

把 ISP 当成一条可配置的数据流管线（pipeline）来建模，按模块逐层实现和验证。

---

## 一、核心模块拓扑

### 业界标准架构（FE / BE / PE 三段式）

参考海思麒麟、高通 Snapdragon ISP 公开资料设计：

```
RAW (Bayer) → FE (Front-End) → BE (Back-End) → PE (Post-Engine) → Output
```

| 阶段 | 全称 | 核心功能 | 代表模块 |
|------|------|---------|---------|
| **FE** | Front-End 前端 | Sensor接口、暗电流校正、3A统计 | BLC、LSC、AEStat、WBStat、AFStat |
| **BE** | Back-End 后端 | 核心图像处理、降噪、去马赛克、色彩管线 | RAW-NR、Demosaic、AWB、CCM、Gamma、Sharpen |
| **PE** | Post-Engine 后处理 | 多帧融合、HDR、后处理、输出格式化 | HDR、MFNRC、Scale、Output |

---

## 二、实现路径

### Phase 1：快速搭建（Python + NumPy）✅ 已完成

目标：先跑通单帧 pipeline

技术选型：Python + NumPy（够快、易调试）、OpenCV（辅助可视化）

```python
import numpy as np
import cv2

class ISP:
    def __init__(self, config):
        self.cfg = config

    def blc(self, raw):
        return raw - self.cfg['black_level']

    def lsc(self, raw):
        return raw * self.cfg['lsc_gain']

    def demosaic(self, raw):
        return cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB)

    def awb(self, img):
        gains = self.cfg['awb_gain']
        return img * gains

    def ccm(self, img):
        return np.dot(img, self.cfg['ccm'].T)

    def gamma(self, img):
        return np.power(img, 1/2.2)

    def run(self, raw):
        x = self.blc(raw)
        x = self.lsc(x)
        x = self.demosaic(x)
        x = self.awb(x)
        x = self.ccm(x)
        x = self.gamma(x)
        return np.clip(x, 0, 1)
```

### Phase 2：接近真实 ISP ✅ 已完成

#### 1. RAW域处理

- Bayer pattern（RGGB / GRBG / GBRG / BGGR）
- bit depth（10bit / 12bit / 14bit）

**注意**：不要用8bit模拟，否则完全偏离真实功耗模型

#### 2. 真实算法模块

**Demosaic（实现2种）**：
- Bilinear（baseline）
- Edge-aware（更接近ISP）

**RAW 域降噪（实现3种）**：
- Bilateral（双边滤波）
- NLM（Non-Local Means）
- Guided（引导滤波）

**时域降噪**：
- MFNRC（Multi-Frame Noise Reduction）带运动检测

**HDR 多帧融合**：
- 基于直方图分析的智能融合

#### 3. 硬件约束建模

**带宽模拟**：
```python
bandwidth += frame_size * bytes_per_pixel * passes
```

**MAC计算量**：
```python
ops = H * W * kernel_size * channels
```

**功耗粗模型**：
```python
power = alpha * ops + beta * bandwidth
```

用途：
- ISP vs NPU offload决策
- 算法复杂度tradeoff

### Phase 3：工程级模拟 ✅ 已完成

#### 1. 3A 统计系统 ✅

- AEStat：自动曝光统计（亮度直方图、分区统计）
- WBStat：自动白平衡统计（RGB通道分析）
- AFStat：自动对焦统计（边缘锐度）

#### 2. AWB 白点检测算法 ✅

```python
class AWB:
    # 白点检测法：找 R≈G≈B 的区域，计算增益
    def compute_gain_from_stat(self, wb_stat):
        # 遍历分区，找白点候选
        # R_gain = G_mean / R_mean
        # B_gain = G_mean / B_mean
```

#### 3. 多场景profile

| 场景 | 特点 | 热点模块 |
| --- | --- | --- |
| 夜景 | 高ISO | RAW-NR + MFNRC |
| HDR | 多帧 | HDR融合 + 多帧处理 |
| 视频 | 连续帧 | 时域降噪 + 热累积 |
| 预览 | 实时性 | Demosaic + Scale |

---

## 三、热-算法联动模型

### 输入

- ISP模块配置
- 分辨率 / FPS
- 算法开关

### 输出

- 功耗
- 温升趋势
- 帧率是否掉帧

### 示例建模

```python
def thermal_model(power, t):
    return T_ambient + power * Rth * (1 - np.exp(-t / tau))
```

连接：
- ISP设计
- DVFS策略
- 相机体验（掉帧/发热）

---

## 四、架构建议

### 1. 模块可裁剪 ISP

- 每个模块可开关
- 支持动态降级（thermal aware）

### 2. 分域处理

- RAW域 vs RGB域分开建模
- 减少无效计算

### 3. 调度策略

- ISP vs CPU vs NPU 分工

---

## 五、已实现模块清单

### FE (Front-End) 前端

| 模块 | 文件 | 功能 |
|------|------|------|
| `BLC` | `modules/fe/blc.py` | 黑电平校正 |
| `LSC` | `modules/fe/lsc.py` | 镜头阴影校正 |
| `AEStat` | `modules/fe/stat_3a.py` | 自动曝光统计 |
| `WBStat` | `modules/fe/stat_3a.py` | 自动白平衡统计 |
| `AFStat` | `modules/fe/stat_3a.py` | 自动对焦统计 |
| `A3AStat` | `modules/fe/stat_3a.py` | 3A综合统计 |

### BE (Back-End) 后端

| 模块 | 文件 | 功能 |
|------|------|------|
| `RAWNR` | `modules/be/raw_nr.py` | RAW域降噪（NLM/Bilateral/Guided） |
| `YUVDenoise` | `modules/be/yuv_denoise.py` | YUV域时域降噪 |
| `Demosaic` | `modules/be/demosaic.py` | 去马赛克（Bilinear/Edge-aware） |
| `AWB` | `modules/be/awb.py` | 自动白平衡（白点检测法） |
| `CCM` | `modules/be/ccm.py` | 色彩校正矩阵 |
| `GammaCorrection` | `modules/be/gamma.py` | 伽马校正 |
| `Sharpen` | `modules/be/sharpen.py` | 锐化（Conv/USM） |

### PE (Post-Engine) 后处理

| 模块 | 文件 | 功能 |
|------|------|------|
| `HDRFusion` | `modules/pe/hdr.py` | HDR多帧融合（直方图分析） |
| `MFNRC` | `modules/pe/mfnrc.py` | 多帧降噪（时域+空域） |
| `Scale` | `modules/pe/scale.py` | 图像缩放 |
| `Output` | `modules/pe/output.py` | 输出格式化（YUV420/RGB） |

---

## 六、项目结构

```
isp/
├── agents/
│   └── AGENTS.md
├── src/
│   └── isp/
│       ├── __init__.py
│       ├── pipeline.py           # ISP pipeline 核心
│       ├── pipeline_torch.py    # PyTorch 版本
│       └── modules/
│           ├── __init__.py
│           ├── fe/               # Front-End 前端模块
│           │   ├── __init__.py
│           │   ├── blc.py        # 黑电平校正
│           │   ├── lsc.py       # 镜头阴影校正
│           │   └── stat_3a.py    # 3A统计 (AE/WB/AF)
│           ├── be/               # Back-End 后端模块
│           │   ├── __init__.py
│           │   ├── raw_nr.py     # RAW域降噪
│           │   ├── yuv_denoise.py # YUV域时域降噪
│           │   ├── demosaic.py   # 去马赛克
│           │   ├── awb.py        # 自动白平衡
│           │   ├── ccm.py        # 色彩校正矩阵
│           │   ├── gamma.py      # 伽马校正
│           │   └── sharpen.py    # 锐化
│           └── pe/               # Post-Engine 后处理
│               ├── __init__.py
│               ├── hdr.py        # HDR融合
│               ├── mfnrc.py      # 多帧降噪
│               ├── scale.py      # 缩放
│               └── output.py     # 输出格式化
│           ├── models/           # 功耗/热模型
│           │   ├── power.py
│           │   ├── bandwidth.py
│           │   └── thermal.py
│           └── utils/
│               └── bayer.py      # Bayer pattern 处理
├── tests/
│   ├── test_pipeline.py
│   ├── test_modules.py
│   ├── test_models.py
│   └── test_new_modules.py       # 新模块测试
├── configs/
│   └── default.yaml
├── docs/
│   ├── isppipeline.md            # 数据流详解
│   └── isp_architecture.md      # 架构设计文档
├── examples/
│   ├── basic_pipeline.py
│   ├── thermal_profile.py
│   └── scene_simulation.py
├── requirements.txt
└── README.md
```

---

## 七、开发命令

```bash
# 安装依赖
pip install -r requirements.txt

# 运行全部测试（36个）
pytest tests/ -v

# 示例
python examples/basic_pipeline.py
python examples/scene_simulation.py
```

---

## 八、路线总结

1. ✅ Phase 1: NumPy 跑通 pipeline（单帧简化版）
2. ✅ Phase 2: 真实算法 + 硬件模型（RAW域降噪、HDR、多帧）
3. ✅ Phase 3: 3A统计系统 + 热联动模型

当前状态：**完整 ISP Pipeline 已实现，支持 FE/BE/PE 三段式架构**