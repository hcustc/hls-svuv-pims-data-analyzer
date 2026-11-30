# BL03U Mass Spectrum Tool 核心算法备忘

本文档记录软件中适合写入论文方法学或讨论部分的核心算法，并尽量对应到当前代码实现。

## 代码依据

- `src/bl03u_masstool/core/tof_peak_detection.py`：单谱峰宽建模、匹配滤波和峰边界估计。
- `src/bl03u_masstool/core/joint_peak_detection.py`：多谱联合寻峰。
- `src/bl03u_masstool/core/integration.py`: 峰面积积分、基线扣除、高斯面积计算。
- `src/bl03u_masstool/core/pie_analysis.py`: PIE 曲线生成、PICS 数据库读取、物种组合最优拟合。
- `src/bl03u_masstool/core/temperature_scan.py`: 温度扫描曲线生成、光强归一化、Kr 膨胀系数校正。
- `src/bl03u_masstool/core/calibration.py`: TOF 到 m/z 的二次定标及定标系数拟合。
- `src/bl03u_masstool/core/isotope.py`: 分子式解析、精确质量/名义质量计算和同位素分布卷积。
- `config/peak_detection.yaml`: 自动寻峰默认参数。

## 1. TOF 到 m/z 的二次定标

当前定标模型为：

```text
m/z = c + b * TOF + a * TOF^2
```

定标系数可由标准点通过最小二乘拟合：

```text
X = [TOF^2, TOF, 1]
beta = argmin ||X beta - m/z||_2
```

反向换算 `m/z -> TOF` 通过二次方程正根完成；当二次项近似为 0 时退化为线性模型。该定标为自动寻峰、卡峰积分、PIE 拟合提供统一物理坐标。

## 2. 自动寻峰算法

单谱检测器 `tof_physics` 根据孤立峰估计峰宽随飞行时间的变化，并根据局部基线和噪声计算匹配滤波信噪比。用户可设置搜索起始点 `detection_min_idx` 和最低信噪比 `tof_min_snr`。旧配置中的算法名会自动迁移。

多谱联合检测器 `detect_peaks_joint` 同时检查累计谱和各谱中的局部信号，利用峰形和位置一致性确认短暂出现的候选峰。温度或能量扫描共用最终积分区间。

## 3. 峰中心与积分区间

检测器在原始强度剖面上拟合亚采样峰位，并使用局部峰宽约束积分范围。峰的两侧可采用不同宽度。相邻峰区间在峰谷处分割，每个采样点最多归属一个峰。手动卡峰和高斯面积积分仍可独立使用。

## 4. 峰面积积分

实现位于 `src/bl03u_masstool/core/integration.py`。

基线扣除梯形积分：

```text
area = trapz(y[left:right] - min(y[left:right]))
```

高斯积分：

```text
area = amplitude * FWHM * sqrt(pi / (4 * ln(2)))
```

当 `prefer_gaussian=True` 时，软件会在当前谱图中重新拟合峰，而不是复用参考谱中的高斯参数。拟合失败时回退到梯形积分。

## 5. PIE 物种组合拟合

PIE 分析将实验曲线与本地 PICS 数据库中的候选物种进行组合拟合。对候选物种的 PICS 曲线插值到实验 photon energy 网格后，构建设计矩阵：

```text
y_exp ~= X * coef
```

其中每一列代表一个候选物种的理论或数据库 PICS 曲线。软件支持锁定物种、系数约束和组合评分，用于讨论同一 m/z 下多物种贡献的最优解释。

## 6. 分子式、质量和同位素分布

实现位于 `src/bl03u_masstool/core/isotope.py`。

- 分子式解析：将 `C6F11O2H` 等字符串解析为元素-计数字典。
- 单同位素精确质量：按各元素最丰同位素质量求和。
- 名义质量：按主要同位素质量数求和。
- 同位素分布：对每个元素的同位素分布做多项式卷积，并按丰度阈值截断。
- 分子式候选：在给定元素范围内枚举组合，保留质量误差窗口内的候选式。

论文讨论点：该模块可用于把 m/z 峰与可能分子式、同位素包络和数据库物种信息关联起来。

## 7. 温度曲线自动分组

实现位于 `src/bl03u_masstool/core/temperature_scan.py::classify_temperature_curve`。软件按 m/z 聚合温度扫描积分结果后，基于曲线形状分为：

```text
formation      生成(升高)
consumption    消耗(减少)
intermediate   中间体(先升后降低)
unclassified   暂未区分
```

分类依据为温度升序后的积分强度序列。算法用原始曲线定位全局峰值，用 3 点滚动中位数估计低温端和高温端强度，然后比较低温端、高温端和全局峰值：

- 若高温端相对低温端明显升高，并接近全局峰值，归为生成。
- 若低温端相对高温端明显更高，并接近全局峰值，归为消耗。
- 若全局峰值位于中间温度，并且低温端和高温端都明显低于峰值，归为中间体。
- 若有效温度点不足、信号为零、动态范围过小或趋势不满足上述规则，归为暂未区分。

默认相对变化阈值为 25%，端点接近峰值的判据为 65%。分类结果会写入温度扫描结果表：

```text
curve_class
curve_class_label
curve_class_reason
```

论文讨论点：该分组可用于从温度依赖行为上区分产物型、反应物消耗型和中间体型物种，为后续反应路径讨论提供自动化初筛。
