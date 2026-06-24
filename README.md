# Ocean Chemical State Diagnosis & Recovery Signal Screening

基于碳酸盐体系指标链的大洋表层化学状态诊断与恢复信号筛查。

## 论文

Li Y. Ocean Surface Chemical State Diagnosis and Recovery Signal Screening Based on Carbonate System Indicator Chain. 2026.

## 代码结构

| 文件 | 功能 |
|------|------|
| `config.py` | 全局参数配置（路径、变量映射、四区经纬度、阈值、权重） |
| `01_validate_input.py` | NetCDF 结构/变量/范围/缺失值校验 |
| `02_build_monthly_series.py` | 经度转换、区域裁剪、月尺度空间平均 |
| `03_recovery_analysis.py` | 极差标准化 → RSI/MEI → 异常检测 → 可信度 → 状态分类 |
| `03b_baseline_analysis.py` | 固定基线（1982-1991）偏离分析 |
| `04_plot_and_report.py` | 全部图表生成 + 自动化文字报告 |
| `main.py` | 一键运行全流程 |

## 运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载数据
# 从 NOAA NCEI 下载 OceanSODA-ETHZ v2025：
# https://www.ncei.noaa.gov/access/ocean-carbon-acidification-data-system/oceans/ndp_103/ndp103.html
# 将 .nc 文件放入 data/ 目录，并在 config.py 中更新 NETCDF_PATH

# 3. 运行完整流程
python main.py

# 或使用合成测试数据
python main.py --synthetic
```

## 数据

OceanSODA-ETHZ v2025 (Gregor & Gruber, 2021)，1982-01 至 2024-12，1°×1° 全球网格。

因数据文件较大（~1.2 GB），未包含在仓库中，请从 NOAA NCEI 下载。

## 输出

所有结果输出至 `output/` 目录：
- `*_monthly_carbonate.csv` — 各海区月尺度区域平均数据
- `*_recovery_results.csv` — RSI/MEI/异常标签
- `four_region_comparison.csv` — 四区对比汇总
- `*.png` — 趋势图、RSI异常图、MEI对比图
- `experiment_report.txt` — 自动化文字报告

## 四区定义

| 代码 | 海区 | 纬度 | 经度 |
|------|------|------|------|
| NP | 北太平洋 | 0°–60°N | 120°–240°E |
| NA | 北大西洋 | 0°–60°N | 280°–360°E |
| SO | 南大洋 | 70°–40°S | 0°–360°E |
| TP | 热带太平洋 | 15°S–15°N | 160°–280°E |
