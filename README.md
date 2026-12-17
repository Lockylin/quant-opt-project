# A 股量化组合优化与风险平价求解项目

本项目对应最优化理论与算法课程大作业，完整实现从 A 股真实行情获取、最小二乘风险建模、一阶/二阶与信赖域数值优化求解器、KKT 增广拉格朗日框架到样本外滚动回测的全流程，并配套 Overleaf 可直接编译的 LaTeX 报告源码与高清矢量图。

## 目录结构

- `data/`：本地缓存的 A 股 ETF 与沪深 300 成分股日线行情 CSV
- `src/`：核心算法源码（仅基于 `numpy` 与基础线性代数从零手写）
  - `data_loader.py`：基于 `akshare` 拉取并缓存 A 股多资产 ETF 与沪深 300 成分股
  - `risk_models.py`：样本协方差、Ledoit-Wolf 解析收缩、岭回归最小二乘因子风险模型
  - `models.py`：Risk Parity 对数障碍凸模型与带约束均值-方差模型（含 KKT 残差计算）
  - `line_search.py`：Armijo 回溯线搜索（含正象限边界保护）与 Strong Wolfe Zoom 线搜索
  - `optimizers.py`：手写 GD、Damped Newton、BFGS、L-BFGS（双循环）、Trust-Region（Steihaug-CG）
  - `alm_kkt.py`：PHR 增广拉格朗日框架（ALM）与 KKT 残差监控
  - `backtest.py`：样本外月度滚动回测引擎与绩效指标计算
- `tests/test_solvers.py`：对照 `scipy.optimize` 的全套求解器单元测试
- `experiments/`：数值实验与论文图表生成脚本
- `report/`：LaTeX 源码 `main.tex`、实验结果汇总 `all_results.json` 及 `figures/` 矢量图表

## 本地复现运行

```powershell
# 1. 运行单元测试（验证全部手写算法与 SciPy 基准一致）
python tests\test_solvers.py

# 2. 一键运行全部数值实验与回测并导出图表
python experiments\run_all.py
```

## Overleaf 报告编译说明

1. 将 `report/` 目录下的 `main.tex` 和 `figures/` 文件夹打包为 `.zip` 上传至 Overleaf（或新建项目直接上传 `main.tex` 与 `figures/*.pdf`）。
2. 在 Overleaf 左上角 **Menu -> Compiler** 中将编译器切换为 **XeLaTeX**（以正确编译 `ctexart` 中文排版）。
3. 点击 **Recompile** 即可生成最终课程项目 PDF 报告。
