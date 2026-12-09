# 系统级重构：诊断、设计与实现

> **2026-12 更新**：报告数据已改由 `core/` 与 `notebooks/01–04` 生成（运行 `scripts/run_notebooks.py`），三个模型统一在 5 s 精确 ZOH 网格上训练、按验证集选模、测试集只在 04 号 Notebook 中加载。本文描述的上一版流水线（`inverse.py`、`inverse_pipeline.py`、`test_inverse.py`）已归档到 `archive/legacy_pipeline/`，下文保留为历史记录。

本文件对应本轮重构的三项交付：深度诊断、重构设计方案、可运行代码清单。所有定量结论由
`scripts/inverse_pipeline.py` 生成并冻结在 `artifacts/inverse/pipeline.json`，页面与本文引用同一份文件。

## 1. 深度诊断

### 1.1 数学公式与方法

| 问题 | 证据 | 修改策略 |
| --- | --- | --- |
| 主模型只有“神经网络学系数”一条路径，参数没有物理单位与不确定度 | `ThermalModel.coefficients` 输出 softplus 后的无量纲系数；`explain()` 只给模型内贡献 | 新增 FP64 物理灰箱：24 个候选对数参数（热容比/热导/损耗增益），数据把其中 8 个剪枝到下界，剩余 13 个内点参数给出聚类稳健 95% CI |
| 机制假设没有被检验 | 损耗形状、铜阻温度效应都隐含在 MLP 里 | 显式写入转速增强气隙对流 g_pt(ω) 与 Steinmetz 铁损，以置信区间检验 κ > 0 |
| 参数可辨识性未讨论 | 热容整体尺度与损耗尺度同时自由 | 固定 C_w ≡ 1 并写入假设清单；Fisher 信息谱 + 最弱特征方向 + 参数相关矩阵 |
| 不确定度若用朴素 Gauss–Newton 会严重低估 | 单段工况内残差强自相关（Ljung–Box 全部拒绝） | 以 profile 为聚类单元的夹心协方差；页面同时给出朴素/稳健 SE 之比 |
| 稳定性只有教学示例 | `stability_lab` 用合成矩阵 | 对反演参数在全部训练输入上验证对称化 A 的最大特征值 < 0；给出热失控临界电流闭式解（矩阵行列式引理）与 Sherman–Morrison 精确放大因子 |
| 离散化误差未量化到真实数据 | 仅单节点合成实验 | 审计：精确 ZOH vs DOP853、5 s 块平均 vs 0.5 s 原始输入、FD Jacobian vs 前向 AD |
| 前沿方法缺少同协议对照 | TNN/GRU 只有 MAE | 新增物理约束 SINDy，与灰箱、Neural ODE 在同一 10 段测试工况、同一 5 s 网格、同一开环协议下比较 RMSE、P95、时域外推误差 |

未采用 PINN：6 h 级、2 Hz、多时间尺度的开环轨迹上，配点残差训练受谱偏置与因果性影响，稳定性不如直接积分的输出误差法；项目已有的结构保持 Neural ODE 作为数据驱动前沿方法的代表。

### 1.2 Kaggle 数据与方程的结合度

* 原流程直接把 7 个输入喂给网络，页面没有展示“字段 → 状态/边界/热源”的映射，也没有去噪与导数估计步骤。
* 数据获取只有 `fetch_sources.py`（官方 HTTP），没有 `kagglehub`。

策略：`data.locate_source()` 依次使用显式路径 → SHA256 锁定的本地副本 → `kagglehub.dataset_download('wkirgsn/electric-motor-temperature')`；
流水线显式执行 `观测 → SG 平滑/导数 → 5 s 抗混叠降采样 → TRF 非线性最小二乘 → 精确 ZOH 正演 → ACF/Ljung–Box/Q–Q/负载分箱诊断`，并在页面逐段可视化。
反演使用原始（未平滑）温度，平滑只服务于 SINDy 的导数回归与展示，避免平滑偏差进入参数估计。

### 1.3 页面信息架构

* 原首页是“工作台优先”：三维电机、计算台、折叠的课程实验与模型对比平铺，读者需要自己拼出研究主线。
* 关键结论（33.7% MAE 降幅等）分散在段落中，没有独立的结论卡片；公式无编号。

策略：新增“研究报告”作为默认入口（`?view=lab` 保留原交互工作台），按“痛点 → 建模 → 求解对比 → 反演验证 → 决策”五章组织，每章一级标题即结论；创新点与决策以 Callout 卡片置于视觉焦点；推导、离散化与局限放进折叠面板。

## 2. 重构后的设计方案

### 2.1 页面分区

| 区块 | 内容 | 关键图表 |
| --- | --- | --- |
| 刊头 | 一句话结论、五步方法闭环、4 个 KPI（Neural ODE / 灰箱 / SINDy RMSE、临界电流） | — |
| 01 痛点与数据 | 数据卡、字段→变量映射表、SG 去噪与导数对比 | 实测散点 vs 平滑曲线；有限差分 vs SG 导数 |
| 02 建模与假设 | 式 (1)–(6)：PDE → 集中参数 → 损耗模型 → LTV 矩阵形式 → ZOH → Lyapunov | 公式卡、创新点 ①、假设清单 |
| 03 求解对比 | 创新点 ②③；10 段测试工况四节点小多图；时域外推；SINDy Pareto；方法表；辨识方程 | 实测散点 + 三条方程预测曲线 |
| 04 反演验证 | 式 (7)(8)；TRF 收敛；参数森林图（稳健/朴素 CI）；相关矩阵；Fisher 谱；ACF、Q–Q、负载残差 | — |
| 05 敏感性与决策 | 式 (9)(10)；敏感性热图与轨迹；模态时间常数谱；分岔图；安全运行包络；3 条决策卡 | — |
| 附录 | 数值审计表、一键复现命令、局限性 | — |

视觉规范：深石板藏青刊头 + 浅灰纸面；语义色只用于数据——石墨色散点 = Kaggle 实测，蓝 = 物理灰箱，橙 = Neural ODE，青 = SINDy（三色经 CVD 全配对校验，ΔE ≥ 12）。

### 2.2 数学模型改进

* 铜阻温度反馈：`p_w = a_cu I² [1 + α (T_w − 20)]`，只修改 `A_ww`，α 取铜的标准值 3.93×10⁻³ K⁻¹，用于临界电流与安全包络分析。
* 转速增强气隙对流 `g_pt = g⁰(1 + κω)`；Steinmetz 铁损 `a₁ω + a₂ω²`；磁通相关铁损 `a₃|u|²`。
* 临界电流：`I_c² = 1 / (α a_cu [(L+G_b)⁻¹]_ww)`，稳态绕组温度精确放大 `1/(1 − I²/I_c²)`（单元测试验证闭式解与二分法一致到 1e−6）。

### 2.3 前沿方法

1. 物理约束 SINDy：14 项候选库（热导差、边界、铜损、反馈、铁损、交叉项与干扰项），STLSQ + 有界最小二乘（BVLS）对热导与损耗系数施加非负约束；λ 在验证集开环 RMSE 上扫描，取最优 110% 内最稀疏者。
2. 切线性敏感性（前向敏感性方程，torch 前向模式 AD 精确计算）与 Fisher 可辨识性分析。
3. 分岔/稳定性分析：秩一扰动下的特征值穿零、安全运行包络。
4. 与既有结构保持 Neural ODE 同协议对比，量化“物理未建模部分”。

## 3. 代码清单

| 文件 | 作用 |
| --- | --- |
| `src/thermotwin/inverse.py` | 数据层（降采样、SG）、灰箱模型与 TRF 反演、夹心协方差、SINDy、诊断、敏感性、稳定性/包络、数值审计 |
| `scripts/inverse_pipeline.py` | 一键运行并冻结 `artifacts/inverse/pipeline.json`；`--audit-only` 只重算审计 |
| `src/thermotwin/data.py` | `locate_source()`：本地副本 → kagglehub |
| `scripts/project.py` | 新增 `pipeline` 动作；`import` 支持 kagglehub |
| `src/thermotwin/server.py` | `GET /api/pipeline` |
| `frontend/src/Report.tsx`, `report.css` | 研究报告页面 |
| `frontend/src/App.tsx` | 报告为默认入口，`?view=lab` 为原工作台 |
| `tests/test_inverse.py` | 前缀扫描、ZOH、互易/耗散、临界电流闭式解、Sherman–Morrison、约束 STLSQ、Jacobian、Ljung–Box |

复现：

```powershell
.\.venv\Scripts\python.exe scripts/project.py pipeline
.\.venv\Scripts\python.exe -m pytest -q tests/test_inverse.py
.\.venv\Scripts\python.exe -m uvicorn thermotwin.server:app --app-dir src --port 18765
```

## 4. 最终结果（冻结于 `artifacts/inverse/pipeline.json`）

| 模型 | 测试 RMSE | P95 | 稳定性证书 | 核心优势 |
| --- | --- | --- | --- | --- |
| 结构保持 Neural ODE（最终模型） | **1.78 ℃** | 3.66 ℃ | ✓ 69/69，最慢 τ ≈ 31 min | 精度最高，softplus 正系数保证 Lyapunov 稳定 |
| 物理约束 SINDy | 2.34 ℃ | 5.06 ℃ | ✓ 69/69（μ∞ < 0） | 39 项显式方程，非负热导与损耗 |
| 物理热网络 | 4.09 ℃ | 8.95 ℃ | ✓ 69/69 | 13 个参数全部可辨识（Fisher 条件数 3.1×10⁴），可做外推与决策 |

* 机制发现：转速增强气隙对流 κ̂ = 0.90 /krpm，95% CI [0.56, 1.45]；正性约束下的最小二乘把 8 条候选通路判定为零，得到“绕组 → 齿 → 轭 → 冷却液”的串联散热拓扑。
* 长时域外推：三种模型的误差都不随预测时域累积，与稳定性证书一致。
* 决策：3000 rpm 热失控临界电流 459 A；冷却液 25 ℃ 时最大持续电流约 235 A（低速）→ 171 A（高速），约 3750 rpm 以上由永磁体 100 ℃ 约束；冷却液 25 → 65 ℃ 使安全电流下降约 23%。
* 数值审计：Jacobian FD vs AD 6.5×10⁻⁹；ZOH vs DOP853 2.1×10⁻⁶ ℃；降采样 9×10⁻⁴ ℃；互易缺陷 7×10⁻¹⁸。
* 一键启动：`start.bat`（`scripts/launch.ps1`），首次运行自动配置环境。
