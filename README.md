# ThermoTwin · 用微分方程算出测不到的电机温度

永磁同步电机的转子永磁体一旦过热就会不可逆退磁，可它装在高速旋转的转子上，量产电机无法直接测温。
本项目把 Kaggle 上 133 万条真实电机运行记录（[Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)）转化为一个**四节点热网络常微分方程**：
只输入电流、转速和冷却液温度，就能连续推算永磁体、定子轭、定子齿和绕组四处温度，并由方程直接给出电机的安全运行边界。

| 结果 | 数值 |
| --- | --- |
| 最终模型（物理约束 SINDy，49 项显式方程，按验证集选定）测试 RMSE | **1.32 ℃**（10 段未见工况，全程开环，单段最长 5.2 h） |
| 95% 时刻误差上限 | 2.63 ℃ |
| 结构保持 Neural ODE | 1.21 ℃ |
| 改良物理热网络（30 个参数，带置信区间） | 1.78 ℃ |
| 稳定性证书 | 三个 ODE 模型在全部 69 段工况上均通过（Lyapunov 能量范数 / ∞-范数对数范数） |
| 无磁铁传感器冷启动 | 30 分钟后永磁体 RMSE 1.78 ℃（已知真实初值时 1.75 ℃） |
| 热失控临界电流（3000 rpm） | 保守界 520 A（IEC 温度系数）；数据有效系数下 1203 A |

## 一键启动

双击项目根目录的 **`start.bat`**，浏览器会自动打开 http://127.0.0.1:18765 。
首次运行会自动创建 Python 虚拟环境并安装依赖（需要 Python 3.10）；前端已预先构建，无需 Node.js。
关闭命令行窗口即可停止服务；端口被占用时可运行 `start.bat 18766`。

页面是一份五章研究报告：**现实痛点与数据洞察 → 动力学建模与机制假设 → 经典与前沿求解对比 → 参数反演与稳定性验证 → 敏感性分析与决策启示**。
右上角“交互工作台”（`?view=lab`）提供实时仿真、冷却方案对比与课程实验。

## 方法闭环

```
Kaggle 观测 ──► Savitzky–Golay 去噪 / 5 s 降采样 ──► 三种右端项（物理反演 · 约束 SINDy · Neural ODE）
          ──► 精确零阶保持指数积分正演 ──► 验证集选模 + 稳定性证书 ──► 敏感性 / 临界电流 / 安全包络
```

* 模型：`C·dT/dt = −(L(ω)+G_b)·T + p(u)`，L 为加权图拉普拉斯，`V = ½eᵀCe` 给出对任意工况成立的 Lyapunov 稳定性。
* 三种右端项共享同一方程骨架、同一 5 s 精确 ZOH 求解器、同一数据划分和等权 MSE：改良物理热网络（转速相关对流、交流铜损、弱磁损耗、铜阻温度反馈）、物理约束 SINDy（非负热导与损耗）、结构保持 Neural ODE（神经网络只学正系数）。

## 四个 Notebook（逐步学习与复现）

| Notebook | 内容 | 产物 |
| --- | --- | --- |
| `notebooks/01_physics_lptn.ipynb` | 改良四节点热网络：γ 与 α 的验证集选择、Adam + L-BFGS 反演、夹心协方差置信区间 | `artifacts/lptn.pt` |
| `notebooks/02_constrained_sindy.ipynb` | SG 导数、BVLS 约束 STLSQ、λ 扫描、∞-范数稳定性证书 | `artifacts/sindy.pt` |
| `notebooks/03_neural_ode.ipynb` | 结构保持 Neural ODE：时间窗训练 + 整段开环微调，3 个种子按验证集选择 | `artifacts/node.pt` |
| `notebooks/04_eval_and_export.ipynb` | 唯一加载测试集的地方：协议 A/B、69 段稳定性证书、临界电流、安全包络、数值审计 | `artifacts/inverse/pipeline.json`（网站数据） |

每个 Notebook 都用 `%%writefile` 把模型源码写入 `core/`，改模型就改 Notebook 里的那个单元格。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
.\.venv\Scripts\python.exe scripts/run_notebooks.py          # 依次运行 01–04 并刷新网站数据
.\.venv\Scripts\python.exe scripts/run_notebooks.py 01 03    # 只运行指定的 Notebook
```

后台运行时 `.ipynb` 每隔几秒写回一次，在 Jupyter 中用 File → Reload Notebook from Disk 即可看到实时进度。每组配置 / 每个种子训练完都会存检查点到 `artifacts/checkpoints/notebooks/`，中断后重跑会自动跳过已完成的部分；把 Notebook 开头的 `RETRAIN` 改为 `True` 可全部重新训练。

设计说明见 [重构报告](docs/refactor_report.md)。

## 可复现实验入口

```powershell
.\.venv\Scripts\python.exe scripts/project.py math
.\.venv\Scripts\python.exe scripts/project.py train --model structured --seed 11
.\.venv\Scripts\python.exe scripts/project.py train --model all --resume
.\.venv\Scripts\python.exe scripts/project.py evaluate
.\.venv\Scripts\python.exe scripts/diagnostics.py
.\.venv\Scripts\python.exe scripts/reduced_data.py
.\.venv\Scripts\python.exe scripts/calibrate_monitoring.py
.\.venv\Scripts\python.exe scripts/verify_observability.py
.\.venv\Scripts\python.exe scripts/verify_integration.py
.\.venv\Scripts\python.exe -m pytest -q --basetemp=.cache/pytest-verification
.\.venv\Scripts\python.exe scripts/freeze_report.py
.\.venv\Scripts\python.exe scripts/project.py export
```

`train` 同名运行会更新该模型产物；`--resume` 从最近保存的优化器、随机数和模型状态继续。配置位于 configs/training.yaml。训练全过程记录在 artifacts/training，最佳 checkpoint 和最后 checkpoint 分开保存。少数据实验单独运行，若重跑它，应随后重跑评估。测试报告在 artifacts/evaluation.json。freeze_report 需要已完成的评估、诊断、数值报告和本机API测量文件；API测量在服务启动后用 scripts/api_smoke.py 生成。结果导出包含报告、配置、元数据、训练记录、图表和截图，不包含原始大数据或个人环境。

## 当前版本操作

统一页面保留模型工作台、模型对比、数据与导入三个核心区。工作台的“怎么算／为什么慢／如何测”共享当前工况；课程实验原位展开。CSV 可按工况分组，缺失初温需补齐；导入预测不修改训练数据。

受控训练入口：`.\.venv\Scripts\python.exe scripts/upgrade_models.py`，支持从检查点恢复；完整协议与结果保存在 artifacts/experiments，正式发布由 artifacts/release.json 指定。详细升级方案与续接记录见 [实施方案](docs/upgrade_plan.md)。

本机原 8765 端口被系统保留，默认使用 18765；`scripts/start_demo.cmd 其他端口` 可指定端口。

## 工作台操作

主界面以“电机动画 + 微分方程计算台”为中心。选择 profile，点“工况中段”或拖动时间轴，点四节点读数或三维部件，右侧会同步显示温升率、矩阵系数和下一步温度。默认 h=0.5 s 与回放采样间隔相同；切换 Euler、RK4、矩阵指数，或选择 5 / 50 / 500 s，可以比较冻结输入下的单步求解误差。前进一步按钮始终推进真实回放的一帧 0.5 s。

右侧默认计算与回放状态由同一响应返回，避免公式与状态错帧。单步核对以部署模型的 A、b 为系数，使用 FP64 积分；正式开环回放仍为 FP32，因此尾数可能不同。每种方法与独立 DOP853 比较，求解误差不等于真实预测误差。

“数学结构”保留 PDE、正系数参数化和初值稳定性的大公式。背景说明、冷却干预与课程实验在同页原位展开，观测信息在“如何测”视图中，共享主工况。完整数据证据中可查 Kaggle 7 个输入、4 个温度目标、49/10/10 完整工况隔离；隐藏实测仅控制对照显示。

展开“启动加速与课程计算实验”，播放从静止到平衡的转动过程。转子角度由机电热 ODE 的积分角位移决定，视觉缩小到 1/200；主工作台则按实测 rpm 映射转动。剖切与四节点温度是示意，不是空间有限元温度场。热流粒子方向取自换热项，运动速度仅用于示意。

“冷却方案与部分观测”可创建 10 分钟条件未来和仅定子观测的校正。“如何测”基于当前冻结 A 计算初始 PM 理论不确定度，假设初值独立 5℃ 标准差、1℃测量噪声及准确模型，不是实测预测区间。

## 文件结构

```text
configs/               训练与扰动协议
data/manifests/        来源、许可、哈希、profile划分、训练统计
data/raw/             原始官方数据，Git忽略
data/processed/       profile缓存，可由导入重建
core/                  报告模型：数据、5 s ZOH 求解器、物理热网络、约束 SINDy、Neural ODE、导出
notebooks/             01–04 四个 Notebook，报告数据的唯一来源
archive/               已归档的上一版反问题流水线
src/thermotwin/        数据、模型、物理、训练、评估、观测、API
frontend/src/         React、Three.js、电机几何、图表
third_party/thermal_nn/ 固定版本原作者源码与MIT许可
tests/                数学、数据、信息泄漏及API检验
scripts/              Windows启动、数据、训练、验证、导出
artifacts/            模型、逐样本预测、评估、运行证据
docs/                 研究方案、推导、课程对应、实验协议、模型卡
```

## 范围

这是实测数据驱动、回放式数字孪生原型，尚未连接真实电机。四温度节点不构成真实三维温度场；两类教学 PDE/电路参数不等于被测电机标定。模型内解释、模型分歧及输入支持范围不构成工业安全或因果保证。所有精度结论仅适用于此次冻结划分和同一电机数据。

数据归属 Wilhelm Kirchgässner，官方 CC BY-SA 4.0；TNN 代码 MIT。具体来源、版本与改动见 docs/references.md 和 docs/experiment_protocol.md。

统一工作台顶部只定位分区，不切换页面。温度卡、三维选中节点、曲线和解释共享状态。课程验证和评估证据可原位展开。启动实验从静止开始，暂停冻结角度，拖动时间轴直接查看积分状态。
