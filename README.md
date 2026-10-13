# ThermoTwin Lab

第30题“数字孪生驱动的多物理场耦合智能监测”的本地研究原型。基于真实电机数据、结构保持神经微分方程和可微指数积分，结合三维回放、模型贡献解释、条件未来推演与微分方程课程实验。

研究升级依据与创新边界见 [研究方案](docs/research_upgrade.md)，正式步骤见 [升级实施指南](docs/implementation_guide.md)，核验方法见 [算法验证](docs/algorithm_validation.md)。实现状态和实际结果见 [交付报告](docs/final_report.md)。

## 启动已有模型

在本目录 PowerShell 执行：

```powershell
.\scripts\start_demo.ps1
```

服务仅绑定 `127.0.0.1:8765`，自动打开浏览器。启动不下载数据、不安装依赖、不训练。若需在当前终端管理服务：

```powershell
.\scripts\start_demo.ps1 -NoBrowser
```

该模式 Ctrl+C 停止。后台模式的日志在 artifacts/logs；已有同端口实例时直接打开它。Windows若禁止执行本地脚本，请按自身组织策略允许该项目脚本，不修改全局执行策略。

## 首次重建环境

当前机器已经安装项目环境和离线前端。其他机器首次运行：

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\python.exe scripts/fetch_sources.py
.\.venv\Scripts\python.exe scripts/project.py import
```

官方数据可公开下载时使用 Kaggle 官方接口；若需要授权，脚本明确报错，不使用镜像。也可通过 `import --csv "绝对路径\measures_v2.csv"` 导入本地原始文件。原始文件不修改。第三方库版本锁定在 requirements-lock.txt 和 frontend/package-lock.json。

## 可复现实验入口

```powershell
.\.venv\Scripts\python.exe scripts/project.py math
.\.venv\Scripts\python.exe scripts/project.py train --model structured --seed 11
.\.venv\Scripts\python.exe scripts/project.py train --model all --resume
.\.venv\Scripts\python.exe scripts/project.py evaluate
.\.venv\Scripts\python.exe scripts/diagnostics.py
.\.venv\Scripts\python.exe scripts/reduced_data.py
.\.venv\Scripts\python.exe scripts/calibrate_monitoring.py
.\.venv\Scripts\python.exe -m pytest -q --basetemp=.cache/pytest-verification
.\.venv\Scripts\python.exe scripts/freeze_report.py
.\.venv\Scripts\python.exe scripts/project.py export
```

`train` 同名运行会更新该模型产物；`--resume` 从最近保存的优化器、随机数和模型状态继续。配置位于 configs/training.yaml。训练全过程记录在 artifacts/training，最佳 checkpoint 和最后 checkpoint 分开保存。少数据实验单独运行，若重跑它，应随后重跑评估。测试报告在 artifacts/evaluation.json。freeze_report 需要已完成的评估、诊断、数值报告和本机API测量文件；API测量在服务启动后用 scripts/api_smoke.py 生成。结果导出包含报告、配置、元数据、训练记录、图表和截图，不包含原始大数据或个人环境。

## 操作

统一工作台选择 profile，播放或拖动时间轴，点击四部位卡片或三维部件。剖切和拆解是结构示意，不是精确 CAD。隐藏温度只改变可见观测，不向开环模型注入标签。

同页的方程与干预区展示 ℃/s 贡献、收缩率、有效时间常数；同一状态建立输入保持、后续实测输入或冷却温度分支。干预没有对应实测未来真值。部分观测试验从已知初值开始，pm 从不参与更新。

下方可展开的课程验证区提供电机启动加速、电气机械热三状态耦合、单节点解析解、Euler/RK4/指数/参考积分、Fourier 热模态与后向 Euler、双向电热反馈、初值扰动和绝热例外。全部数值由 Python 计算，前端仅展示。

## 文件结构

```text
configs/               训练与扰动协议
data/manifests/        来源、许可、哈希、profile划分、训练统计
data/raw/             原始官方数据，Git忽略
data/processed/       profile缓存，可由导入重建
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
