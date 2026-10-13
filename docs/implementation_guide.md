# 升级后的实施与复现指南

本指南对应已经实施的 ThermoTwin Lab。原始参考指南保留在 original_implementation_guide.md，研究动机、数学假设、实际结果分别见 research_upgrade.md、math_model.md、final_report.md。

## 实施主线与课程约束

以“热传导守恒 → 集总四节点方程 → 条件正参数辨识 → 结构保持积分 → 实测验证 → 统一交互工作台”为主线。新增算法必须能解释它改善什么、如何做对照；没有证据时不宣称提高精度。课程基础覆盖一阶线性方程、初值问题、方程组、热传导定解问题、分离变量、极值与能量稳定性。

主线使用同一电机的实测数据。空间热传导、双向RL反馈与电机启动使用独立教学参数，界面标注SYNTHETIC。它们补足可验证的机理实验，不当作实测多物理场标定结果。

## 运行已交付系统

在项目根目录运行 `.\scripts\start_demo.ps1`。系统只绑定本机127.0.0.1:8765，直接使用本地数据、已训练checkpoint和构建后的页面。`-NoBrowser`用于在当前终端运行并通过Ctrl+C停止。环境重建执行 `scripts/setup.ps1`，依赖锁为 requirements-lock.txt 与 frontend/package-lock.json。

统一工作台上，实测控制、三维电机、四节点温度、温度/转速曲线共享profile和时间。点击部件联动方程贡献；建立未来分支后直接叠加到温度轨迹。课程验证和评估证据原位展开，导航只定位，不重复渲染另一套驾驶舱。

## 数据处理

官方下载与固定原作者源码：`python scripts/fetch_sources.py`。导入：`python scripts/project.py import`；其中python应使用项目 `.venv\Scripts\python.exe`。

原始CSV只读保存；记录官方版本、许可、SHA256、采样间隔、每个profile长度和字段。当前数据无缺失；导入器遇到缺失或非有限值明确拒绝，不能悄悄填补目标。完整profile按固定种子分成49/10/10组。输入派生特征、均值、标准差、目标尺度和联合工况距离只用训练集拟合。

## 模型与训练

主模型：10维统一特征输入，两层32维条件网络，输出14个非负有效热导与4个非负热源；3个正相对热容可学习，绕组参考热容固定为1。节点内部连接对称。使用5×5增广矩阵指数，仿射前缀计算窗口状态。部署使用相同推进算子，不裁剪预测温度，不在长滚动中重置真值。

对照包括初温保持、经典LPTN、GRU、原作者TNN的受控改编、同初始化Euler、仅移除热导条件化的严格消融。源版本、允许的适配与边界见 experiment_protocol.md。统一训练预算不意味着各基线已充分调参。

训练入口：`python scripts/project.py train --model all`；单次运行可加 `--model structured --seed 11`。配置位于 configs/training.yaml。三种子为11/22/33，模型选择仅依据完整验证profile的宏MAE。原子checkpoint保存最佳模型与最近训练状态；`--resume`从优化器、随机状态和早停历史继续，缺少checkpoint或新格式配置不一致时明确报错。

已有正式结果不必重训。少数据协议独立由 `python scripts/reduced_data.py` 执行，重新拟合训练子集统计。重训之后再冻结测试，不根据测试集更改超参数。

## 验证和报告顺序

1. `python scripts/project.py math`：解析解、奇异矩阵、PDE时空收敛和能量界。
2. `python scripts/verify_startup.py`：启动模型线性闭式解、独立积分器、零电压极限与能量平衡。
3. `python scripts/project.py evaluate`：完整测试profile连续滚动，保存逐样本预测及逐节点误差。
4. `python scripts/diagnostics.py`：扰动、参数重复性、积分对照与部分观测实验。
5. `python scripts/calibrate_monitoring.py`：仅从验证集设定残差监测阈值。
6. `python -m pytest -q --basetemp=.cache/pytest-verification --junitxml=artifacts/test-results.xml`：数学、数据隔离、API、恢复训练合同。
7. 服务运行时执行 `python scripts/api_smoke.py`；页面交互和多尺寸检查另记 browser_qa.json。
8. `python scripts/freeze_report.py`从实际文件生成报告与图表，再用 `python scripts/project.py export`导出证据包。

## 启动动力学的解释边界

实测转速是主热模型外部输入，不由机械方程预测。独立启动实验则求解电流、转速、温度和角位移，允许修改电压爬升、惯量、黏性负载。三维角位移按1/200缩放；输入和温度数值不缩放。真实回放的1×按实际经过时间累计，不将0.5秒样本误当成0.2秒推进。

对应代码为 startup.py 与 Startup.tsx，详细推导、参考来源和数值残差见 algorithm_validation.md。只有独立启动实验可以解释给定教学参数下的从静止加速；不得把实测文件起点强行改成0 rpm来制造启动曲线。

## 已完成与后续研究

实际检查结果：19项测试通过，1920、1366和570像素宽度无横向溢出，所检查场景约60 FPS。主模型三种子宏MAE为1.520±0.023℃，严格固定热导消融为2.292±0.073℃；原始步长下指数和Euler精度几乎相同。不得将这些数值提升为跨电机泛化或工业安全保证。

后续可研究跨电机验证、绝对热参数标定、独立故障标签与校准预测区间。当前不声称交付真实设备在线闭环、完整PMSM电磁场、空间热点预测或实机干预因果验证。
