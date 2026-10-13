# 验收项目与证据入口

| 约束 | 实现 | 验收证据 |
|---|---|---|
| 官方实测数据、许可、哈希、profile划分 | data.py与官方下载脚本 | data/manifests，data_audit.md |
| 只用训练统计，无逐行随机划分 | 完整profile划分；派生特征统一 | test_splits_and_train_normalization |
| 热方程到四节点正参数网络 | physics.py与models.py | math_model.md、守恒和梯度测试 |
| 指数积分、奇异A与同信号步长对照 | 增广矩阵指数、仿射前缀 | test_math、test_model_contracts、numerical_validation.json |
| 经典、GRU、作者TNN、公平协议 | training.py，固定源码及许可 | checkpoints、training日志、experiment_protocol.md |
| 三种子、完整测试、不重置 | evaluation.py | evaluation.json、逐样本npz预测 |
| 仅热导条件化消融 | FixedConductanceModel | 热源初始化一致性测试、独立三种子训练 |
| 少数据与扰动实验 | reduced_data.py、diagnostics.py | 独立子集统计、diagnostics.json |
| 真实回放和三维交互 | server.py、Scene.tsx | 浏览器截图、api_smoke.json |
| 解释、支持范围和未来分支 | 符号贡献、联合输入距离、实际积分 | 隐藏观测与未来输入测试 |
| 课程直接结合 | 单节点、PDE、初值与电热耦合实验 | course_map.md、课件核对截图和数值报告 |
| 部分观测估计 | 线性时变Kalman、Joseph更新、Van Loan噪声 | 隐藏PM测试，独立校正指标 |
| 持续残差 | 验证P95阈值与30秒连续规则 | monitoring_calibration.json；仅可见观测使用 |
| 离线启动和环境可重建 | start_demo.ps1、setup.ps1、依赖锁 | README、启动和构建记录 |

当前导入器对缺失或非有限记录明确拒绝，避免静默填补目标；这份官方实测文件无缺失。支持缺失数据的因果分段导入不作为已完成功能宣称。

未交付的可选研究：真实设备在线闭环、实机故障分类器、独立异常参考模型、校准预测区间、二维电机有限元场、跨电机泛化。双向电热为独立教学等效电路，不能冒充实测PMSM的双向电磁标定。

报告须在训练和评估完成后生成；此表记录功能与证据位置，不代替各项实际运行记录。

| 启动动力学、转速与暂停 | 等效电气机械热ODE、角位移积分 | test_startup、startup_validation.json、浏览器交互核验 |
| 可恢复训练 | 原子检查点、优化器/随机状态/早停恢复 | test_recovery：中断恢复与连续训练逐参数一致 |
