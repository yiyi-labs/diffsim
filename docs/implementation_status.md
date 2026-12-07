# 当前交付状态（2026-10-16）

本轮完成回放刷新逻辑修复、统一动效和 PDE 数值温度场播放。模型和正式成绩保持不变；5 项前端回归检查、34 项后端测试与生产构建通过。浏览器访问被工具安全策略拦截，本轮实屏视觉验收尚未完成，不能用下面的历史截图与检查结果代替。详细记录见 design_upgrade.md 和 artifacts/motion_validation.json。

刷新 http://127.0.0.1:18765/ 可加载新构建。

---

## 2026-10-15 交付记录

本轮升级已实施。当前模型仍为 structured_33，测试宏 MAE 1.5195℃。12 配置搜索与三种子验收已完成；唯一候选平均误差虽降至 1.3547℃，但最差工况指标变差，按预定门槛未采用。

已交付：同页三核心区、热模态与 PDE→ODE 桥梁、独立 CSV 导入、显式初温、同文件四模型比较、结果导出、职责清楚的前后端模块与单一应用样式。

验证：34 项测试通过；360 例积分、60 个模态起点的独立求解核对通过；1366/900/390 CSS 像素宽度无页面及公式横向溢出；最终版本浏览器无控制台错误。详见 final_report.md、artifacts/upgrade_ui_qa.json 和各数学核验文件。

默认入口 scripts/start_demo.cmd，地址 http://127.0.0.1:18765/ 。原始数据与旧检查点保留，搜索已结束。完整方案与采用条件保存在 upgrade_plan.md。

---

## 上一版交付记录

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

## 总体研究与页面升级（2026-10-13）

本轮保留冻结训练结果，重写研究方案和页面设计，新增Kaggle字段与训练流程说明、PDE→ODE→矩阵指数的可切换推导、可观测信息实验及消融证据。所有功能仍在统一页面内联动。

最新完整测试为23项通过、0失败。矩阵指数扰动响应与独立DOP853最大差1.27e-12℃；新增接口验证真实目标和未来输入变更不影响当前工况分析。网页完成1920、1366、899、570和390像素宽度检查，均无横向溢出；核对数据展开、部件与时间联动、冷却分支、测点切换、无测点反例、启动播放/复位和主工况保留，浏览器无错误日志。实际记录见artifacts/design_qa.json。

研究深化的5→2.0488℃为理想噪声和准确模型假设下的初始PM理论标准差；主模型1.520℃为冻结独立测试MAE，二者不能混用。README新增直接Python与CMD启动入口，避开PowerShell脚本执行策略。


## 公式优先主题与动画升级（2026-10-13）

新版名称 ThermoTwin Studio。主界面缩减长段背景，放大主方程、三个计算步骤与连续曲线；启动实验、数据来源、干预与深化原位展开。重新实现剖切几何、端部绕组、帧率独立拆解缓动及有向热流粒子。

新增 `/api/sessions/{sid}/calculation` 与默认回放状态内的同步演算。当前完整测试26项通过、0失败；360例独立积分对照最大差2.36e-11℃。详见 integration_validation.json、studio_qa.json、design_upgrade.md。模型权重与冻结预测指标未更改。
