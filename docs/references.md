# 参考资料和开源归属

| 来源 | 已有方法或资料 | 本项目使用方式 |
|---|---|---|
| [Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) | 实测 PMSM 数据，官方版本3，CC BY-SA 4.0 | 原始数据只读；衍生数据保留来源和许可；独立 profile 协议 |
| [TNN 作者实现](https://github.com/wkirgsn/thermal-nn) | 原作者 PyTorch Notebook，MIT | 原源码和许可保存于 third_party；commit和改动见 experiment_protocol |
| [Thermal Neural Networks](https://arxiv.org/abs/2103.16323) | 神经网络学习集总热模型参数 | 基线依据；本文数字不作为项目结果 |
| [Universal Differential Equations](https://arxiv.org/abs/2001.04385) | 物理与数据驱动模型结合的 SciML 框架 | 方法定位，不照搬软件平台 |
| [Structure-Preserving Neural ODEs for Stiff Systems](https://arxiv.org/abs/2503.01775) | 结构保持、指数积分和稳定性分析 | 证明该研究方向已有先行工作；本项目采用四节点特定热结构 |
| [Parallelizable Complex Neural Dynamics Models for PMSM](https://arxiv.org/abs/2511.16093) | PMSM状态空间动态模型和硬件并行 | 借鉴并行状态转移思路，不照搬A800/JAX性能结论 |
| [PyTorch matrix_exp](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.matrix_exp.html) | 可微矩阵指数算子 | 训练与部署共享的5×5增广推进 |
| [SciPy solve_ivp](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.integrate.solve_ivp.html) | 独立常微分方程参考解 | 解析验证及非线性电热教学求解 |
| [Three.js](https://threejs.org/docs/) | 浏览器三维渲染 | 本地程序几何，不使用数据集电机CAD |

本项目实现改动：固定参考尺度、主模型系数只依赖输入、对称热耦合组装、仿射并行前缀、无裁剪受控消融、可追溯情景分支及课程实验。

本项目实验发现必须以 artifacts/evaluation.json 和最终报告为准。论文阅读、开源复用和结构残差为零本身均不构成实测创新发现。

## 启动转速的独立教学扩展

[University of Michigan CTMS: DC Motor Speed — System Modeling](https://ctms.engin.umich.edu/CTMS/index.php?example=MotorSpeed&section=SystemModeling) 给出了电枢等效电路、反电动势与转动惯量的经典状态方程。本项目独立实现这些方程，加入温度电阻反馈、黏性负载与能量诊断；所有参数为教学设定，没有把该等效直流模型称为实测PMSM的完整电磁模型。

## 本轮总体设计与可观测性参考

- Åström & Murray，Feedback Systems，状态估计与观测：[教材章节](https://www.cds.caltech.edu/~murray/books/AM05/pdf/lst-estimation_30Oct2020.pdf)、[章节页面](https://www.cds.caltech.edu/~murray/FBS/Output_Feedback.html)。用于状态转移、可观测性与观测信息的理论背景。有限采样高斯后验由本项目明确假设推导并独立交叉验证。
- Linear，[How we redesigned the Linear UI](https://linear.app/now/how-we-redesigned-the-linear-ui)。参考清晰的界面层级和统一导航。
- Observable，[Framework getting started](https://observablehq.com/framework/getting-started)。参考图表与说明并置的研究看板呈现。
- The Pudding，[Making Internet Things, Part 2: Design](https://pudding.cool/process/how-to-make-dope-shit-part-2/)。参考围绕问题构建可视化叙事。

页面未复制上述网站模板、品牌或素材；本地代码延续项目原技术栈。访问日期2026-10-13。
