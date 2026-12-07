# 从微分方程到测点信息：新增深化实验

研究问题：在 PM 不可直接测量时，定子温度序列能够提供多少关于初始 PM 温度的信息？

## 推导与权限

冻结当前运行输入 u* 后，模型为 T′=AT+b。两条同输入轨迹的差满足 δT′=AδT，故 δT(t)=Φ(t)δT(0)，Φ(t)=exp(At)。仿射受迫项 b 在作差时抵消。

选择定子传感器，H 为单位矩阵中所选节点的行。采样 tₖ=10k 秒，k≥1。测量扰动满足 yₖ=HΦₖδT(0)+εₖ。独立高斯噪声 εₖ~N(0,I)，先验 δT(0)~N(0,25I)。把所有 HΦₖ 堆叠成 O，信息矩阵 W=OᵀO。由高斯条件化：

P₀|y = (P₀⁻¹+W)⁻¹。

输出的 PM 指标为 sqrt(P₀|y[0,0])，是对**初始** PM 温度的不确定度。没有测量时是5℃。不是当前温度或未来温度预测区间。四个初值一同估计，不能假设其他三个初值已知而夸大 PM 信息。

另画一条解释性响应 Φ(t)[5,0,0,0]ᵀ，用于观察 PM 初始偏差如何经过热耦合传播。此曲线只扰动 PM，而上述后验使用四节点共同先验；页面注明两者差异。

不读取实际温度，不读取后续运行输入，当前输入固定到观测窗口结束。原来使用真实四节点 T(0) 的测试和 Kalman 实验不受改变；理论布点实验与既有评估权限不同。

## 数学性质

每增加一次独立测量，W 增加 JᵀR⁻¹J，属于半正定增量，因此后验协方差在半正定序下不会增大。增加一个传感器也同理。稳定系统的初值扰动逐渐衰减，晚期测量未必还有大量初值信息，所以延长观测可能收益递减。

没有内部热耦合时，A 为对角阵，所有定子测量对 PM 初值的灵敏度为0，因此后验 PM 标准差仍为5℃。系统有热耦合也不自动意味着实际可高精度观测。

实现采用 float64 的 SciPy expm 和对称信息矩阵。数值秩阈值 max(1e-12, λmax×1e-10)，它是数值诊断，不等价于具有噪声鲁棒性的精度保证。没有用 A 的逆或无限时域 Gramian 代替有限采样实验。

## 独立检验

tests/test_observability.py 包括无耦合反例、叠加矩阵交叉核对、观测空间高斯条件化独立公式、增加观测单调性、独立 solve_ivp 扰动响应和 API 数据权限测试。后者改变全部真实温度及后续输入，结果必须完全不变。

运行：
```powershell
.\.venv\Scripts\python.exe scripts/verify_observability.py
.\.venv\Scripts\python.exe -m pytest tests/test_observability.py -q --basetemp=.cache/pytest-observability
```

artifacts/observability_validation.json 保存 profile 21、3031 s、structured_33 的实际模型系数分析，记录模型哈希、单测点比较、数值秩及独立 DOP853 最大误差。选这个点用于示例和复现，没有用结果挑选训练模型。

## 参考与局限

观测与状态转移的理论背景参考 Åström 与 Murray 的 [Feedback Systems：状态估计](https://www.cds.caltech.edu/~murray/books/AM05/pdf/lst-estimation_30Oct2020.pdf) 和 [Output Feedback 章节](https://www.cds.caltech.edu/~murray/FBS/Output_Feedback.html)。

5℃初值标准差、1℃测量噪声、当前输入保持、无模型误差与过程噪声均为明示实验假设。没有实测噪声标定，结果不能解释为已校准置信区间。测点排序可能随工况、观测长度、噪声和模型改变；当前模块是局部理论分析，不是部署优化器。
