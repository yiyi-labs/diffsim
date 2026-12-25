# SP-NODE 稿件的补充文献检索

仅检索 Nature Portfolio，年份不限。另见 [全部原引文审核](../CITATION_AUDIT.md)。本次从摘要、引言与方法中抽出 7 个可补证的论点，选择两篇能定位到原文的候选。其余论点保留已有证据。

[按论点浏览](citation_visualization.html) · [导入 RIS](references.ris) · [分段明细](mapping.tsv)

英文检索式和原句见 [mapping.json](mapping.json)。候选来自 Nature 出版页、PubMed 和开放全文，作者顺序与卷期按 Crossref 复核。对照同一主题的近义检索，按 DOI 去重。未对年份或被引次数设门槛。这是定向检索，未覆盖所有数据库。

## S001 · 第 82 行 · 背景支撑

> 转子永磁体过热可能引起不可逆退磁，因此监测磁体温度是永磁同步电机热保护的关键。

[Analysis and research on iron loss of multi-layer interior permanent magnet synchronous motor for electric vehicle applications](https://doi.org/10.1038/s41598-026-46669-6)  
Niu, Lianbo · Scientific Reports 16, 16485 (2026) · [原文位置](https://pmc.ncbi.nlm.nih.gov/articles/PMC13216287/) 引言第 1 段

Niu 在引言中讨论内置式永磁同步电机温升与不可逆退磁风险。研究的实验对象是铁耗，未测定本电机的退磁临界温度。

如需交代热保护动机，可在引言首次讨论过热风险处引用。摘要保持简洁。文中的 90 ℃ 是统计分组界限。

## S002 · 第 82 行 · 沿用原引文

> 磁体随转子高速旋转，难以直接测温。

现稿 [18] 第 I.A 节已直接说明旋转部件接线与信号传输的困难。

保留第 90 行 [18]。

## S003 · 第 82 行 · 沿用实测证据

> 定子绕组便于测温，但它与磁体的热惯性和散热路径不同，绕组降温时磁体仍可能升温。

32 号工况可直接展示温度变化方向相反。温度序列本身不能唯一确定热容或各条传热路径。

保留第 88 行的例子，机制讨论可参照现稿 [17] 的四节点模型。

## S004 · 第 90 行 · 强支撑

> 电流变化会直接改变绕组铜耗

[Multi-objective optimization design of oil spray cooling system for hairpin motor based on particle swarm optimization-backpropagation-non-dominated sorting genetic algorithm III](https://doi.org/10.1038/s41598-026-42028-7)  
Liu, Yuxi / Xu, Pingxiang / Chen, Song / Li, Shuge / Zhang, Jian / Liu, Tianshun · Scientific Reports 16, 11593 (2026) · [原文位置](https://pmc.ncbi.nlm.nih.gov/articles/PMC13057008/) Fluid control equation and motor electromagnetic loss，式（4）

Liu 等在绕组损耗计算中使用 Pₜ = mI²r，其中 I 为相电流有效值。该式支持电流与铜耗的关系。

可在“绕组铜耗”后插入。若写平方律，需注明相电阻给定且采用相电流有效值。

## S005 · 第 90 行 · 限定表述

> 磁体与定子之间的换热则受气隙和转速影响。

本次未找到能同时验证本机气隙几何与速度效应的直接研究。现稿 [17] 第 III-B 节给出部分热阻随转速变化的模型。

可写“已有热网络将转子与定子之间的等效热阻建模为转速的函数”，并引用 [17]。

## S006 · 第 128 行 · 沿用原引文

> 热神经网络\cite{kirchgassner2023tnn}进一步用网络给出热导与损耗。

现稿 [9] 图 3、式（8）直接定义了两个估计量。

第 92 行也可引用 [9]，由此引出 SP-NODE 将温度状态与系数生成分开的设计。

## S007 · 第 96 行 · 沿用本文推导

> 历史丢失后，磁体和定子的初温偏差可能在绕组测量中相互抵消。

本次未找到直接验证相同观测算子与清历史条件的 Nature 系列研究。

以稿中初温响应和可分离性分析说明适用条件。不要用一般电机热分析支撑本文的误差或恢复率。
