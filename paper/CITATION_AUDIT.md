# SP-NODE 电机测温论文引文审计

**建议先修订引言的技术归属。** 现稿引用的 18 条来源均可核实。7 条文献的使用范围需要调整，集中在 [正文](main.tex) 第 92、128 和 237 行。现有文献已足以完成这三处修改，未发现需要整条删除的文献。

| 检查内容 | 结果 | 口径 |
|---|---:|---|
| 文献真实性 | 18 / 18 | 期刊、会议、预印本或数据集能定位到相应记录 |
| 引用核验覆盖率 | 25 / 25（100%） | 23 个引用命令，合引按每个键分别统计 |
| 已核实引文中充分支持的比例 | 17 / 25（68%） | 按引文所修饰的论断判断，部分支持单列 |
| 部分支持 | 8 / 25 | 第 92 行 3 处，第 128 行 3 处，第 237 行 2 处 |
| 错引或证据不足以核验 | 各 0 处 | 未确认的会议版 DOI 和页码另列 |
| 条目处理建议 | 11 条保留，7 条修订 | 无需整条替换或移除，修订主要涉及正文 |

[逐条检索结果](CITATION_AUDIT.json) · [补充文献浏览器](citation_support/citation_visualization.html) · [补充文献 RIS](citation_support/references.ris) · [检索依据与适用范围](citation_support/README.md)

## 建议直接修改的三处

### 1　引言第 92 行　说清网络究竟学习什么

[全局辨识热网络](https://doi.org/10.1109/TEC.2015.2473673)第 II、III 节为部分热阻和损耗分配指定了函数形式。这个要求适用于该文的辨识方案。将它写成所有 LPTN 的共同限制，会削弱公平比较的说服力。

[深度残差测温研究](https://doi.org/10.1109/TPEL.2020.3045596)直接估计部件温度。[热神经网络](https://doi.org/10.1016/j.engappai.2022.105537)图 3 和式（8）已经用两个网络估计热导与损耗。SP-NODE 的关键区别在于系数生成通路只读工况及其记忆。由此可以对相同系数序列下的初温误差单独求解。

[Manek 与 Kolter 的定理 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf)给出自治系统向平衡点收敛的条件。数值积分器的稳定性和外部工况驱动下两条轨迹的收缩需要各自的论证。建议将这条文献留在第 132 行。

**建议替换第 92 行。** 后一段可继续阐述内部热流抵消和误差衰减。

> 集总参数热网络用热容和热导描述蓄热与传热。Wallscheid 和 Böcker 在全局辨识时，预先指定了部分热阻和损耗分配系数随工况变化的函数形式 [17]。深度残差网络可以从工况序列直接估计部件温度 [8]。热神经网络则将工况与当前温度估计一并输入网络，由网络生成热导和损耗 [9]。本文将热参数的输入限定为当前工况及其历史，使不同初温估计在相同驱动下共用一套热参数。

### 2　相关工作第 128 行　标明不同研究用过哪批台架记录

[基准论文预印本](https://arxiv.org/pdf/2001.06246#page=4)第 2 页脚注指向同一 Kaggle 项目，第 III 节说明使用 139 小时记录。[深度残差论文](https://doi.org/10.1109/TPEL.2020.3045596)使用约 140 小时记录。[公开数据集](https://doi.org/10.34740/KAGGLE/DSV/2161054)在 2021 年 4 月增加 17 段，扩充至约 185 小时。可由文献确认的是早期工作比较了不同方法。把数据公开写成促成这些比较的原因，超出了三条来源提供的证据。

**建议替换“公开数据推动了……”一句。**

> Kirchgässner 等利用同一台架的早期记录，比较了多种监督学习方法估计永磁体温度的精度 [6]，并评估了循环网络与时序卷积网络对多个部件温度的估计能力 [8]。本文使用该数据集在 2021 年发布的扩充版 [7]。

第 344 行的两个引文可以保留。若需明确版本，可将 [8] 放在台架说明后，将 [7] 放在第 3 版数据说明后。两篇早期文献的精度没有进入本文的三模型对照。

### 3　方法第 237 行　分清导数估计、阈值筛选和求解器

[Schafer 的讲义](https://doi.org/10.1109/MSP.2011.941097)第 111–112 页推导局部多项式平滑。[SciPy 论文](https://doi.org/10.1038/s41592-019-0686-2)可以注明软件来源。使用局部拟合的导数、对系数设界及按阈值剔除候选项，分别对应不同步骤。[SINDy 原文](https://arxiv.org/pdf/1509.03580#page=6)第 3.1 节给出序贯阈值筛选。

**建议替换“以 Savitzky–Golay 滤波……稀疏回归”一句。**

> 训练时，先对各段温度序列作 Savitzky–Golay 局部多项式拟合 [13]，在每个 5 s 区间的中点取拟合值及一阶时间导数。以导数为回归目标，采用序贯阈值法筛选候选项 [3]，每轮用 SciPy [16] 求解带系数边界的线性最小二乘问题。

[数据处理](../core/data.py)第 60–63 行以 0.5 s 为采样间隔计算导数。[训练入口](../spnode/refit.py)第 124–135 行取下标 10k + 5。[回归实现](../core/sindy.py)第 48–62 行在归一化、加入岭惩罚后求解带界问题，再按阈值更新保留项。相关参数见 [savgol_filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html) 和 [lsq_linear](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html)。保留第 350 行对训练窗口和在线输入的说明，避免把训练标签误读成在线传感信息。

## 数据与数学论断的证据边界

**引言示例可复现。** 按 [采样和列序定义](../core/data.py) 对两段开发记录取段内样本 2400 和 3600，首样本对应 0 s。数值来自 [本地摘录](.aris/citation-audit/measurements.json)，由本文计算。

| 工况 | 时刻 | 绕组 / ℃ | 磁体 / ℃ |
|---|---:|---:|---:|
| 2 | 30 min | 102.2150 | 38.3711 |
| 32 | 20 min | 116.6578 | 58.7458 |
| 32 | 30 min | 102.2536 | 74.2704 |

32 号工况的绕组降温 14.4042 ℃，磁体升温 15.5246 ℃。30 分钟时两段记录的绕组温度相差约 0.039 ℃，磁体温度相差 35.90 ℃。这支持“单靠一个瞬时绕组读数难以区分磁体温度”。两段记录的其他输入可能不同，无法由此推断加入电气量和历史后仍不可辨识。

**第 344 行的统计应注明时长口径。** [数据清单](../data/manifests/data_manifest.json)共 69 段、1,330,816 行，与[官方元数据快照](../data/manifests/official_metadata.json)中的采样条件一致。按[既定划分](../data/manifests/splits.json)取出 49 段的长度，每段完整区间数为 floor((N − 1) / 10)。合计 95,498 步，对应 132.6361 小时，保留一位小数为 132.6。若直接用开发集样本数除以 2 Hz，则为 132.6725 小时。建议写“49 段开发工况共形成 95,498 个完整的 5 s 区间，覆盖约 132.6 小时”。统计仅使用清单，未解封其余 20 段轨迹。

**稳定性和无历史重启应继续分开。** [增广指数的分块公式](https://eprints.maths.manchester.ac.uk/1591/1/alhi11.pdf#page=5)支持区间内常系数的精确传播。[对数范数](https://doi.org/10.1007/s10543-006-0069-9)和[收缩理论](https://arxiv.org/pdf/2110.00675#page=13)支持稿件所用的分析框架。热网络的衰减率由正文给出。清空记忆会改变后续热参数，不能把开环收缩界写成无历史重启的恢复保证。三模型误差、速度与风险率由本文实验支持，本轮未重跑性能实验。

## 著录与补充文献

- 数据集作者、顺序、年份与 [DataCite 登记](https://api.datacite.org/dois/10.34740/KAGGLE/DSV/2161054)相符。第 562 行可按 [IEEE 登记题名](https://doi.org/10.1109/MSP.2011.941097)补上栏目名 `[Lecture Notes]`。
- [神经常微分方程](https://proceedings.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html)和[稳定深度动力学](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf)的会议目录与索引存在页码差异。后者的作者排序按论文首页保留。Adam 与上述两篇会议论文均未核定独立会议 DOI。保持当前省略，避免将预印本 DOI 误作会议 DOI。
- [通用微分方程的 2020 年版本](https://arxiv.org/abs/2001.04385v3)有九位作者，与稿件一致。[SciPy 作者更正](https://doi.org/10.1038/s41592-020-0772-5)涉及通讯作者、单位及框内文字，不改变此处对软件用途的判断。
- 补充文献仅限 Nature Portfolio，年份不限。优先考虑 [Liu 等的式（4）](https://www.nature.com/articles/s41598-026-42028-7)，可用于第 90 行绕组电流与铜耗的关系。[Niu 的引言](https://pmc.ncbi.nlm.nih.gov/articles/PMC13216287/)可说明过热退磁风险。该文没有测定本机的退磁温度，不能据此将 90 ℃ 的实验分组界限解释为材料安全阈值。两条补充文献均未写入论文。

## 25 处引文逐项核对

下表按正文中的出现顺序排列。25 处的主题均相关，支持等级另行判断。每个链接指向所依据的来源。完整原句见 [逐处摘录](.aris/citation-audit/contexts.txt)。

| 行 | 文献 | 支持程度 | 证据位置与判断 |
|---:|---|---|---|
| 88 | [7 · 台架数据集](https://doi.org/10.34740/KAGGLE/DSV/2161054) | 充分 | [原文](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) · Kaggle 数据卡 Content、measures_v2.csv 的 pm 和 stator_winding 字段。开发摘录 measurements.json 中 2、32 号工况的段内零基索引 2400、3600。按 2 Hz 复算，32 号工况从 20 到 30 分钟绕组变化 −14.4042 ℃，磁体变化 +15.5246 ℃。第 30 分钟，2、32 号工况的绕组分别为 102.2150、102.2536 ℃，磁体分别为 38.3711、74.2704 ℃，均与舍入值一致。这些数字源于本文对记录的计算，数据卡说明字段及采样条件。 |
| 90 | [18 · 电机热监测综述](https://doi.org/10.1109/OJIA.2021.3091870) | 充分 | [原文](https://ieeexplore.ieee.org/document/9463739) · 第 I.A 节 Sensor-Based Temperature Monitoring，第 204 页末至第 205 页左栏首段，尤其是原文引文 [12]–[15] 所在句及段末。原文明确指出，转子上的接触式温度传感器需要通过滑环、红外、蓝牙或 Wi-Fi 等专门途径传出信号，且转子测温装置集成难、占用安装空间。这直接支持稿件关于测温布线困难的表述。 |
| 92 | [17 · 全局辨识热网络](https://doi.org/10.1109/TEC.2015.2473673) | **部分** | [原文](https://www.researchgate.net/publication/282332970_Global_Identification_of_a_Low-Order_Lumped-Parameter_Thermal_Network_for_Permanent_Magnet_Synchronous_Motors) · 作者稿第 II 节末关于局部与全局辨识的比较，第 III 节图 2、第 III-A 节式（4）–（7）及第 III-B 节式（8）–（11）。图 2 以节点热容和支路热阻（热导的倒数）表示蓄热与传热。作者先指定损耗分配系数与电流、转速的关系，以及部分热阻与冷却液温度或转速的关系。第 II 节明确将预设函数关系的要求限定在全局 LPV 辨识，原句将其泛化到所有 LPTN。建议将后半句改为“在该文的全局参数辨识中，需预先选定部分热阻和损耗分配系数随工况变化的函数形式”。 |
| 92 | [8 · 深度残差测温](https://doi.org/10.1109/TPEL.2020.3045596) | **部分** | [原文](https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning) · 第 II-C 节式 (1)、第 V-B 节、第 VI 节。残差网络直接估计定子三处和磁体温度。式 (1) 定义跳连，模型没有显式输出热导或损耗。建议改为“神经网络可以从工况序列估计电机各部件温度”，若保留原意则改引热神经网络文献。 |
| 92 | [11 · 稳定深度动力学](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=1) | **部分** | [原文](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=5) · 第 3.1 节定理 1 及式（15）–（20），第 4.2 节图 5，第 4.3 节图 7。原文证明特定连续时间自治系统向平衡点指数收敛，并展示约束对长时预测的影响。定理没有分析离散积分器和步长，也没有给出受外部工况驱动的热模型稳定性结论。建议将后半句收窄为“对网络给出的向量场施加结构约束，可保证所学自治系统的平衡点稳定”。 |
| 128 | [17 · 全局辨识热网络](https://doi.org/10.1109/TEC.2015.2473673) | 充分 | [原文](https://www.researchgate.net/publication/282332970_Global_Identification_of_a_Low-Order_Lumped-Parameter_Thermal_Network_for_Permanent_Magnet_Synchronous_Motors) · 作者稿摘要、第 III-A 节、第 IV 节式（19）–（22）及末段、表 I。作者用约 40 小时的台架测量数据对 60 kW 永磁同步电机的四节点热网络进行全局辨识。第 IV 节说明了约束优化方法，表 I 列出热容、热阻和损耗模型系数，直接支持该句。 |
| 128 | [7 · 台架数据集](https://doi.org/10.34740/KAGGLE/DSV/2161054) | **部分** | [原文](https://arxiv.org/pdf/2001.06246#page=4) · Kaggle 数据卡 UPDATE 26.04.2021、Temperature Estimation based on this dataset。同期基准论文预印本第 2 页脚注 1、第 4 页第 III 节首段及摘要。数据卡可证数据已公开。基准论文明确链接同一 Kaggle 项目并比较多种监督学习方法，但用的是约 139 小时记录。2021 年 4 月扩充版增补 17 段，合计约 185 小时。数据卡本身不足以证明公开数据推动了比较。可改为“已有研究利用该台架的早期公开数据比较了多种监督学习方法”，并保留基准论文引文。 |
| 128 | [6 · 永磁体温度估计基准](https://doi.org/10.1109/TEC.2021.3052546) | **部分** | [原文](https://arxiv.org/pdf/2001.06246#page=4) · 作者预印本第 2 页脚注 1、第 4 页第 III 节及摘要。作者指出使用同一 Kaggle 项目的 139 小时记录并比较多种监督学习方法。这个事实不能证明数据公开促成了比较，也不能把 2021 年扩充版等同于该研究样本。 |
| 128 | [8 · 深度残差测温](https://doi.org/10.1109/TPEL.2020.3045596) | **部分** | [原文](https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning) · 第 I 节脚注 1、第 IV-A 节表 IV、第 V-A 节图 7。原文比较了多种网络并列出数据链接。与同句另外两条引文按一致口径判断，原文可支持已开展比较，不能证明数据公开促成了这些比较。 |
| 128 | [9 · 热神经网络](https://doi.org/10.1016/j.engappai.2022.105537) | 充分 | [原文](https://www.sciencedirect.com/science/article/pii/S0952197622005279/pdf#page=4) · 正式发表版第 4 页，第 2 节图 3、式（8）及其后对 γ 和 π 的定义、式（9）。原文明确用两个不同的前馈神经网络分别估计热导 γ 和功率损耗 π，并在式（8）中用两者更新节点温度。引文直接支持本句。原文网络输入包含当前温度估计，后一句将系数生成与四节点温度估计分开是本文的设计。 |
| 130 | [3 · 稀疏方程辨识](https://doi.org/10.1073/pnas.1517384113) | 充分 | [原文](https://arxiv.org/pdf/1509.03580#page=5) · PNAS 正式版摘要，作者预印本第 4–5 页式（5）、（7）至（9）及图 1。式（5）构造候选函数库，式（7）用稀疏回归选取各状态导数对应的非零系数，式（8）和（9）将所选项写为显式微分方程。该文直接支持前半句，后半句的等式约束另有引文。 |
| 130 | [10 · 约束稀疏回归](https://doi.org/10.1017/jfm.2017.823) | 充分 | [原文](https://sam.ensam.eu/bitstream/10985/17796/3/DYNFLUID_JFM_2018_LOISEAU.pdf#page=6) · 期刊摘要，作者存档稿第 2.2 节式（8）及该节末段、第 3 节式（20）。作者在稀疏回归中对系数施加线性等式 Cξ=d，说明如何用系数间关系表达物理约束，并以保持扰动动能的二次非线性项为例。该例直接支持“等式约束可保留部分物理结构”。下一句的电机换热互易性属于本文自行检验的问题。 |
| 132 | [4 · 神经常微分方程](https://proceedings.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html) | 充分 | [原文](https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf#page=1) · 会议论文 PDF 第1页，摘要及第1节 Introduction 式（2）与式前说明。式（2）将隐藏状态的导数写作 dh(t)/dt = f(h(t),t,θ)，式前明确说明该动力学由神经网络给出，直接支持句中神经常微分方程的表述。同句的通用微分方程另有引文，后文稳定性和收缩性论断亦不由此条承担。 |
| 132 | [12 · 通用微分方程](https://doi.org/10.48550/arXiv.2001.04385) | 充分 | [原文](https://arxiv.org/pdf/2001.04385v3#page=8) · arXiv v3 第 3 页式 (3)，第 2.1 节第 8 页式 (9) 和第 9 页图 1B。式 (3) 在已知机理模型的右端引入通用逼近器。式 (9) 保留已知的增长和死亡项，用神经网络拟合未知相互作用，图 1B 展示了网络输出与真实缺失项的对比。该实例直接支持正文所述做法。通用逼近器也可采用其他形式，正文加“可”字能明确适用范围。 |
| 132 | [11 · 稳定深度动力学](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=1) | 充分 | [原文](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=3) · 摘要，第 3 节式（9）–（10）及图 1，第 3.1 节式（12）和定理 1。作者联合学习向量场和正定 Lyapunov 函数，将网络输出投影到满足 ∇Vᵀf ≤ −αV 的半空间，直接支持此处陈述。该保证针对平衡点，后文两条热轨迹间的收缩界需要另行论证。 |
| 132 | [15 · 收缩理论](https://doi.org/10.1016/j.arcontrol.2021.10.001) | 充分 | [原文](https://arxiv.org/pdf/2110.00675#page=13) · 出版社摘要及作者公开稿第 13–14 页，定理 2.1、式 (2.3)–(2.4) 及证明、定义 2.2。定理给出一致正定度量下两条轨迹指数收敛的条件。稿件在相同输入和记忆下取常度量 M=C，由 AᵀC+CA=−2K ⪯ −2λC 满足式 (2.4)。引文紧随“收缩理论”，准确支持这一步。热导与热容给出的具体 λ 由稿件自行推导，不能据此推断清空工况记忆后的恢复速度。 |
| 134 | [2 · 工业卡尔曼滤波](https://doi.org/10.1109/TIE.2012.2236994) | 充分 | [原文](https://vbn.aau.dk/ws/files/72548112/Kalman.pdf#page=5) · 作者稿第 III-B、III-C 节，尤其是 III-C 首段，PDF 第 5 页。综述讨论感应电机和永磁同步电机的无传感器控制，明确指出扩展卡尔曼滤波广泛用于估计同步电机转子位置与转速，支持该句对电机状态观测的概括。下句的绕组测温与电压残差方案属于本文设计。 |
| 156 | [1 · 增广矩阵指数](https://doi.org/10.1137/100788860) | 充分 | [原文](https://eprints.maths.manchester.ac.uk/1591/1/alhi11.pdf#page=5) · 第 2 节，第 490–491 页，定理 2.1、式 (2.6)–(2.7)，尤其是第 491 页式 (2.9) 之前注明源自 Saad 命题 1 的分块等式。原文明确写出增广一列的指数分块等式。将其中的 A 和 c 分别换成 hAₖ 和 hbₖ，左上块为 exp(hAₖ)，右上块为 hφ₁(hAₖ)bₖ。由第 490 页式 (2.3) 后的积分定义，右上块正是常值输入的积分项 qₖ。两块与稿件第 158 行逐项相符。 |
| 222 | [14 · 对数范数](https://doi.org/10.1007/s10543-006-0069-9) | 充分 | [原文](https://www.researchgate.net/profile/Gustaf-Soederlind/publication/225764127_The_logarithmic_norm_History_and_modern_theory/links/543c2f210cf24a6ddb9833cb/The-logarithmic-norm-History-and-modern-theory.pdf#page=3) · 作者定稿第 1 节式 (1.1)、(1.5)–(1.8e)，尤其是第 3 页式 (1.6)。第 2 节第 5 页命题 2.3 后的时变矩阵说明。第 1 节用任意向量范数及其从属矩阵范数定义 μ。式 (1.6) 给出含扰动线性系统的范数上界，式 (1.7) 明确导数为右上 Dini 导数。作者说明该界也适用于时变矩阵。对稿件第 219 行取 x=e、r=0、A=A(u(t)) 即得所引不等式。 |
| 237 | [13 · Savitzky–Golay 滤波](https://doi.org/10.1109/MSP.2011.941097) | **部分** | [原文](https://www-inst.eecs.berkeley.edu/~ee123/fa12/docs/SGFilter.pdf#page=1) · 第 111–112 页 Least-Squares Smoothing of Signals，式（1）至（5）及式（6）后的矩阵解。原文给出局部多项式的最小二乘拟合，式（3）取中心平滑值 a₀。式（5）对拟合误差关于系数求偏导，未给出信号时间导数的估计步骤。局部拟合有直接依据，求导仅有间接依据。将导数用于回归是本文的实验选择。 |
| 237 | [16 · SciPy 数值计算](https://doi.org/10.1038/s41592-019-0686-2) | **部分** | [原文](https://arxiv.org/pdf/1907.10121#page=6) · Virtanen 等作者预印本第 6 页 optimize 条目和第 9 页 Numerical optimization 节。SciPy 官方 lsq_linear 文档开头的目标函数及 method='bvls' 说明。另见 Brunton 等作者预印本第 3.1 节 Code 1。原文介绍 SciPy 的优化与最小二乘功能，未给出阈值稀疏回归流程。官方文档确认 lsq_linear 可对系数施加上下界。项目 core/sindy.py 第 48–62 行在调用 BVLS 后另按阈值筛选并反复拟合。将 SciPy 引文放在整个“有界最小二乘稀疏回归”之后，未区分求解器和稀疏化方法的来源。 |
| 241 | [2 · 工业卡尔曼滤波](https://doi.org/10.1109/TIE.2012.2236994) | 充分 | [原文](https://vbn.aau.dk/ws/files/72548112/Kalman.pdf#page=3) · 作者稿第 II 节式（4）、（6）、（8）至（11），PDF 第 3 页。式（4）、（6）的状态转移矩阵和已知输入项分别对应本文每步的 Φ_k、q_k。式（8）至（10）给出创新校正与增益。原文式（11）采用简化协方差更新，本文采用在该增益下代数等价的 Joseph 形式。具体热模型、绕组观测矩阵和缺测规则由本文给出。 |
| 344 | [7 · 台架数据集](https://doi.org/10.34740/KAGGLE/DSV/2161054) | 充分 | [原文](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) · Kaggle 第 3 版，数据卡的更新记录、Context 与 Content。另核对项目数据清单及划分。数据源、2 Hz 采样与分段标识有据可查。由项目清单复核 69 段共 1,330,816 行。本文选择的 49 段和 95,498 步属于本研究的数据处理。 |
| 344 | [8 · 深度残差测温](https://doi.org/10.1109/TPEL.2020.3045596) | 充分 | [原文](https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning) · 第 7481 页脚注 1、第 III 节开头及表 I（第 7482 页）、图 4（第 7483 页）。原文指向同一 Kaggle 数据集并说明 52 kW 永磁同步电机台架和 2 Hz 采样。该文实验使用 140 小时数据，只支持出处和台架说明。稿中 1,330,816 行与 69 段应据所用数据集版本核对，49 段和端点数由本研究的划分与处理记录支持。 |
| 348 | [5 · Adam 优化算法](https://arxiv.org/pdf/1412.6980) | 充分 | [原文](https://arxiv.org/pdf/1412.6980#page=2) · 第 1 页摘要及第 2 页第 2 节、算法 1。原文提出 Adam，并给出基于梯度一阶矩和二阶原点矩估计、偏差校正及参数更新的算法。引文紧随 Adam，直接支持方法归属。固定记忆、三档窗口各更新 400 次及整段联合训练 100 轮属于本文实验设置，原文未给出这些安排。 |

## 18 条文献的书目核对

编号依照稿件的参考文献顺序。下表链接优先指向 DOI 或会议原文。需要修订的条目仍有可用的引文位置。

**[6 · 永磁体温度估计基准](https://doi.org/10.1109/TEC.2021.3052546)　修订**　原稿第 554 行

第554行题录与 IEEE 向 Crossref 登记的信息及帕德博恩大学著录一致。作者依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker。题名为 Data-Driven Permanent Magnet Temperature Estimation in Synchronous Motors With Supervised Machine Learning: A Benchmark，刊于 IEEE Transactions on Energy Conversion，2021年9月，第36卷第3期，第2059–2067页。原条目未列 DOI，可补 10.1109/TEC.2021.3052546。

将监督学习比较与数据发布日期分开。早期预印本第 III 节已明确样本为 139 小时。

**[7 · 台架数据集](https://doi.org/10.34740/KAGGLE/DSV/2161054)　修订**　原稿第 555 行

DataCite 注册记录与第 555 行相符。依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker，题名 Electric Motor Temperature，Kaggle 于 2021 年发布的版本，DOI 10.34740/KAGGLE/DSV/2161054。资源类型为数据集，刊会、卷期及页码均不适用。

将数据公开与“推动比较”的因果表述分开，注明版本和由本文计算的量。

**[8 · 深度残差测温](https://doi.org/10.1109/TPEL.2020.3045596)　修订**　原稿第 556 行

已核验。作者依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker。题名为 Estimating Electric Motor Temperatures With Deep Residual Machine Learning，刊于 IEEE Transactions on Power Electronics，2021 年 7 月，第 36 卷第 7 期，第 7480–7488 页。IEEE 于 2020 年 12 月 17 日在线发表，现有条目按卷期记为 2021 年正确。作者、题名、刊名、卷期及页码均相符，可补 DOI 10.1109/TPEL.2020.3045596。

在第 92 行将直接测温与生成热参数分开。第 128 行限于已做过的比较。

**[11 · 稳定深度动力学](https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=1)　修订**　原稿第 560 行

论文题名为 Learning Stable Deep Dynamics Models，发表于 Advances in Neural Information Processing Systems 第 32 卷（NeurIPS 2019）。会议论文 PDF 首页和作者提交的 arXiv 版均署名 Gaurav Manek、J. Zico Kolter，与第 560 行一致。官网摘要、BibTeX 和结构化作者字段将二人次序颠倒，建议保留论文首页顺序。官网 Metadata.json 的 page_first 和 page_last 为 11128 和 11136，建议据此补卷页。官网 BibTeX 页码为空，DBLP 另录为 11126–11134。会议版 DOI 为 UNVERIFIED，官网未列，Crossref 检索也未核实。10.48550/arXiv.2001.06116 对应 2020 年预印本。

区分连续系统的平衡点稳定性、数值积分稳定性和两条受迫轨迹间的收缩。

**[13 · Savitzky–Golay 滤波](https://doi.org/10.1109/MSP.2011.941097)　修订**　原稿第 562 行

唯一作者 Ronald W. Schafer。IEEE 收录题名为 What Is a Savitzky-Golay Filter? [Lecture Notes]，刊于 IEEE Signal Processing Magazine，2011 年 7 月，第 28 卷第 4 期，第 111–117 页，DOI 10.1109/MSP.2011.941097。第 562 行的作者、主标题、卷期、年份及页码均相符，省略了栏目名和 DOI。

将引文紧接局部多项式拟合，单列一阶求导步骤。参考文献可补栏目名 [Lecture Notes]。

**[16 · SciPy 数值计算](https://doi.org/10.1038/s41592-019-0686-2)　修订**　原稿第 565 行

PubMed 32015543 和作者预印本关联的正式刊本 DOI 一致。前三位署名依次为 Pauli Virtanen、Ralf Gommers、Travis E. Oliphant，后接等人，顺序及缩写正确。刊本题名为 SciPy 1.0: fundamental algorithms for scientific computing in Python，稿中副标题首字母大写属排版差异。Nature Methods，2020 年，17 卷 3 期，261–272 页，均正确。稿中未列 DOI，核实为 10.1038/s41592-019-0686-2。

引文放在 SciPy 的有界求解步骤，阈值筛选另引 [3]。

**[17 · 全局辨识热网络](https://doi.org/10.1109/TEC.2015.2473673)　修订**　原稿第 566 行

作者原稿署名依次为 Oliver Wallscheid、Joachim Böcker。题名 Global Identification of a Low-Order Lumped-Parameter Thermal Network for Permanent Magnet Synchronous Motors。IEEE Transactions on Energy Conversion，2016 年 3 月，第 31 卷第 1 期，354–365 页。DOI 10.1109/TEC.2015.2473673。第 566 行所列信息正确，未列 DOI。Crossref 将次作者转写为 Bocker，登记日期为 2015 年 9 月，正式卷期年份为 2016 年。

将预设函数的条件限定到该文的全局辨识实例。

**[1 · 增广矩阵指数](https://doi.org/10.1137/100788860)　保留**　原稿第 549 行

已核对期刊原文首页及曼彻斯特大学书目。作者依次为 Awad H. Al-Mohy 和 Nicholas J. Higham，题名为 Computing the Action of the Matrix Exponential, with an Application to Exponential Integrators，发表于 SIAM Journal on Scientific Computing，2011 年第 33 卷第 2 期，第 488–511 页。第 549 行所列信息一致，未列的 DOI 为 10.1137/100788860。

**[2 · 工业卡尔曼滤波](https://doi.org/10.1109/TIE.2012.2236994)　保留**　原稿第 550 行

经作者所在高校的论文库及作者稿核实，第 550 行六位作者依次为 F. Auger、M. Hilairet、J. M. Guerrero、E. Monmasson、T. Orlowska-Kowalska、S. Katsura。题名 Industrial Applications of the Kalman Filter: A Review，刊于 IEEE Transactions on Industrial Electronics，2013 年第 60 卷第 12 期，第 5458–5471 页。原条目各字段一致。原条目未列 DOI，核得 10.1109/TIE.2012.2236994。

**[3 · 稀疏方程辨识](https://doi.org/10.1073/pnas.1517384113)　保留**　原稿第 551 行

PNAS 出版页确认作者依次为 Steven L. Brunton、Joshua L. Proctor、J. Nathan Kutz，题名为 Discovering governing equations from data by sparse identification of nonlinear dynamical systems，刊于 Proceedings of the National Academy of Sciences，2016 年第 113 卷第 15 期，第 3932–3937 页。第 551 行所列各项一致。原条目未列 DOI，核实为 10.1073/pnas.1517384113。

**[4 · 神经常微分方程](https://proceedings.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html)　保留**　原稿第 552 行

第552行题名 Neural Ordinary Differential Equations、署名顺序、会名和年份均与原文一致。会议论文首页依次署名 Ricky T. Q. Chen、Yulia Rubanova、Jesse Bettencourt、David Duvenaud。官网书目将末位作者列作 David K. Duvenaud。论文集为 Advances in Neural Information Processing Systems 第31卷（NeurIPS 2018）。官网 JSON 标为6571–6583页，DBLP 标为6572–6583页，官网 BibTeX 页码字段留空，确切起始页 UNVERIFIED。会议版 DOI 为 UNVERIFIED，官网书目及 DBLP 均未列出。10.48550/arXiv.1806.07366 属于预印本。

**[5 · Adam 优化算法](https://arxiv.org/pdf/1412.6980)　保留**　原稿第 553 行

第 553 行与论文首页、ICLR 官方获奖公告及 DBLP 会议目录一致。作者依次为 Diederik P. Kingma 和 Jimmy Lei Ba（ICLR 与 arXiv 书目作 Jimmy Ba），题名 Adam: A Method for Stochastic Optimization，发表于 2015 年第三届 International Conference on Learning Representations（ICLR）。2014 年为预印本首次提交年份。DBLP 未列会议论文集连续页码，arXiv 第 9 版 PDF 共 15 页。已核实 DBLP 所链 DOI 10.48550/arXiv.1412.6980 指向 arXiv 版本。独立会议版 DOI 及论文集页码均为 UNVERIFIED，原条目未填这两项，宜保持。

**[9 · 热神经网络](https://doi.org/10.1016/j.engappai.2022.105537)　保留**　原稿第 558 行

第 558 行与出版方记录一致。作者依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker，题名为 Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning，刊于 Engineering Applications of Artificial Intelligence，2023 年 1 月，第 117 卷 A 部分，文章号 105537，无需另列页码。DOI 为 10.1016/j.engappai.2022.105537。原文首页注明 2022 年 11 月 1 日在线发表，按卷期著录为 2023 年正确。

**[10 · 约束稀疏回归](https://doi.org/10.1017/jfm.2017.823)　保留**　原稿第 559 行

剑桥大学出版社记录的作者依次为 Jean-Christophe Loiseau 和 Steven L. Brunton，题名为 Constrained sparse Galerkin regression，刊于 Journal of Fluid Mechanics，2018 年第 838 卷，第 42–67 页。DOI 为 10.1017/jfm.2017.823。第 559 行所列书目信息均吻合，原条目未列 DOI。

**[12 · 通用微分方程](https://doi.org/10.48550/arXiv.2001.04385)　保留**　原稿第 561 行

第 561 行与 2020 年 8 月 7 日的 arXiv:2001.04385v3 一致。作者依次为 Christopher Rackauckas、Yingbo Ma、Julius Martensen、Collin Warner、Kirill Zubov、Rohit Supekar、Dominic Skinner、Ali Ramadhan、Alan Edelman。题名为 Universal Differential Equations for Scientific Machine Learning。预印本于 2020 年 1 月 13 日首次提交，v1 署名八人，2020 年的 v2、v3 已列齐上述九人，2021 年的 v4 保持该顺序。所引预印本无刊会卷期及正式出版页码，arXiv DOI 为 10.48550/arXiv.2001.04385。

**[14 · 对数范数](https://doi.org/10.1007/s10543-006-0069-9)　保留**　原稿第 563 行

作者定稿、隆德大学书目与 Crossref 登记一致。唯一作者为 Gustaf Söderlind，题名为 The logarithmic norm. History and modern theory，发表于 BIT Numerical Mathematics，2006 年第 46 卷第 3 期，第 631–652 页。第 563 行所列信息准确，未列的 DOI 为 10.1007/s10543-006-0069-9。

**[15 · 收缩理论](https://doi.org/10.1016/j.arcontrol.2021.10.001)　保留**　原稿第 564 行

出版社页面核实作者顺序为 H. Tsukamoto、S.-J. Chung、J.-J. E. Slotine，题名为 Contraction theory for nonlinear stability analysis and learning-based control: A tutorial overview，刊于 Annual Reviews in Control，2021 年第 52 卷，第 135–169 页。与第 564 行著录一致。原条目未列 DOI，核实为 10.1016/j.arcontrol.2021.10.001。

**[18 · 电机热监测综述](https://doi.org/10.1109/OJIA.2021.3091870)　保留**　原稿第 567 行

已核对 IEEE 原文和 Crossref 登记。唯一作者为 Oliver Wallscheid，题名为 Thermal Monitoring of Electric Motors: State-of-the-Art Review and Future Challenges，发表于 IEEE Open Journal of Industry Applications，2021 年第 2 卷，第 204–223 页，未单列期号。稿件第 567 行所列信息一致，未列的 DOI 为 10.1109/OJIA.2021.3091870。

## 方法和文件

核验日期为 2026-12-25（UTC）。原稿采用 LaTeX 内嵌书目。[审计索引](.aris/citation-audit/inline.bib)逐条保留原始条目，供审计使用。只分析现行 main.tex。原稿、原版备份和两份 PDF 均未写入或编译。

按引言与相关工作、数学与方法、数据与训练三组复查。每个引用键单独联网评阅，再按完整命题统一判定。第 128 行 [8] 的初评支持“开展过比较”，终评按原句“推动”与同句 [6]、[7] 一致归入部分支持。不同条目的多次使用逐处计算。核验覆盖率只衡量能否对所引论断作出判断，不代表每个可选书目字段均已确认。

本次为同一模型系列的独立上下文复核，未做跨模型复审。部分来源使用作者公开稿或期刊摘要核实，未据缺失页码推断原文有误。各条核验依据、初判、终判与文件指纹保存在 [JSON 清单](CITATION_AUDIT.json)及[逐篇记录](.aris/traces/citation-audit/2026-12-25_run01/)。

### 本地复核

在项目根目录执行下列命令。脚本检查输入指纹、引用位置、逐篇记录、报告内本地链接、RIS 作者顺序，并用模拟网页元素测试检索、选择和导出逻辑。需要 Python 和 Node.js。未在桌面文献管理器中试导入。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 paper\.aris\citation-audit\verify.py
```
