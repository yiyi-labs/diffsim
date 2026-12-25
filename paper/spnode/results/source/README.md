# 图表源数据与字段说明

## 数据可用性

实验使用 W. Kirchgässner、O. Wallscheid 和 J. Böcker 发布的 [Electric Motor Temperature](https://doi.org/10.34740/KAGGLE/DSV/2161054)（Kaggle，2021，论文参考文献 7）。从 69 段记录中使用既定的 49 段开发工况。[整工况划分](../../../../artifacts/folds/splits.json)列明各折训练与留出工况。其余 20 段未用于此次分析。所有新增结果均为已有折模型的前向计算或归档指标的再汇总。

本目录随论文提供 14 份 UTF-8 CSV。小数点为点号，首行为列名。图 1、2 的结构源图及绘图代码与本目录一同提供，图 3 至图 5 可直接从下表所列的源数据重画。图 1 展示示意剖面，未使用设备照片或制造图纸。表 1、2 为模型定义，其余表格是论文印刷精度的数值。原始记录的再使用条件以原发布页为准。

## Code availability

图表的重算代码与[复现说明](../../README.md)随研究工作区提供。可从[分析口径](../../display_plan.md)、[折外回放](../../source_data.py)、[表格计算](../../tables.py)、[图形定义](../../figures.py)、[热路与模型结构](../../architecture.py)和[独立核验](../../verify.py)追溯到各图表。[核验记录](../verification.json)列明输入摘要、重算误差和文件 SHA-256。

## 图与来源

| 对象 | 文件及含义 |
|---|---|
| 图 1、2 | [热路源图](../../figures/thermal.svg)和[网络源图](../../figures/system.svg)。与[热参数网络](../../../../th/model.py)和[观测器](../../../../spnode/tes.cpp)对应。 |
| 图 3a | [fig3_error.csv](fig3_error.csv) 中 pid 为工况编号，seconds 从首启起算。三个模型列均为折外平均预测减实测，单位为 ℃。工况 11 由[转速变化](../course/selection.csv)选出，未按模型误差选例。 |
| 图 3b | [fig3_records.csv](fig3_records.csv) 每行是一段开发工况。对该段的每次留出预测分别求磁体 RMSE（℃），再平均。图中细线对应同一行。黑色横线为工况中位数。 |
| 图 4 | [fig4_first_hour.csv](fig4_first_hour.csv) 含三种模型在四个时段的 12 个估计与工况重采样区间。限定有一小时以后数据的 46 段，排除 3 段不满足时长要求的记录，各时段使用同一批工况。 |
| 图 5 | [fig5_history.csv](fig5_history.csv) 包含 180 个点。matched 保留历史，reset 清空历史。每种方法分别使用同一批 245 个窗口的全体端点。图中符号错开以便区分重合曲线，连线经过所有分钟，无平滑。区间保存在文件中，图上只画点估计。 |
| 图 4、5 | [record_sse.csv](record_sse.csv) 是按工况、折、种子、时间段汇总的平方误差。[paired_intervals.csv](paired_intervals.csv) 记录 SP-NODE 相对另外两种方法的 RMSE 配对差及区间。 |

begin_min 与 end_min 表示起止分钟，左开右闭。continuous 的零点为首启时刻，matched 与 reset 的零点为窗口切点。n 为每条记录在该时段内的端点数，sse_C2 为磁体平方误差之和（℃²）。同一工况内五个窗口可以重叠。records 和 endpoints 为单次预测覆盖的工况数和端点数。fold 的首字母表示划分，seed 为 0 表示确定性拟合。种子和划分不增加样本数。

RMSE_C 为时段内合并平方误差再开方的磁体 RMSE（℃），low_C 和 high_C 是按工况重采样 5,000 次的第 2.5 和 97.5 百分位数。每次重抽整段工况，方法之间共享抽样结果，先逐种子评分，再平均种子和划分。diff_C 为 SP-NODE 减对照，负值表示 SP-NODE 的误差较小。时段区间用于描述，没有进行跨分钟的多重检验。图 4 误差线是各方法自身的区间，正文中的差异判断来自配对差区间。

## 表与来源

| 表 | 源数据 | 单位与解释 |
|---|---|---|
| 1 | [结构约束](table1_paradigm.csv) | 模型定义和结构约束 |
| 2 | [网络层](table2_net.csv) | 输入、隐藏层、输出维数和参数个数 |
| 3 | [主结果](table3_main.csv) | pm 为磁体，four 为四温，误差单位为 ℃，reduction 为百分比。分划分的配对差见[主表区间](../main_intervals.csv)。 |
| 4 | [回放](table4_replay.csv) | 历史长度为分钟，磁体 RMSE 为 ℃，风险为百分比 |
| 5 | [观测条件](table5_kalman.csv) | 各起点及校正方式的磁体 RMSE（℃） |
| 6 | [初温消融](table6_anchor.csv) | 轭齿联合与磁体 RMSE（℃） |
| 7 | [风险](table7_risk.csv) | severe_pct 为高温端点中严重低估的百分比，unconfirmed_pct 为未确认窗口的百分比 |
| 8 | [单步推理](table8_speed.csv) | us 表示微秒，ms 表示毫秒，pct 为实测最大值占 5 秒的百分比。详见[时间直方图](../supplement/timing_histogram.csv)。 |

## Data availability

The original measurements are available from Kirchgässner, Wallscheid and Böcker, *Electric Motor Temperature* (Kaggle, 2021), [doi:10.34740/KAGGLE/DSV/2161054](https://doi.org/10.34740/KAGGLE/DSV/2161054). The accompanying source files contain the per-record errors, time-resolved estimates and bootstrap intervals for Figs. 3–5 and the values in Tables 1–8. The editable schematics for Figs. 1 and 2 and the analysis scripts accompany the manuscript.

## 中文核对

本地随稿包提供了结果源数据和代码。新增材料尚未公开存储，未分配独立 DOI，也未声明新的再分发许可。若后续向外部期刊投稿，需要作者确认发布范围、代码许可和长期存储位置。
