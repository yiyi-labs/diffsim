# 《算出测不到的温度》修订稿复现说明

[论文 PDF](../main.pdf) · [双栏 LaTeX](../main.tex) · [核验记录](results/verification.json)

[引文与论证修订说明](../CITATION_REVISION.md)列明修改及对应证据。现稿共 19 条文献、28 处引用。参考文献中的期刊名、会议名或预印本标识可点击，数据集点击 DOI。现稿使用下方的 verify.py 复核。

正文 7 页，参考文献 1 页，含 [5 幅图](figures)和 8 张表。双栏版芯参考 [CVPR 作者指南](https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines)。

## 比较口径

五张跨方法表按 SP-NODE、LPTN、SINDy 的顺序排列。表 1 对照建模假设。表 3 比较相同传感信息和观测结构下的折外误差。表 5 在相同无历史切点上逐行改变初温信息与校正规则。表 7 比较高温低估和未确认风险。表 8 比较同一硬件环境中的单步耗时。表 2、4、6 分别说明 SP-NODE 的参数结构、历史回放和初温消融，均只涉及这一种模型。

- 两次三折覆盖相同的 49 段开发工况。每次三折中，每段恰好留出一次。SP-NODE 每个种子先合并留出工况的平方误差与计分点数，计算 RMSE 后再对三个种子取均值。两个确定性对照各用自己的训练折估计值。正文对两次三折的同一指标等权平均。降幅为 100 ×（1 − SP-NODE 均值 / 对照均值），先算后舍入。划分代号仅出现在复现文件中。
- 连续全程共 95,498 个计分端点。首启后 5 分钟用每段最初 60 步，60 分钟之后的比较含 46 段工况的 60,756 个端点。同窗保留历史与无历史重启共享 245 个半小时窗口，各含 88,200 个端点。重叠窗口按既定规则重复计分，统计推断保留整段工况。
- 表 3 的[配对区间与三模型绝对值](results/main_intervals.csv)每行对应一次三折中的一项指标。差值为 SP-NODE 减对照，单位为 ℃。用种子 48013 生成 5,000 次工况配对重采样，给每段内全部种子、切点和模型相同的抽样重数。每次三折分别求第 2.5 和 97.5 百分位数。降幅旁的 † 表示至少一个区间包含零。32 个区间中，28 个重算后与[项目记录](../../artifacts/comparison/paired.csv)核对，另 4 个基于相同的[逐工况记录](../../artifacts/comparison/profiles.csv)补算一小时后的误差。
- 这些是已知开发工况的回顾性折外结果。没有使用历史外部验证和测试记录。49 段全量校准的研究模型不参加排名。三种方法共享观测结构、测温时刻与评分窗口，分别使用对应训练折的校准。模型规模、优化方法与训练成本不同。没有可供独立验证的同机物理参数，依据[原方案](protocol.md)和[范围修订](scope.md)只评估这三种动力学。
- 完整观测器由轭齿锚定初温、绕组校正与磁体融合读出组成。内部代码名为 TES，无单侧上调。模型实现见[动力学](../../th/model.py)、[初态和修正](../../spnode/initial.py)、[电气读出](../../spnode/electric.py)、[交叉拟合](../../spnode/calibrate.py)和[在线执行](../../spnode/tes.cpp)。无历史重启模拟运行中途清空状态。无缺口续算与断电期间热历史缺失的物理含义不同。

## 复现实验的实现细节

SP-NODE 每折独立训练三次，随机种子为 11、22、33。两套三折共得到 18 组动力学权重，校准观测器时固定。预设的十项验收指标在两套划分中各通过四项。各项阈值、实测值和判断见[原始验收记录](../../artifacts/spnode/evidence/verdict.csv)。

表 8 的计时使用 Intel Core Ultra 9 285H 上的同一逻辑核，采用 GCC 13.2.0 编译的双精度 C++ 共用内核。预热后交错回放三遍，计时从读取内存中的一个输入区间开始，到输出四个温度为止，不计入参数加载、初始状态构造和 Python 调用。每种观测条件下，SP-NODE 合计 1,718,964 步，LPTN 和 SINDy 各 572,988 步。

完整观测器的最长单步耗时分别为 24.23、1.65 和 5.58 毫秒。抽检 60 段轨迹，四温与参考实现的最大绝对差低于 1.5 × 10⁻¹¹ ℃。SP-NODE 递推状态占 376 字节。详见[计时分布](results/supplement/speed.csv)、[实现对齐记录](results/supplement/agreement.csv)和[编译参数](results/supplement/audit.json)。

## 图表源数据

[逐图表索引、数据获取与字段字典](results/source/README.md) · [分析口径](display_plan.md) · [回放记录](results/source_data.log)

图 1 给出四个测温部位和模型热路的对应关系。图 2 给出统一的 SP-NODE 计算图。图 3 将转速变化最大的工况与 49 段逐工况配对结果并列，灰线连接同一段工况。图 4 关注首小时四个互不重叠的时段，使用时长超过一小时的同一批 46 段记录。图 5 比较同窗连续运行和无历史重启，两幅图均包括三种方法。每个点按全部 245 个窗口计算逐分钟 RMSE。

表 3 的两次三折区间沿用原协议，各自计算。解释性时段分析将两次三折视为同一批工况的重复预测，工况抽样重数在三种方法和两次三折间共享，每次抽样对两套划分的指标等权平均。图 4 误差线为该均值的百分位区间。时段的成对差值另外给出，未按结果重新选择时间段。图 4 固定长工况样本，表 3 的首启短期结果使用全部工况，两处样本量不同。

## 直接核验与编译

从项目根目录 sim 在 Windows PowerShell 中执行。现有环境为 Python 3.10.5 CPU、[项目依赖](../../requirements.txt)、PyMuPDF 1.28.2、Tectonic 0.17.0 和 MinGW-w64 GCC 13.2.0。字体使用 Windows 宋体、黑体、楷体、Times New Roman、Arial，绘图另用微软雅黑。首次运行 Tectonic 可能需要联网取得宏包。已有矢量图可直接参与编译。

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -X utf8 paper/spnode/tables.py
& $python -B -X utf8 paper/spnode/verify.py
New-Item -ItemType Directory -Force -Path runs/paper-pdf | Out-Null
$previous = $env:FONTCONFIG_FILE
try {
  $env:FONTCONFIG_FILE = (Resolve-Path -LiteralPath paper/spnode/fonts.conf).Path
  tectonic --keep-logs -o runs/paper-pdf paper/main.tex
} finally {
  $env:FONTCONFIG_FILE = $previous
}
~~~

[tables.py](tables.py) 对照归档与新增 CSV 检查六张结果表的 106 个数值。默认只读。附加参数 `--intervals runs/main_intervals.csv` 可另存表 3 的配对结果。[verify.py](verify.py) 还检查外折交集、逐工况聚合、时间直方图分位数、可观测性矩阵、模型方程、图表、引用与 PDF 嵌入字体。它核验 paper/main.pdf，单独编译的 PDF 可在 runs/paper-pdf 查看。[字体配置](fonts.conf)供 Windows 编译使用。Tectonic 会提示访问本机字体的绝对路径，复现排版需相同字体。重新编译产生的元数据可能不同。已归档 [TeX 日志](results/compile.log) 和 [实验日志](results/experiment.log)。

## 从归档折模型重新计算

以下命令只需既有模型、校准、封存划分及开发工况。重算请指定新的输出目录。逐分钟汇总单独指定 CSV 文件。再次复现可将 01 换成其他编号，保留本轮原始记录。训练与校准复现另见 [项目说明](../../README.md)。

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -X utf8 paper/spnode/experiment.py runs/paper-bench01
& $python -B -X utf8 paper/spnode/sensitivity.py runs/paper-sensitivity01
& $python -B -X utf8 paper/spnode/sensitivity.py runs/paper-minutes01.csv --minutes
& $python -B -X utf8 paper/spnode/course.py runs/paper-course01
& $python -B -X utf8 paper/spnode/source_data.py runs/paper-source01
& $python -B -X utf8 paper/spnode/tables.py --export runs/paper-source01
~~~

- [source_data.py](source_data.py) 调用冻结模型重新回放，只计算图表所需的误差。图 4、5 的 31,240 条工况时段记录可从 [record_sse.csv](results/source/record_sse.csv) 检查。图 5 与原存档的 360 个逐分钟估计逐项核对。图 3 从既有开环记录构造，表 8 来自同机统一测量的原计时结果。
- [experiment.py](experiment.py) 与 [bench.cpp](bench.cpp) 在临时目录编译共用内核。O 代表真实四温开环，W 代表起点四温均取绕组且随后按步覆盖绕组，T 代表完整 TES。绝对耗时随机器与系统负载而变。归档的 [精度](results/supplement/accuracy.csv)、[配对差](results/supplement/paired.csv)、[逐工况](results/supplement/profiles.csv)、[分钟曲线](results/supplement/curves.csv)、[计时汇总](results/supplement/speed.csv)、[计时直方图](results/supplement/timing_histogram.csv) 和 [数值一致性](results/supplement/audit.json) 支撑图 3、5 和表 5、8。
- [sensitivity.py](sensitivity.py) 从冻结的热转移矩阵计算第 4.4 节的初温响应。默认检查第 1、5、30 分钟的 4,410 个矩阵。逐分钟模式共计算 44,100 个矩阵，检查全部满列秩并核对 4,410 个共同检查点，随后保存 30 行汇总。
- [course.py](course.py) 按原始转速序列的区间变化选择展示工况，在 [course](results/course) 写出图 3 的示例轨迹、热导分箱、临界电流、六折 SINDy 耦合检查及选取依据。归一化临界电流来自拟合方程的极点，不能作为硬件额定值。
- [三模型统计](../../artifacts/comparison/summary.csv)、[折划分](../../artifacts/folds/splits.json)、[观测消融](../../artifacts/spnode/evidence/TH_summary.csv)、[配对区间](../../artifacts/spnode/evidence/TH_paired.csv)、[历史回放](../../artifacts/spnode/evidence/history_summary.csv)、[压力测试](../../artifacts/spnode/evidence/field_summary.csv)、[验收记录](../../artifacts/spnode/evidence/verdict.csv) 共同支撑各数值表和讨论。更多逐工况结果见[原始三模型对照说明](../三模型对照.md)。

## 重新绘图

图源读取本目录的已归档 results。重新绘图将更新本目录 figures 内同名文件。绘图时使用 [nature-skills](https://github.com/Yuan1z0825/nature-skills) 的 nature-figure 面板检查脚本，版本对应仓库提交 55d0a6443a684f5d820c710f002e9f40b427f203。默认从用户目录 .codex/skills 加载，设置 CODEX_HOME 时从其 skills 子目录加载。

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -X utf8 paper/spnode/figures.py
$tools = Join-Path $HOME '.codex/skills/nature-figure/scripts'
& $python -B -X utf8 "$tools/validate_figure.py" paper/spnode/figures.py
foreach ($item in Get-ChildItem -LiteralPath paper/spnode/figures -Filter '*.pdf') {
  & $python -B -X utf8 "$tools/audit_pdf_text.py" $item.FullName --min-pt 7
  & $python -B -X utf8 "$tools/audit_figure_collisions.py" $item.FullName --json-out (Join-Path $item.DirectoryName ($item.BaseName + '.collision.json'))
}
~~~

图 1 至图 5 均保存为矢量 PDF、可编辑 SVG、600 dpi TIFF 和 PNG。多面板图另有对齐报告。[绘图检查](results/figure_checks.txt)包含字号、碰撞、SVG 和静态预检结果。结构图最小字号为 7.42 pt。图宽按本文单栏和双栏版芯分别设为 83.34 mm 和 174.625 mm，预检提示这两个宽度区别于 89 mm 和 183 mm 的默认值。正文嵌入矢量 PDF。图 1 的局部剖面用于说明四个位置，不能推断试验机的设计尺寸、槽数和磁极数。
