# SP-NODE 永磁同步电机温度估计

当前研究基线是完整的 **SP-NODE**。内部热动力学 TH 负责推进磁体、定子轭、定子齿与绕组四节点温度。TES 在起点估计未知热状态，沿用轭齿物理锚定和共同轨迹修正，再结合右端绕组校正与电气读出估计磁体温度。模型未加单侧上调。TH 仅作为内部模块保留。

**研究结果请先读[三模型公平对照](paper/三模型对照.md)**。SP-NODE、LPTN、SINDy 在相同工况、同一传感器时钟、相同观测配置下分别校准。表内是磁体后验 RMSE，单位为 ℃，每格为 f / r 两套整工况三折结果。

| 完整 TES | SP-NODE | LPTN | SINDy |
|---|---:|---:|---:|
| 首启连续全程 | 1.6368 / 1.6205 | 2.7192 / 2.6486 | 2.5975 / 2.5733 |
| 同窗保留历史 30 分钟 | 1.0444 / 1.1521 | 2.4506 / 2.3620 | 2.3479 / 2.3646 |
| 清空历史重启 30 分钟 | 3.8203 / 3.7671 | 4.3872 / 4.2322 | 4.7068 / 4.2721 |

两套划分均来自同一批 49 条开发工况，已用于早期研究。重启相对 SINDy 的 r 划分配对区间跨零。SP-NODE 的原验收两套各通过 4/10 项，高温低估与恢复时间仍有限制。默认模型仅用于研究，外部验证与测试继续封存。详见[观测器研究与工程报告](artifacts/spnode/研究报告.md)。

## 默认入口

在 sim 根目录使用现有 Windows x64 环境。按原环境复建时用 Python 3.10 与 [requirements.txt](requirements.txt)，训练求解器需要支持 AVX2 和 FMA 的 x86-64-v3 CPU。项目随附三个数值库和 C++ 源码。

~~~powershell
.\.venv\Scripts\python.exe -B -m spnode
.\.venv\Scripts\python.exe -B -m spnode --profile 27
.\.venv\Scripts\python.exe -B scripts/run_notebooks.py
~~~

~~~python
import spnode
net = spnode.load()
# raw 为 10n × 7 的 2 Hz 传感器记录，tw 为 n + 1 个边界绕组温度
posterior = net.predict(raw, tw)
~~~

[在线接口](spnode/API.md)包含可直接运行的合成样例、流式更新、缺测、快照恢复与折模型加载。兼容入口 observer 指向同一 SP-NODE。默认参数用 49 条完整开发记录校准，示例回放只核对工程行为。论文对照始终使用对应工况的折外模型。

## 复现

PowerShell 脚本将新日志与结果写入 runs 下的独立目录。每次指定未使用的名称。默认流程无需重新训练动力学。

~~~powershell
.\scripts\reproduce.ps1 -RunName comparison01
.\scripts\reproduce.ps1 -RunName research01 -Train -Field
~~~

1. 默认流程重新拟合全量 TES，核对合并参数包，检查因果、缺测、在线与批量一致性、快照和回放，再用封存的 30 组动力学重算折内校准和折外结果。比较包含真实初温开环、未知初温开环、固定全 Q、物理动态 Q 和完整 TES。输出 comparison、tables、model 与日志。
2. 加上 -Train 会先在独立目录复训 49 条开发记录的内部热动力学和 LPTN、SINDy 各 6 折，逐张量对照归档，并用复训的全量权重校准。外折评价统一读取已核验的冻结权重。18 个 SP-NODE 外折动力学包始终复用，脚本不重新训练它们。训练记录和输入划分随项目提供。
3. 加上 -Field 会重放工况外的传感器异常与不同长度历史，核对已归档结果，并重新测量在线延迟与资源。默认并发数为 4，可用 -Workers 降低并发。计时受机器负载影响。
4. 仅重建论文表时，在根目录运行下方第一条命令。仅在需从源码重编数值库时运行第二条命令，它会更新三个 DLL，须先关闭占用这些库的进程。已在隔离目录用 MinGW-w64 GCC 13.2.0 核对。训练积分器按原实现启用 FMA，两个观测内核关闭乘加收缩。

~~~powershell
.\.venv\Scripts\python.exe -B -m spnode.report artifacts/comparison runs/tables01
.\scripts\build.ps1
~~~

## 研究资产

| 位置 | 内容 |
|---|---|
| [spnode](spnode) 与 [th](th/README.md) | 训练求解器、动力学、校准、在线推理、折外评价、统计和工程检查 |
| [core](core) | 共用数据层、LPTN 与 SINDy。原课程论文依赖的模型与绘图接口单独保留 |
| [artifacts/spnode](artifacts/spnode) | 整体参数包、来源与布局、D / S / TE 校准、工程核验、原结构消融与压力测试证据 |
| [artifacts/folds](artifacts/folds) | 训练及留出编号、折模型、训练参数、日志和复训核对 |
| [artifacts/comparison](artifacts/comparison) | 三模型原始统计、逐工况及逐种子结果、对照模型校准、配对区间与[复核记录](artifacts/comparison/verification.json) |
| [paper/comparison](paper/comparison) | 本轮中文表格、逐工况敏感性、核验表与 LaTeX 主表 |
| [notebooks](notebooks) | 四个只读实验入口。现行单元在内存执行，历史课程内容以静态材料保留，禁止自动写回模型源码 |

原数据为 [Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)，采用 CC BY-SA 4.0。保留 data/raw/official_dataset.zip、[数据清单](data/manifests/data_manifest.json)、原始划分与 69 条处理后记录。常规复现直接使用现有开发记录。scripts/prepare_data.py 是从原始 ZIP 或 CSV 重建全部数据的工具，常规研究流程不执行该脚本。原始 ZIP 位于本机 Git 忽略目录，移交完整离线项目时请连同 ZIP 一起复制。

[课程论文修订稿](paper/main.pdf)及[双栏源码](paper/main.tex)使用 49 段开发工况的三模型折外结果。完整网络、初温约束、逐步耗时、可辨识性与历史回放的复现步骤见[论文实验与核验](paper/spnode/README.md)。

论文插图见[矢量图与可编辑图源](paper/spnode/figures)，统计口径见[图表数据说明](paper/spnode/results/source/README.md)。
