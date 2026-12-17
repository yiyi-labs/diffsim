# 结构保持 Neural ODE：永磁同步电机温度虚拟传感器

永磁体装在高速旋转的转子上，量产电机无法直接测温。本项目以四节点热网络常微分方程为骨架，

$$C\,\dot T = -\big(L(u) + G_b(u)\big)\,T + p(u) + g_c T_c + g_a T_a,$$

由神经网络只学习随工况变化的热导与热源：能量守恒与热导互易由结构保证，误差对任意输入指数收缩，模型从电流、电压、转速以及冷却液和环境温度连续推算永磁体、定子轭、定子齿与绕组四处温度。数据为 Kaggle [Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)（133 万条记录、69 段工况，CC BY-SA 4.0）。

测试集 10 段工况，从实测初值开环积分：

| 模型 | 永磁体 RMSE | 95% 分位误差 |
| --- | --- | --- |
| **结构保持 Neural ODE** | **1.64 ℃** | **2.22 ℃** |
| 物理约束 SINDy | 1.91 ℃ | 2.42 ℃ |
| 集总参数热网络 | 2.86 ℃ | 3.52 ℃ |

## 目录

```text
paper/        课程论文：main.tex、main.pdf，figures/make_figures.py 从结果数据绘制全部图表
core/         模型代码：数据层、5 s 精确离散求解器、集总参数热网络、物理约束 SINDy、
              结构保持 Neural ODE、定子测温卡尔曼校正、结果导出
notebooks/    lptn → sindy → ode 训练三个模型，export 在测试集上评估并写出结果数据
data/         manifests/（来源、哈希、数据划分）与 processed/（69 段工况，2 Hz）
artifacts/    三个模型的权重与结果数据 inverse/pipeline.json
scripts/      prepare_data.py（原始 CSV → data/processed）、run_notebooks.py（依次运行四个 notebook）
```

lptn、sindy、ode 和 export 中的模型源码以 `%%writefile` 写入 `core/`，修改模型就修改 notebook 里对应的单元格。

## 复现

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py        # 可选：由 data/raw/measures_v2.csv 重建 data/processed
.\.venv\Scripts\python.exe scripts/run_notebooks.py       # lptn → sindy → ode → export
.\.venv\Scripts\python.exe paper/figures/make_figures.py  # 重绘论文图表
```

训练时每组配置、每个种子都会把检查点存到 `artifacts/checkpoints/notebooks/`，中断后重跑会跳过已完成的部分；把 notebook 开头的 `RETRAIN` 改为 `True` 即全部重新训练。论文用 XeLaTeX 或 Tectonic 编译 `paper/main.tex`。
