# 电机热数字孪生 · 传统物理热网络模型：背景与设计说明

> 本文档供协作分析使用。它完整描述了项目背景、数据、传统模型（物理热网络 / 灰箱模型）的全部公式与实现、当前结果、已做的诊断实验和已知可疑点。第 12 节列出需要分析的问题，附录给出核心代码原文。
>
> 代码仓库：https://github.com/yiyi-labs/diffsim （主要文件 `src/thermotwin/inverse.py`）

---

## 1. 项目背景

**课程**：微分方程课程作业。重点是用微分方程解决实际问题，不追求前沿科研性。

**实际问题**：电动汽车驱动电机（永磁同步电机，PMSM）中，转子上的永磁体过热会退磁，导致扭矩永久下降。永磁体装在高速旋转的转子上，量产车上无法安装温度传感器；定子侧（绕组）通常可以装。

**目标**：用电流、转速、冷却液温度等车上能测到的量，通过微分方程实时算出 4 个部件的温度，尤其是永磁体温度，相当于一个“虚拟温度传感器”。在此基础上给出工程结论：热失控临界电流、不同冷却条件下的安全电流包络。

**整体技术路线**：

```
Kaggle 实测数据 → 特征提取与平滑 → 反问题参数估计 → ODE 正演与预测 → 拟合优度、残差与稳定性诊断 → 工程决策
```

项目中有三个模型，共用同一个 4 节点热网络 ODE 骨架 $C\,\dot T = A(u)\,T + b(u)$，区别只在右端系数的来源：

| 模型 | 系数来源 | 测试 RMSE |
|---|---|---|
| 物理热网络（传统，本文档的分析对象） | 按物理公式写出，13 个常数参数，用输出误差最小二乘反演 | 4.09 ℃ |
| 约束 SINDy | 从候选项库中稀疏回归，系数带物理符号约束 | 2.34 ℃ |
| 结构保持 Neural ODE（最终模型） | MLP 根据当前输入输出热导和热源，softplus 保证为正 | 1.78 ℃ |

**待解决的疑问**：一般来说，一个合理建立的传统热网络（LPTN）在这个数据集上不应该比数据驱动模型差这么多。需要确认传统模型的公式、实现或建模选择是否有问题，以及如何合理地改进它。

---

## 2. 数据

**来源**：Kaggle “Electric Motor Temperature”（https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature），版本 3，许可证 CC BY-SA 4.0。由帕德博恩大学 LEA 实验室在测试台上采集，电机是某德国整车厂（OEM）的样机，额定功率约 52 kW。工况是人为设计的驾驶循环：在“转速–扭矩”平面上随机游走，用来模拟真实驾驶。

**规模**：1,330,816 行 × 13 列，无缺失值；采样频率 2 Hz（Δt = 0.5 s）；69 段独立工况（`profile_id`），每段 18 分钟到 6 小时，总计约 185 小时。原始文件不含时间列，时间按“段内行号 × 0.5 s”重建。

**列与用途**：

| 列 | 含义 | 范围 | 用途 |
|---|---|---|---|
| `pm` | 永磁体表面温度（代表转子温度） | 21–114 ℃ | 状态 $T_{pm}$ |
| `stator_yoke` | 定子轭温度（最外圈，紧贴水套） | 18–101 ℃ | 状态 $T_y$ |
| `stator_tooth` | 定子齿温度 | 18–112 ℃ | 状态 $T_t$ |
| `stator_winding` | 定子绕组温度 | 19–141 ℃ | 状态 $T_w$ |
| `coolant` | 冷却液温度 | 11–102 ℃ | 边界 $T_c$ |
| `ambient` | 环境温度 | 9–31 ℃ | 边界 $T_a$ |
| `i_d`, `i_q` | dq 轴电流 | −278–0 A；−293–302 A | 铜损 |
| `u_d`, `u_q` | dq 轴电压 | −131–131 V；−25–133 V | 铁损候选项 |
| `motor_speed` | 转速 | 约 0–6000 rpm | 铁损、对流 |
| `torque` | 扭矩（由电流电压推算，非直接测量） | — | **不使用**，避免信息泄露 |
| `profile_id` | 工况段编号 | — | 划分单位 |

**数据划分**（按整段随机划分，seed = 30，划分不依据任何模型结果）：

| 集合 | 段数 | 采样点 | 时长 | profile_id |
|---|---|---|---|---|
| 训练 | 49 | 955,242 | 132.7 h | 其余 49 段 |
| 验证 | 10 | 200,657 | 27.9 h | 36, 20, 75, 26, 24, 45, 54, 73, 58, 55 |
| 测试 | 10 | 174,917 | 24.3 h | 21, 19, 18, 7, 47, 3, 76, 4, 31, 46 |

---

## 3. 传统模型的设计

### 3.1 建模假设

- **集总参数**：每个部件视为温度均匀的一个节点，共 4 个节点。节点顺序为 $T=(T_{pm},T_y,T_t,T_w)$，下标 0–3。
- **归一化**：绕组热容固定为 $C_w\equiv1$，其余热容 $C_{pm},C_y,C_t$ 是相对于绕组热容的比值（只有比值可辨识）。因此热导 $g$ 的单位是 1/s，热源系数 $a$ 的单位是 K/s，都是“除以 $C_w$ 之后”的量。
- **边界**：冷却液温度 $T_c$ 和环境温度 $T_a$ 作为已知的边界输入（Dirichlet 型）。

### 3.2 输入特征与预处理（`decimate`）

- **降采样**：每 10 个原始点（5 秒）合成一格，步长 $h=5$ s。理由是辨识出的最快模态远慢于 5 s。
- **输入**：取 5 秒块内的**平均值**。非线性特征先逐点计算再平均（例如先算 $I^2$ 再平均），以保持能量一致。
- **温度**：取块**端点**处的测量值。

| 特征 | 定义 | 缩放 |
|---|---|---|
| $T_a$ | `ambient` | ℃ |
| $T_c$ | `coolant` | ℃ |
| $I^2$ | $(i_d^2+i_q^2)/10^4$ | A²/10⁴ |
| $\omega$ | $\lvert n\rvert/1000$ | krpm |
| $\omega^2$ | $(n/1000)^2$ | krpm² |
| $\lvert u\rvert^2$ | $(u_d^2+u_q^2)/10^4$ | V²/10⁴ |

### 3.3 方程（M0，最终选中的版本）

**磁铁：**
$$C_{pm}\dot T_{pm} = g_{pt}(1+\kappa\omega)(T_t-T_{pm}) + g_{pw}(T_w-T_{pm}) + g_{pc}(T_c-T_{pm}) + g_{pa}(T_a-T_{pm}) + a_{p2}\,\omega^2 + a_{pI}\,I^2\omega$$

**轭：**
$$C_y\dot T_y = g_{ty}(T_t-T_y) + g_{yw}(T_w-T_y) + g_{yc}(T_c-T_y) + a_{y1}\,\omega + a_{y2}\,\omega^2$$

**齿：**
$$C_t\dot T_t = g_{pt}(1+\kappa\omega)(T_{pm}-T_t) + g_{ty}(T_y-T_t) + g_{tw}(T_w-T_t) + g_{tc}(T_c-T_t) + a_{t1}\,\omega + a_{t2}\,\omega^2$$

**绕组：**
$$1\cdot\dot T_w = g_{pw}(T_{pm}-T_w) + g_{tw}(T_t-T_w) + g_{yw}(T_y-T_w) + g_{wc}(T_c-T_w) + a_{cu}\,I^2$$

各项的物理含义：

| 项 | 含义 |
|---|---|
| $g_{pt}(1+\kappa\omega)$ | 磁铁↔齿，穿过气隙的对流换热，转速越高越强。**这是唯一随转速变化的热导** |
| $g_{pw},g_{ty},g_{tw},g_{yw}$ | 节点间导热，常数 |
| $g_{pc},g_{yc},g_{tc},g_{wc}$ | 各节点到冷却液，常数 |
| $g_{pa}$ | 只有磁铁连到环境空气 |
| $a_{cu}I^2$ | 铜损，常系数（M0 不含电阻随温度变化） |
| $a_{\cdot1}\omega+a_{\cdot2}\omega^2$ | 定子铁损，Steinmetz 形式：磁滞 ∝ f，涡流 ∝ f²。**隐含假设磁通密度恒定** |
| $a_{p2}\omega^2+a_{pI}I^2\omega$ | 磁铁涡流损耗（谐波引起） |

**拓扑**：内部 5 条边：pm–t、pm–w、t–y、t–w、y–w（没有 pm–y 边）；4 个节点都可连冷却液；只有磁铁连环境空气。

### 3.4 矩阵形式

$$C\,\dot T = -\big(L(\omega)+G_b\big)\,T + p(u) + g_c\,T_c + g_a\,T_a$$

- $L(\omega)$：5 条内部边构成的加权图拉普拉斯矩阵；$G_b=\mathrm{diag}(g_c+g_a)$。
- $A=-C^{-1}(L+G_b)$，$b=C^{-1}(p+g_cT_c+g_aT_a)$。
- 当所有 $g\ge0$ 时，$L+G_b$ 对称半正定；若热网络图连通且至少有一条边界路径为正，则为正定。此时 $A=-C^{-1}(L+G_b)$ 相似于对称负定矩阵 $-C^{-1/2}(L+G_b)C^{-1/2}$，系统指数稳定。M0 拟合后剩下的边 pm–t、t–y、t–w 构成连通树，且 $g_{yc}>0$，满足这一条件。

### 3.5 嵌套的扩展版本

- **M1**：铜损改为 $a_{cu}I^2\,[1+\alpha(T_w-20)]$，α 待估。实现时拆成常数项 $a_{cu}I^2(1-20\alpha)$（放进 $b$）加 $\alpha a_{cu}I^2\cdot T_w$（加到 $A_{33}$，因为 $C_w=1$）。
- **M2**：在 M1 基础上，轭和齿各加一项 $a\,\lvert u\rvert^2$（与磁通相关的铁损）。

### 3.6 离散化与积分（`transitions`、`scan`）

每个 5 秒格子内把 $A_k,b_k$ 视为常数（零阶保持），用增广矩阵指数**精确**积分一步：

$$\exp\!\left(h\begin{bmatrix}A_k & b_k\\ 0 & 0\end{bmatrix}\right)=\begin{bmatrix}\Phi_k & q_k\\ 0 & 1\end{bmatrix},\qquad T_{k+1}=\Phi_k T_k+q_k .$$

整段工况的递推用结合律前缀扫描（Blelloch 式）并行计算，结果与逐步递推完全等价。每段都从该段**实测的 4 节点初始温度** $T(0)$ 开环积分到段末，中途不使用任何测量值进行校正。

### 3.7 参数估计（`fit_graybox`）

- **目标函数**：输出误差（simulation error）最小二乘：
  $$\min_\theta \sum_{\text{训练段}}\sum_k\sum_{i=1}^{4}\big(\hat T_{i,k}(\theta)-T_{i,k}\big)^2$$
  4 个节点等权，单位都是 ℃；各段按长度自然加权。
- **参数化**：对数参数 $\theta=\log(\text{物理参数})$，保证所有参数为正。
- **边界**：$\theta\in[-16,\ 4]$。下界 $e^{-16}\approx1.1\times10^{-7}$ 视为“该路径关闭”：落在下界 5% 以内的参数被判定为**剪枝（等于 0）**。
- **优化器**：SciPy `least_squares`，method = `trf`（信赖域反射法），`x_scale='jac'`，`max_nfev=60`。Jacobian 用中心差分（步长 $10^{-5}$），并和前向自动微分核对过。
- **初始值**：

| 参数 | 初值 | 参数 | 初值 | 参数 | 初值 |
|---|---|---|---|---|---|
| $C_{pm}$ | 3 | $g_{tw}$ | 5e-3 | $a_{y1}$ | 2e-3 |
| $C_y$ | 3 | $g_{yw}$ | 1e-3 | $a_{y2}$ | 1e-3 |
| $C_t$ | 1 | $g_{yc}$ | 1e-2 | $a_{t1}$ | 2e-3 |
| $g_{pt}$ | 2e-3 | $g_{tc}$ | 1e-3 | $a_{t2}$ | 1e-3 |
| $\kappa$ | 0.2 | $g_{wc}$ | 1e-3 | $a_{p2}$ | 1e-3 |
| $g_{pw}$ | 5e-4 | $g_{pc}$ | 5e-4 | $a_{pI}$ | 1e-3 |
| $g_{ty}$ | 1e-2 | $g_{pa}$ | 2e-4 | $a_{cu}$ | 5e-3 |
| α（M1/M2） | 0.00393 | $a_{y3},a_{t3}$（M2） | 1e-4 | | |

- 按 M0 → M1 → M2 的顺序拟合，每一步用上一步的解作为热启动。

### 3.8 模型选择

在**验证集**上比较 M0/M1/M2：取验证 RMSE 不超过最优值 1.01 倍的模型中，有效参数（未被剪枝的）最少的那个。

| 模型 | 参数（有效） | 训练 RMSE | 验证 RMSE | 迭代次数 / 状态 |
|---|---|---|---|---|
| **M0（选中）** | 21（13） | 3.353 | 4.534 | 38 / ftol 收敛 |
| M1 | 22（13） | 3.353 | 4.534 | 87 / ftol 收敛；α 被压到下界（≈1.1e-7） |
| M2 | 24（14） | 3.343 | 4.534 | 51 / ftol 收敛 |

**M0 被剪枝的 8 个参数**：$g_{pw},\ g_{yw},\ g_{tc},\ g_{wc},\ g_{pc},\ a_{y1},\ a_{y2},\ a_{p2}$。

**M0 的估计值**，附 95% 置信区间。区间用按工况段聚类的稳健三明治协方差在对数空间计算，再变换回原尺度：

| 参数 | 估计值 | 95% CI |
|---|---|---|
| $C_{pm}$ | 4.734 | [4.202, 5.334] |
| $C_y$ | 2.004 | [1.697, 2.367] |
| $C_t$ | 0.2452 | [0.1338, 0.4495] |
| $g_{pt}$ | 0.00146 | [0.00105, 0.00203] |
| $\kappa$（/krpm） | 0.901 | [0.560, 1.450] |
| $g_{ty}$ | 0.02777 | [0.02591, 0.02976] |
| $g_{tw}$ | 0.01833 | [0.01726, 0.01946] |
| $g_{yc}$ | 0.01923 | [0.01784, 0.02073] |
| $g_{pa}$ | 0.00150 | [0.00128, 0.00176] |
| $a_{cu}$ | 0.09005 | [0.08502, 0.09537] |
| $a_{t1}$ | 0.01614 | [0.00619, 0.04208] |
| $a_{t2}$ | 0.00504 | [0.00266, 0.00957] |
| $a_{pI}$ | 0.01201 | [0.01011, 0.01427] |

可辨识性：Fisher 信息矩阵（按 i.i.d. 高斯理想化）的条件数为 3.1×10⁴；残差标准差 σ = 3.35 ℃。

### 3.9 稳定性证书

Lyapunov 函数取 $V=\tfrac12 e^\top C e$。对每段工况、每个时间格，计算对称化矩阵 $C^{1/2}AC^{-1/2}$ 的最大特征值。全部为负即说明误差单调衰减（对时变系统同样成立）。

结果：69/69 段通过；最坏收缩率 −5.875×10⁻⁴ s⁻¹，对应最慢时间常数约 28 分钟。

### 3.10 工程推论（稳态分析）

- **稳态**：给定 $(T_a,T_c,I,n)$，解 $A\,T^*=-b$。
- **临界电流 $I_c$**：在 3000 rpm、$T_a=T_c=25$ ℃ 下，用二分法找使 $\lambda_{\max}(A(I))=0$ 的最小电流。结果约为 **459 A**。超过这个电流后，铜阻随温度上升带来的正反馈会压过散热，温度不再有稳态。
- **安全包络**：对每个转速，用二分法找满足稳态 $T_w\le120$ ℃ 且 $T_{pm}\le100$ ℃ 的最大持续电流（$T_a=25$ ℃）。结果：$T_c=25$ ℃ 时从 0 rpm 的 235 A 降到 6000 rpm 的 171 A；$T_c=65$ ℃ 时从 183 A 降到 114 A。
- **⚠️ 注意**：$I_c$ 和安全包络使用的是 **M0 拟合参数加上手册铜电阻温度系数 α = 0.00393 /K**（IEC 60028，事后加入，见附录 A.6）。M0 拟合时本身不含 α，而 M1 拟合时 α 被数据压到了 0。

---

## 4. 评价协议

- 在 10 段测试工况上，从实测 4 节点 $T(0)$ 开始开环积分到段末（最长 314 分钟）。
- 在 5 秒网格上，对所有节点、所有时刻汇总计算 RMSE、MAE 和 |误差| 的 95% 分位数。Neural ODE 原本以 0.5 s 输出，评价时每 10 点取 1 点，与灰箱对齐。
- 三个模型使用完全相同的划分、初值和评价网格。

---

## 5. 当前结果（测试集，单位 ℃）

| 模型 | RMSE | MAE | P95 | 磁铁 | 轭 | 齿 | 绕组 |
|---|---|---|---|---|---|---|---|
| 物理热网络 M0 | 4.09 | 2.84 | 8.95 | 4.37 | 1.88 | 3.44 | **5.71** |
| 约束 SINDy | 2.34 | 1.70 | 5.06 | 3.70 | 1.09 | 1.79 | 1.98 |
| Neural ODE | 1.78 | — | 3.66 | 2.50 | 0.96 | 1.59 | 1.70 |

一个反常现象：**绕组**本应最好预测（热源直接是 $I^2$），在灰箱模型里却是误差最大的节点。

---

## 6. 数值实现核查（均已通过）

| 检查项 | 结果 |
|---|---|
| 精确 ZOH vs 自适应 DOP853（rtol = atol = 1e-10），同一分段常数输入，前 20 分钟 | 最大差 2.1×10⁻⁶ ℃ |
| 5 s 块平均 ZOH vs 原生 0.5 s ZOH，同一参数 | 最大差 9.0×10⁻⁴ ℃ |
| 有限差分 Jacobian vs 前向自动微分 | 相对误差 6.5×10⁻⁹ |
| $C^{1/2}AC^{-1/2}$ 的对称性 | 偏差 6.9×10⁻¹⁸ |

结论：在给定方程下，求解和梯度的实现是正确的。问题如果存在，应当在**方程结构或估计设定**上。

---

## 7. 诊断实验 E1–E4（临时脚本，尚未并入项目）

设置：E2–E4 中 α 固定为物理值 0.00393（不估计）；对数下界改为 −12；每一步从上一步的解热启动；仍然只在训练集上拟合。E3、E4 中新增损耗参数的初值为 1e-4，$g_{wa}$ 的初值为 2e-4，$k_\cdot$ 的初值为 0.1；上一步落在下界的参数在热启动时被抬到 −11.5（略高于下界），允许它们重新进入。

| 实验 | 改动 | 训练 | 验证 | 测试 | 测试分节点（磁铁/轭/齿/绕组） |
|---|---|---|---|---|---|
| E0 | 原 M0 复现 | 3.353 | 4.534 | 4.095 | 4.37 / 1.88 / 3.44 / 5.71 |
| E1 | M0 结构不变，把 8 个被剪枝参数恢复为初值后重拟合 | 3.353 | 4.535 | 4.096 | 同上，8 个参数**再次被剪枝** |
| E2 | E1 + 物理 α（固定 0.00393） | 3.644 | 4.847 | 4.111 | 4.64 / 2.22 / 3.34 / 5.48 |
| E3 | E2 + 轭/齿/磁铁的 $\lvert u\rvert^2$ 铁损项、轭/齿的 $I^2\omega$ 项、绕组→环境 $g_{wa}$ | 3.083 | 3.922 | 3.698 | 4.90 / 2.01 / 2.08 / 4.73 |
| E4 | E3 + 热导随转速变化：$g\to g(1+k\omega)$，作用于 $g_{tw},g_{ty},g_{yc},g_{wa},g_{pa}$ | **2.137** | **2.997** | **2.889** | 3.48 / 1.72 / 1.95 / 3.81 |

**E4 的估计值**（未剪枝部分）：

| 参数 | 值 | 参数 | 值 | 参数 | 值 |
|---|---|---|---|---|---|
| $C_{pm}$ | 6.309 | $g_{yc}$ | 0.01939 | $a_{t1}$ | 0.02146 |
| $C_y$ | 2.167 | $k_{yc}$ | 0.0678 | $a_{t2}$ | 0.00363 |
| $C_t$ | 1.163 | $g_{tc}$ | 0.000756 | $a_{ti}$ | 0.01798 |
| $g_{pt}$ | 0.000659 | $g_{pc}$ | 0.000591 | $a_{p2}$ | 0.00973 |
| $\kappa$ | 2.349 | $g_{pa}$ | 0.000775 | $a_{pI}$ | 0.01467 |
| $g_{pw}$ | 0.000477 | $k_{pa}$ | 1.784 | $a_{p3}$ | 0.01930 |
| $g_{ty}$ | 0.03199 | $g_{wa}$ | 0.000591 | $a_{cu}$ | 0.07332 |
| $g_{tw}$ | 0.01761 | | | | |

E4 中被剪枝的参数：$g_{yw},\ g_{wc},\ a_{y1},\ a_{y2},\ a_{y3},\ a_{t3},\ a_{yi},\ k_{tw},\ k_{ty},\ k_{wa}$。E4 在 69/69 段上通过稳定性证书（含 α 反馈），最坏收缩率 −3.80×10⁻⁴ s⁻¹，最慢时间常数约 44 分钟。

**观察**：

1. E1 说明优化器没有陷在局部陷阱：被剪枝的参数恢复后又回到 0。
2. E2 加入一个物理上确定存在的效应（铜阻温度系数），训练和验证误差都**变差**。这说明结构中有其他缺失，α 的效应被别的项抵消或扭曲了。
3. 改进主要来自 E4 中“转子→环境”路径随转速增强（$k_{pa}=1.78$ /krpm）和气隙对流系数增大（κ 从 0.90 变为 2.35）。
4. 程序说明：E1–E4 每一步都看了测试集数字。严格的结构选择应当只看验证集；不过验证集和测试集的变化趋势是一致的。

---

## 8. 已知可疑点（自查）

| # | 问题 | 说明 |
|---|---|---|
| 1 | **α 的不一致** | 拟合时数据排斥 α（M1 中被压到 0，E2 中固定 α 后误差变差），但 $I_c=459$ A 和安全包络又依赖事后加入的手册 α。热失控这个结论建立在一个和拟合模型不一致的假设上 |
| 2 | **轭的铁损为 0** | M0 中 $a_{y1},a_{y2}$ 都被剪枝。物理上轭的铁芯必然有铁损，可能被 $g_{yc}$ 或冷却液边界吸收了 |
| 3 | **$C_t/C_w=0.245$ 偏小** | 齿部铁芯的质量和比热通常与绕组铜相当或更大；E4 中变成 1.16 |
| 4 | **铁损假设磁通恒定** | 只用 $\omega,\omega^2$；没有考虑弱磁（$i_d<0$ 时磁通下降）和负载（电枢反应）对磁通的影响 |
| 5 | **热导几乎全是常数** | 只有气隙一条随转速变化；文献中的专家 LPTN 一般用查表描述随转速、负载变化的热导和损耗 |
| 6 | **绕组端部没有散热路径** | M0 中绕组只连齿（$g_{pw},g_{yw},g_{wc}$ 都被剪枝），没有到端部空气或机壳的路径 |
| 7 | **拓扑不对称** | 灰箱模型只有 5 条常数边；Neural ODE 是 6 条边的完全图，加上 8 条边界路径，全部由输入决定。两者的结构表达能力差距很大，这样比较是否公平需要讨论 |
| 8 | **节点等权** | 绕组的方差最大，等权最小二乘可能偏向绕组 |
| 9 | **初值使用实测磁铁温度** | 车上拿不到磁铁温度的初值。三个模型都这样处理，所以比较是公平的，但和实际部署场景不一致 |
| 10 | **优化预算** | `max_nfev=60`，以 ftol 收敛；E1 表明增大预算不会改变结果 |
| 11 | **冷却液温度的含义** | 代码注释记为出水温度，但官方说明没有写测量位置 |

---

## 9. 另外两个模型（供对照）

**约束 SINDy**：

- 对每个节点 $i$，候选项库为：$(T_j-T_i)$ 对其余 3 个节点、$(T_c-T_i)$、$(T_a-T_i)$、$I^2$、$I^2T_i$、$\omega$、$\omega^2$、$I^2\omega$、$\omega(T_t-T_i)$（齿节点为 $\omega(T_y-T_t)$）、$\lvert u\rvert^2$、$i_d$、常数 1。所有项对 $T$ 都是仿射的，因此可以用同样的精确 ZOH 积分。
- 导数用 Savitzky–Golay 滤波求取（窗口 61 点即 30 s，2 阶），取 5 s 块中点处的值。
- 用序列阈值最小二乘（STLSQ）加岭回归；“约束版”用 BVLS 强制导热和损耗项非负；$I^2T_i$、$i_d$、$\lvert u\rvert^2$、常数项和 $\omega(\cdot)$ 项允许为负。
- 阈值 λ 在验证集上按开环 RMSE 选择：取不超过最优值 1.1 倍的模型中最稀疏的那个。结果 λ = 0.07，共 39 项。
- 稳定性用 ∞-范数对数范数判定：$\mu_\infty(A)=\max_i\big(a_{ii}+\sum_{j\ne i}\lvert a_{ij}\rvert\big)<0$。69/69 段通过。

**结构保持 Neural ODE**：

- 输入 10 维：7 个原始输入，加上 $i_d^2+i_q^2$、$u_d^2+u_q^2$、$\lvert n\rvert$，按训练集统计量标准化。
- 网络：MLP 10→32→32→18，tanh 激活。
- 输出 18 个量：14 个热导，即 6 条内部边（完全图）加上 4 个节点×（环境、冷却液）2 条边界路径，经 softplus×0.002；4 个热源，经 softplus×0.06。热容 $C_{pm},C_y,C_t$ 是可学习常数，$C_w=1$。
- 积分：0.5 s 步长，矩阵指数 ZOH。
- 训练：随机截取 512 步窗口（后 1/3 训练阶段改为 1024 步），从窗口起点的实测温度开环积分；损失为按节点方差归一化的 MSE；AdamW，学习率 1e-3，100 轮，梯度裁剪 1.0；每 5 轮在验证集上按 MAE 评估。3 个随机种子中按验证集选中种子 33。

---

## 10. 文献参照（量级参考）

Kirchgässner、Wallscheid、Böcker 的 *Thermal Neural Networks: Lumped-Parameter Thermal Modeling With State-Space Machine Learning*（arXiv:2103.16323，EAAI 2023）使用同一数据集：

- **TNN**：MSE 3.18 K²，最大误差 5.84 K，64 个参数（摘要原文）。
- **专家 LPTN**：MSE 3.64 K²（约合 RMSE 1.9 K），最大误差 7.37 K。这个数字来自对论文表格的摘要转述，未逐字核对；据转述该模型使用了约 12,810 个查表项。

他们的测试划分和本项目不同，因此只能做量级对比。这个对比说明，一个充分建模的传统 LPTN 应能达到约 2 ℃ 的水平。

---

## 11. 分析时需要遵守的约束

1. **只使用这一个数据集**，不引入其他电机的数据或仿真数据。
2. **结构和超参数只能在验证集上选择**；测试集只用于最终报告。
3. **必须保持可证明的稳定性**：所有热导非负；若引入 α 反馈或负系数，需给出稳定性判据。
4. **保持物理可解释**：每一项都要有物理意义；参数尽量少（课程作业，目标在几十个参数以内）。
5. **保持 ODE 形式**：$C\dot T=A(u)T+b(u)$，对 $T$ 仿射，以便继续使用精确 ZOH 积分。
6. 如果建议改变评价协议（例如初值），需要说明对三个模型的影响，保证比较依然公平。

---

## 12. 需要你分析的问题

请逐条给出：**结论 → 依据（公式推导或物理论证）→ 可执行的修改（具体到公式）**。不确定的地方请明确标出。

1. **公式核查**：第 3.3–3.5 节的 4 个方程、拓扑、损耗项形式、$C_w=1$ 的归一化、α 的线性化实现（附录 A.1）是否有错误或不合理之处？
2. **离散化**：输入取 5 s 块平均、温度取端点，再做 ZOH，这种组合对非线性特征（$I^2$、$I^2\omega$ 等）是否引入偏差？
3. **α 的矛盾**：为什么数据会排斥铜阻温度系数？可能被哪一项抵消？临界电流 459 A 这个结论还能不能成立？应当如何修正推导或改写表述？
4. **剪枝与可辨识性**：对数参数化加下界剪枝的做法是否合理？轭铁损为 0、$C_t$ 偏小，分别说明了什么？是否有更好的正则化或参数化方式？
5. **结构改进**：在 E4 基础上，用尽量少的新增参数，还能补哪些物理项？请特别针对绕组（3.81 ℃）和磁铁（3.48 ℃）的误差，并给出每一项的物理依据和公式。
6. **公平性**：灰箱（5 条常数边）和 Neural ODE（完全图，全部由输入决定）的结构差距很大。怎样设计对比才算公平？报告中应当如何表述？
7. **评价协议**：用实测的磁铁初始温度当初值是否合理？如果改成“冷启动”（例如所有节点初值等于冷却液温度），或者只用定子 3 个测点来估计初值，应该怎样设计？
8. **文献对标**：根据你对专家 LPTN 的了解，本模型和它的主要差距在哪里？哪些差距可以用少量参数弥补？

---

## 附录 A：核心代码原文（`src/thermotwin/inverse.py`）

### A.1 方程（`system`）

```python
PARAMS = [
    # name, latex, unit, init, group
    ('C_pm', 'C_{pm}/C_w', '-', 3.0, 'capacity'),
    ('C_y', 'C_y/C_w', '-', 3.0, 'capacity'),
    ('C_t', 'C_t/C_w', '-', 1.0, 'capacity'),
    ('g_pt', 'g_{pt}', '1/s', 2e-3, 'conductance'),
    ('kappa', '\\kappa_{air}', '1/krpm', 0.2, 'conductance'),
    ('g_pw', 'g_{pw}', '1/s', 5e-4, 'conductance'),
    ('g_ty', 'g_{ty}', '1/s', 1e-2, 'conductance'),
    ('g_tw', 'g_{tw}', '1/s', 5e-3, 'conductance'),
    ('g_yw', 'g_{yw}', '1/s', 1e-3, 'conductance'),
    ('g_yc', 'g_{yc}', '1/s', 1e-2, 'boundary'),
    ('g_tc', 'g_{tc}', '1/s', 1e-3, 'boundary'),
    ('g_wc', 'g_{wc}', '1/s', 1e-3, 'boundary'),
    ('g_pc', 'g_{pc}', '1/s', 5e-4, 'boundary'),
    ('g_pa', 'g_{pa}', '1/s', 2e-4, 'boundary'),
    ('a_cu', 'a_{cu}', 'K/s', 5e-3, 'loss'),
    ('a_y1', 'a_{y,1}', 'K/s', 2e-3, 'loss'),
    ('a_y2', 'a_{y,2}', 'K/s', 1e-3, 'loss'),
    ('a_t1', 'a_{t,1}', 'K/s', 2e-3, 'loss'),
    ('a_t2', 'a_{t,2}', 'K/s', 1e-3, 'loss'),
    ('a_p2', 'a_{pm,2}', 'K/s', 1e-3, 'loss'),
    ('a_pi', 'a_{pm,I}', 'K/s', 1e-3, 'loss'),
    ('alpha', '\alpha_{cu}', '1/K', ALPHA_CU, 'feedback'),
    ('a_y3', 'a_{y,3}', 'K/s', 1e-4, 'loss'),
    ('a_t3', 'a_{t,3}', 'K/s', 1e-4, 'loss'),
]
LOWER = -16.0      # log lower bound: exp(-16) ~ 1e-7, i.e. path switched off
PRUNE_TOL = 0.05   # within 5 % of the bound value counts as pruned

# u columns: 0 T_a, 1 T_c, 2 I2, 3 w, 4 w^2, 5 V2, 6 i_d/100, 7 i_q/100
def system(theta, u, spec=M2):
    e = torch.exp(theta)
    alpha = e[P['alpha']] if spec['feedback'] else torch.zeros((), dtype=e.dtype)
    flux = 1.0 if spec['flux'] else 0.0
    N = u.shape[0]
    C = torch.stack([e[P['C_pm']], e[P['C_y']], e[P['C_t']], torch.ones((), dtype=e.dtype)])
    w, I2 = u[:, 3], u[:, 2]
    g_pt = e[P['g_pt']] * (1 + e[P['kappa']] * w)      # speed-assisted air-gap convection
    K = torch.zeros(N, 4, 4, dtype=e.dtype)
    edges = [(0, 2, g_pt), (0, 3, e[P['g_pw']].expand(N)), (2, 1, e[P['g_ty']].expand(N)),
             (2, 3, e[P['g_tw']].expand(N)), (1, 3, e[P['g_yw']].expand(N))]
    for i, j, g in edges:
        K[:, i, i] += g; K[:, j, j] += g; K[:, i, j] -= g; K[:, j, i] -= g
    gc = torch.stack([e[P['g_pc']], e[P['g_yc']], e[P['g_tc']], e[P['g_wc']]])
    ga = torch.stack([e[P['g_pa']], torch.zeros((), dtype=e.dtype), torch.zeros((), dtype=e.dtype), torch.zeros((), dtype=e.dtype)])
    K = K + torch.diag_embed((gc + ga).expand(N, 4))
    cu = e[P['a_cu']] * I2
    p = torch.stack([e[P['a_p2']] * u[:, 4] + e[P['a_pi']] * I2 * w,
                     e[P['a_y1']] * w + e[P['a_y2']] * u[:, 4] + flux * e[P['a_y3']] * u[:, 5],
                     e[P['a_t1']] * w + e[P['a_t2']] * u[:, 4] + flux * e[P['a_t3']] * u[:, 5],
                     cu * (1 - 20 * alpha)], -1)
    b = (p + gc * u[:, 1:2] + ga * u[:, 0:1]) / C
    A = -K / C[:, None]
    A = A.clone(); A[:, 3, 3] = A[:, 3, 3] + alpha * cu       # electrothermal feedback dR/dT
    return A, b, C
```

### A.2 降采样（`decimate`）

```python
DECIMATE = 10      # 0.5 s -> 5 s
def decimate(u, y, factor=DECIMATE):
    """Inputs are block means (zero-order hold of the interval average),
    temperatures are taken at block boundaries."""
    n = (len(u) - 1) // factor
    ub = u[:n * factor].reshape(n, factor, -1).mean(1)
    i2 = ((u[:n * factor, 5] ** 2 + u[:n * factor, 6] ** 2) / 1e4).reshape(n, factor).mean(1)
    w = (np.abs(u[:n * factor, 4]) / 1e3).reshape(n, factor).mean(1)
    w2 = ((u[:n * factor, 4] / 1e3) ** 2).reshape(n, factor).mean(1)
    v2 = ((u[:n * factor, 2] ** 2 + u[:n * factor, 3] ** 2) / 1e4).reshape(n, factor).mean(1)
    feats = np.column_stack([ub[:, 0], ub[:, 1], i2, w, w2, v2, ub[:, 5] / 100, ub[:, 6] / 100])
    return feats, y[:n * factor + 1:factor]
# raw u column order: ambient, coolant, u_d, u_q, motor_speed, i_d, i_q
```

### A.3 离散化与扫描

```python
def transitions(A, b, h=H):          # H = 5 s
    N = A.shape[0]
    M = torch.zeros(N, 5, 5, dtype=A.dtype)
    M[:, :4, :4] = A; M[:, :4, 4] = b
    E = torch.linalg.matrix_exp(h * M)
    return E[:, :4, :4], E[:, :4, 4]

def scan(Phi, q, x0):
    """x_{k+1} = Phi_k x_k + q_k for all k; returns (N+1,4) including x0."""
    f, g = Phi.unsqueeze(0), q.unsqueeze(0)
    off = 1
    while off < f.shape[1]:
        fn = f[:, off:] @ f[:, :-off]
        gn = (f[:, off:] @ g[:, :-off].unsqueeze(-1)).squeeze(-1) + g[:, off:]
        f = torch.cat((f[:, :off], fn), 1); g = torch.cat((g[:, :off], gn), 1)
        off *= 2
    x = (f[0] @ x0).reshape(-1, 4) + g[0]
    return torch.cat((x0[None], x), 0)

def simulate(theta, prof, spec=M2, x0=None):
    u = torch.as_tensor(prof['u'])
    A, b, _ = system(theta, u, spec)
    Phi, q = transitions(A, b)
    x0 = torch.as_tensor(prof['y'][0] if x0 is None else x0)
    return scan(Phi, q, x0)

def residuals(theta, profiles, spec=M2):
    return torch.cat([(simulate(theta, p, spec) - torch.as_tensor(p['y']))[1:].reshape(-1) for p in profiles])
```

### A.4 参数估计

```python
def fit_graybox(profiles, spec=M2, theta0=THETA0, max_nfev=60, log=print):
    history = []; idx = active(spec)
    def fun(x):
        with torch.no_grad():
            r = residuals(torch.tensor(expand(x, spec, theta0)), profiles, spec).numpy()
        history.append(float(np.sqrt(np.mean(r ** 2))))
        return r
    x0 = np.asarray(theta0)[idx]
    res = least_squares(fun, x0, jac=lambda x: jacobian(expand(x, spec, theta0), profiles, spec), method='trf',
                        x_scale='jac', max_nfev=max_nfev, bounds=(np.full(len(x0), LOWER), np.full(len(x0), 4.)), verbose=0)
    theta = expand(res.x, spec, theta0)
    return res, theta, history
# jacobian(): central differences w.r.t. active log-parameters, h = 1e-5
```

### A.5 不确定性（按工况段聚类的三明治协方差）

```python
def covariance(theta, profiles, spec=M2, index=None):
    J = jacobian(theta, profiles, spec)
    if index is not None: J = J[:, index]          # interior parameters only
    rs = [residuals(th, [p], spec).numpy() for p in profiles]
    # ... split J into per-profile blocks Js
    JtJ = J.T @ J
    bread = np.linalg.pinv(JtJ)
    sigma2 = float(r @ r / (n - k))
    meat = sum(np.outer(Jg.T @ rg, Jg.T @ rg) for Jg, rg in zip(Js, rs))
    G = len(profiles)
    robust = bread @ meat @ bread * G / (G - 1)
    F = JtJ / sigma2                 # Fisher information, iid-Gaussian idealisation
```

### A.6 稳态、临界电流、安全包络（以及 α 的事后加入）

```python
def steady_state(theta, T_a, T_c, I_amp, rpm, spec=M2):
    u = torch.tensor([[T_a, T_c, I_amp ** 2 / 1e4, rpm / 1e3, (rpm / 1e3) ** 2, 0., 0., 0.]], dtype=F64)
    A, b, _ = system(torch.tensor(theta), u, spec)
    A = A[0].numpy(); b = b[0].numpy()
    lam = np.linalg.eigvals(A).real.max()
    T = np.linalg.solve(A, -b) if lam < 0 else np.full(4, np.nan)
    return T, float(lam)

def critical_current(theta, rpm=3000., spec=M2):
    """smallest I with lambda_max(A(I)) = 0, by bisection"""
    lo, hi = 0., 1e5
    if steady_state(theta, 25, 25, hi, rpm, spec)[1] < 0: return float('inf')
    for _ in range(80):
        mid = .5 * (lo + hi)
        if steady_state(theta, 25, 25, mid, rpm, spec)[1] < 0: lo = mid
        else: hi = mid
    return .5 * (lo + hi)

def envelope(theta, T_c, limit_w=120., limit_pm=100., spec=M2):
    speeds = np.linspace(0, 6000, 25); out = []
    for n in speeds:
        lo, hi = 0., 600.
        for _ in range(40):
            mid = .5 * (lo + hi); T, lam = steady_state(theta, 25., T_c, mid, n, spec)
            ok = lam < 0 and T[3] <= limit_w and T[0] <= limit_pm
            lo, hi = (mid, hi) if ok else (lo, mid)
        out.append(...)
    return out

# driver (run): the fitted M0 theta gets the handbook copper coefficient afterwards
spec_fb = {**spec, 'feedback': True}; spec_lin = {**spec, 'feedback': False}
theta_phys = theta.copy(); theta_phys[P['alpha']] = np.log(ALPHA_CU)   # 0.00393 1/K, IEC 60028
Ic = critical_current(theta_phys, 3000., spec_fb)
env = {str(tc): envelope(theta_phys, tc, spec=spec_fb) for tc in [25, 45, 65]}
```

## 附录 B：诊断实验 E4 的方程代码（临时脚本）

```python
# u columns: 0 T_a, 1 T_c, 2 I2, 3 w, 4 w^2, 5 V2 ; ALPHA = 0.00393 fixed
def system(theta, u, cfg):
    e = torch.exp(theta); N = u.shape[0]
    on = lambda n: e[Q[n]] if n in cfg['active'] else torch.zeros((), dtype=e.dtype)
    C = torch.stack([on('C_pm'), on('C_y'), on('C_t'), torch.ones((), dtype=e.dtype)])
    Ta, Tc, I2, w, w2, V2 = (u[:, k] for k in range(6))
    g_pt = on('g_pt') * (1 + on('kappa') * w)
    K = torch.zeros(N, 4, 4, dtype=e.dtype)
    for i, j, g in [(0, 2, g_pt), (0, 3, on('g_pw').expand(N)), (2, 1, on('g_ty') * (1 + on('k_ty') * w)),
                    (2, 3, on('g_tw') * (1 + on('k_tw') * w)), (1, 3, on('g_yw').expand(N))]:
        K[:, i, i] += g; K[:, j, j] += g; K[:, i, j] -= g; K[:, j, i] -= g
    z = torch.zeros((), dtype=e.dtype)
    gc = torch.stack([on('g_pc').expand(N), on('g_yc') * (1 + on('k_yc') * w), on('g_tc').expand(N), on('g_wc').expand(N)], -1)
    ga = torch.stack([on('g_pa') * (1 + on('k_pa') * w), z.expand(N), z.expand(N), on('g_wa') * (1 + on('k_wa') * w)], -1)
    K = K + torch.diag_embed(gc + ga)
    alpha = ALPHA if cfg.get('alpha') else 0.0
    cu = on('a_cu') * I2
    p = torch.stack([on('a_p2') * w2 + on('a_pi') * I2 * w + on('a_p3') * V2,
                     on('a_y1') * w + on('a_y2') * w2 + on('a_y3') * V2 + on('a_yi') * I2 * w,
                     on('a_t1') * w + on('a_t2') * w2 + on('a_t3') * V2 + on('a_ti') * I2 * w,
                     cu * (1 - 20 * alpha)], -1)
    b = (p + gc * Tc[:, None] + ga * Ta[:, None]) / C
    A = (-K / C[:, None]).clone(); A[:, 3, 3] = A[:, 3, 3] + alpha * cu
    return A, b
# E4 active set = M0 params + a_y3, a_t3, a_yi, a_ti, a_p3, g_wa, k_tw, k_ty, k_yc, k_wa, k_pa
# log lower bound -12, TRF, x_scale='jac', max_nfev=200, warm start from E3
```
