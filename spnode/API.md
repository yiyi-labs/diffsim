# SP-NODE 在线推理

在 sim 根目录运行 python -B -m spnode。默认直接使用完整 SP-NODE，包含冻结热动力学和 49 条开发工况校准的未保护 TES。在线接口只需 Windows x64 与 NumPy。研究模型尚未通过全部部署门槛。

~~~python
import numpy as np
import spnode
net = spnode.load()
row = np.array([23., 27., -12., 50., 1500., -6., 35.])
raw = np.tile(row, (20, 1))
tw = np.array([42., 42.2, 42.4])
stream = net.start(raw[0], tw[0])
print(stream.physical)
print(stream.step(raw[:10], tw[1]))
stream.save("motor.bin")
same = net.resume("motor.bin", block=1)
print(same.step(raw[10:], tw[2]))
print(net.predict(raw, tw))
~~~

这里使用合成输入演示接口。实际输入 raw 为 2 Hz 的 10n×7 行优先数值矩阵，每行是环境 ℃、冷却液 ℃、ud V、uq V、转速 rpm、id A、iq A。tw 是 n+1 个 5 秒边界绕组温度，含最初时刻。首行用于初温，同时属于首块。初始绕组必须有效，右端缺测可传 np.nan。输出依次为磁体、轭、齿、绕组，单位 ℃。每块用右端绕组校正后报出。stream.advance(raw,tw[1:]) 只传右端序列，返回数组第 4:8 列是 TES 后验，0:4 是物理先验，8:12 是物理后验。

快照只在完整块边界保存，block 是实际下一块的序号。调用方负责设备和时钟连续性。旧折包与全量包之间不可交换快照。中断期间有完整记录才可以顺序回放，未知时段不能当作连续续算。

时钟从 0 开始，首个 5 秒块包括初始行和随后的九个 2 Hz 样本。step 报出时才使用第 5 秒的绕组。仅在设备身份和块时钟连续时使用原快照。缺失停机历史时不能以续算代替实际热演化。

## 外折模型

~~~python
from spnode.controls import load_fold
for name, seed in [("SP-NODE", 11), ("LPTN", None), ("SINDy", None)]:
    control = load_fold(name, "f0", seed)
    post = control.predict(raw, tw)
~~~

折模型只适用于对应外折的比较。请使用相同的输入和同一时段，避免用全量拟合内的 SP-NODE 对比折外 LPTN 或 SINDy。
