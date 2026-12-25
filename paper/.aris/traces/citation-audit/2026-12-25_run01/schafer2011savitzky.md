{
  "key": "schafer2011savitzky",
  "existence": "VERIFIED",
  "metadata": "唯一作者 Ronald W. Schafer。IEEE 收录题名为 What Is a Savitzky-Golay Filter? [Lecture Notes]，刊于 IEEE Signal Processing Magazine，2011 年 7 月，第 28 卷第 4 期，第 111–117 页，DOI 10.1109/MSP.2011.941097。第 562 行的作者、主标题、卷期、年份及页码均相符，省略了栏目名和 DOI。",
  "urls": [
    "https://doi.org/10.1109/MSP.2011.941097",
    "https://xplorestaging.ieee.org/document/5888646",
    "https://www-inst.eecs.berkeley.edu/~ee123/fa12/docs/SGFilter.pdf",
    "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html"
  ],
  "uses": [
    {
      "line": 237,
      "topic": "用 Savitzky–Golay 局部多项式估计温度一阶时间导数，作为 SINDy 回归目标。",
      "verdict": "WEAK",
      "location": "第 111–112 页 Least-Squares Smoothing of Signals，式（1）至（5）及式（6）后的矩阵解。",
      "url": "https://www-inst.eecs.berkeley.edu/~ee123/fa12/docs/SGFilter.pdf#page=1",
      "note": "原文给出局部多项式的最小二乘拟合，式（3）取中心平滑值 a₀。式（5）对拟合误差关于系数求偏导，未给出信号时间导数的估计步骤。局部拟合有直接依据，求导仅有间接依据。将导数用于回归是本文的实验选择。"
    }
  ],
  "verdict": "FIX",
  "note": "建议把引文放在“Savitzky–Golay 局部多项式拟合”后，另写明对拟合多项式求一阶时间导数。core/data.py 第 63 行调用 savgol_filter 时设定 deriv=1、delta=DT，SciPy 官方文档的 deriv 和 delta 参数直接支持该实现。"
}
