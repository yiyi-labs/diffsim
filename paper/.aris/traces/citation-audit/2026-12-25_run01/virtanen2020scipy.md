{
  "key": "virtanen2020scipy",
  "existence": "YES",
  "metadata": "PubMed 32015543 和作者预印本关联的正式刊本 DOI 一致。前三位署名依次为 Pauli Virtanen、Ralf Gommers、Travis E. Oliphant，后接等人，顺序及缩写正确。刊本题名为 SciPy 1.0: fundamental algorithms for scientific computing in Python，稿中副标题首字母大写属排版差异。Nature Methods，2020 年，17 卷 3 期，261–272 页，均正确。稿中未列 DOI，核实为 10.1038/s41592-019-0686-2。",
  "urls": [
    "https://doi.org/10.1038/s41592-019-0686-2",
    "https://pubmed.ncbi.nlm.nih.gov/32015543/",
    "https://arxiv.org/abs/1907.10121",
    "https://arxiv.org/pdf/1907.10121#page=6",
    "https://arxiv.org/pdf/1907.10121#page=9",
    "https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html",
    "https://arxiv.org/pdf/1509.03580#page=6"
  ],
  "uses": [
    {
      "line": 237,
      "topic": "相关。SciPy 提供拟合与数值优化工具，本文用它求解 SINDy 迭代中的有界线性最小二乘子问题。",
      "verdict": "WEAK",
      "location": "Virtanen 等作者预印本第 6 页 optimize 条目和第 9 页 Numerical optimization 节。SciPy 官方 lsq_linear 文档开头的目标函数及 method='bvls' 说明。另见 Brunton 等作者预印本第 3.1 节 Code 1。",
      "url": "https://arxiv.org/pdf/1907.10121#page=6",
      "note": "原文介绍 SciPy 的优化与最小二乘功能，未给出阈值稀疏回归流程。官方文档确认 lsq_linear 可对系数施加上下界。项目 core/sindy.py 第 48–62 行在调用 BVLS 后另按阈值筛选并反复拟合。将 SciPy 引文放在整个“有界最小二乘稀疏回归”之后，未区分求解器和稀疏化方法的来源。"
    }
  ],
  "verdict": "FIX",
  "note": "保留软件文献，调整第 237 行引用范围。建议将序贯阈值筛选归于已有的 brunton2016sindy，将 virtanen2020scipy 移至 SciPy 软件名后，说明每轮用 scipy.optimize.lsq_linear 的 BVLS 方法求解带界子问题。物理符号约束由本文设定。"
}
