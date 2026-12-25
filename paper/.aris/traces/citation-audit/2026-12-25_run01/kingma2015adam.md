{
  "key": "kingma2015adam",
  "existence": "VERIFIED",
  "metadata": "第 553 行与论文首页、ICLR 官方获奖公告及 DBLP 会议目录一致。作者依次为 Diederik P. Kingma 和 Jimmy Lei Ba（ICLR 与 arXiv 书目作 Jimmy Ba），题名 Adam: A Method for Stochastic Optimization，发表于 2015 年第三届 International Conference on Learning Representations（ICLR）。2014 年为预印本首次提交年份。DBLP 未列会议论文集连续页码，arXiv 第 9 版 PDF 共 15 页。已核实 DBLP 所链 DOI 10.48550/arXiv.1412.6980 指向 arXiv 版本。独立会议版 DOI 及论文集页码均为 UNVERIFIED，原条目未填这两项，宜保持。",
  "urls": [
    "https://arxiv.org/pdf/1412.6980",
    "https://blog.iclr.cc/2025/04/14/announcing-the-test-of-time-award-winners-from-iclr-2015/",
    "https://dblp.org/db/conf/iclr/iclr2015.html",
    "https://doi.org/10.48550/arXiv.1412.6980"
  ],
  "uses": [
    {
      "line": 348,
      "topic": "SP-NODE 动力学拟合所用 Adam 优化器的出处",
      "verdict": "SUPPORTS",
      "location": "第 1 页摘要及第 2 页第 2 节、算法 1",
      "url": "https://arxiv.org/pdf/1412.6980#page=2",
      "note": "原文提出 Adam，并给出基于梯度一阶矩和二阶原点矩估计、偏差校正及参数更新的算法。引文紧随 Adam，直接支持方法归属。固定记忆、三档窗口各更新 400 次及整段联合训练 100 轮属于本文实验设置，原文未给出这些安排。"
    }
  ],
  "verdict": "KEEP",
  "note": "唯一引用准确指向优化器原始论文，书目可保留。"
}
