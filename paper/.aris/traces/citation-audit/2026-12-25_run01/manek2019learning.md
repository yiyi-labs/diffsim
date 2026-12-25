{
  "key": "manek2019learning",
  "existence": "VERIFIED",
  "metadata": "论文题名为 Learning Stable Deep Dynamics Models，发表于 Advances in Neural Information Processing Systems 第 32 卷（NeurIPS 2019）。会议论文 PDF 首页和作者提交的 arXiv 版均署名 Gaurav Manek、J. Zico Kolter，与第 560 行一致。官网摘要、BibTeX 和结构化作者字段将二人次序颠倒，建议保留论文首页顺序。官网 Metadata.json 的 page_first 和 page_last 为 11128 和 11136，建议据此补卷页。官网 BibTeX 页码为空，DBLP 另录为 11126–11134。会议版 DOI 为 UNVERIFIED，官网未列，Crossref 检索也未核实。10.48550/arXiv.2001.06116 对应 2020 年预印本。",
  "urls": [
    "https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=1",
    "https://proceedings.nips.cc/paper_files/paper/2019/hash/0a4bbceda17a6253386bc9eb45240e25-Abstract.html",
    "https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Metadata.json",
    "https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Bibtex.bib",
    "https://dblp.org/rec/conf/nips/KolterM19",
    "https://arxiv.org/abs/2001.06116",
    "https://api.crossref.org/works?query.title=Learning%20Stable%20Deep%20Dynamics%20Models&query.author=Manek&rows=5"
  ],
  "uses": [
    {
      "line": 92,
      "topic": "网络嵌入方式与长期积分稳定性",
      "verdict": "WEAK",
      "location": "第 3.1 节定理 1 及式（15）–（20），第 4.2 节图 5，第 4.3 节图 7",
      "url": "https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=5",
      "note": "原文证明特定连续时间自治系统向平衡点指数收敛，并展示约束对长时预测的影响。定理没有分析离散积分器和步长，也没有给出受外部工况驱动的热模型稳定性结论。建议将后半句收窄为“对网络给出的向量场施加结构约束，可保证所学自治系统的平衡点稳定”。"
    },
    {
      "line": 132,
      "topic": "学习 Lyapunov 函数并约束动力学稳定性",
      "verdict": "SUPPORTS",
      "location": "摘要，第 3 节式（9）–（10）及图 1，第 3.1 节式（12）和定理 1",
      "url": "https://proceedings.neurips.cc/paper_files/paper/2019/file/0a4bbceda17a6253386bc9eb45240e25-Paper.pdf#page=3",
      "note": "作者联合学习向量场和正定 Lyapunov 函数，将网络输出投影到满足 ∇Vᵀf ≤ −αV 的半空间，直接支持此处陈述。该保证针对平衡点，后文两条热轨迹间的收缩界需要另行论证。"
    }
  ],
  "verdict": "FIX",
  "note": "保留第 132 行引用。第 92 行应区分连续动力学稳定性与数值积分稳定性。第 560 行建议依论文首页保留署名顺序，按官方元数据补第 32 卷和第 11128–11136 页，不补未经核实的会议 DOI。"
}
