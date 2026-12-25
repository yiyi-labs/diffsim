{
  "key": "chen2018neural",
  "existence": "VERIFIED",
  "metadata": "第552行题名 Neural Ordinary Differential Equations、署名顺序、会名和年份均与原文一致。会议论文首页依次署名 Ricky T. Q. Chen、Yulia Rubanova、Jesse Bettencourt、David Duvenaud。官网书目将末位作者列作 David K. Duvenaud。论文集为 Advances in Neural Information Processing Systems 第31卷（NeurIPS 2018）。官网 JSON 标为6571–6583页，DBLP 标为6572–6583页，官网 BibTeX 页码字段留空，确切起始页 UNVERIFIED。会议版 DOI 为 UNVERIFIED，官网书目及 DBLP 均未列出。10.48550/arXiv.1806.07366 属于预印本。",
  "urls": [
    "https://proceedings.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html",
    "https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf#page=1",
    "https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Metadata.json",
    "https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Bibtex.bib",
    "https://dblp.org/rec/conf/nips/ChenRBD18.html",
    "https://arxiv.org/abs/1806.07366"
  ],
  "uses": [
    {
      "line": 132,
      "topic": "神经常微分方程用神经网络参数化方程右端项",
      "verdict": "SUPPORTS",
      "location": "会议论文 PDF 第1页，摘要及第1节 Introduction 式（2）与式前说明",
      "url": "https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf#page=1",
      "note": "式（2）将隐藏状态的导数写作 dh(t)/dt = f(h(t),t,θ)，式前明确说明该动力学由神经网络给出，直接支持句中神经常微分方程的表述。同句的通用微分方程另有引文，后文稳定性和收缩性论断亦不由此条承担。"
    }
  ],
  "verdict": "KEEP",
  "note": "唯一引文与原文定义相符。可补卷号31。建议保留现有页码与 DOI 的省略，避免引入有冲突的起始页或误用预印本 DOI。"
}
