{
  "key": "kirchgassner2023tnn",
  "existence": "VERIFIED",
  "metadata": "第 558 行与出版方记录一致。作者依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker，题名为 Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning，刊于 Engineering Applications of Artificial Intelligence，2023 年 1 月，第 117 卷 A 部分，文章号 105537，无需另列页码。DOI 为 10.1016/j.engappai.2022.105537。原文首页注明 2022 年 11 月 1 日在线发表，按卷期著录为 2023 年正确。",
  "urls": [
    "https://doi.org/10.1016/j.engappai.2022.105537",
    "https://www.sciencedirect.com/science/article/pii/S0952197622005279",
    "https://www.sciencedirect.com/science/article/pii/S0952197622005279/pdf#page=1",
    "https://www.sciencedirect.com/science/article/pii/S0952197622005279/pdf#page=4"
  ],
  "uses": [
    {
      "line": 128,
      "topic": "热神经网络用神经网络估计节点间热导与节点内功率损耗",
      "verdict": "SUPPORTS",
      "location": "正式发表版第 4 页，第 2 节图 3、式（8）及其后对 γ 和 π 的定义、式（9）",
      "url": "https://www.sciencedirect.com/science/article/pii/S0952197622005279/pdf#page=4",
      "note": "原文明确用两个不同的前馈神经网络分别估计热导 γ 和功率损耗 π，并在式（8）中用两者更新节点温度。引文直接支持本句。原文网络输入包含当前温度估计，后一句将系数生成与四节点温度估计分开是本文的设计。"
    }
  ],
  "verdict": "KEEP",
  "note": "保留第 128 行引用。书目信息准确，原文直接给出热导和损耗的网络参数化方法。"
}
