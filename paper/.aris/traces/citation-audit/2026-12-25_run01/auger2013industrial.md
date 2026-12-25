{
  "key": "auger2013industrial",
  "existence": "VERIFIED",
  "metadata": "经作者所在高校的论文库及作者稿核实，第 550 行六位作者依次为 F. Auger、M. Hilairet、J. M. Guerrero、E. Monmasson、T. Orlowska-Kowalska、S. Katsura。题名 Industrial Applications of the Kalman Filter: A Review，刊于 IEEE Transactions on Industrial Electronics，2013 年第 60 卷第 12 期，第 5458–5471 页。原条目各字段一致。原条目未列 DOI，核得 10.1109/TIE.2012.2236994。",
  "urls": [
    "https://doi.org/10.1109/TIE.2012.2236994",
    "https://keio.elsevierpure.com/en/publications/industrial-applications-of-the-kalman-filter-a-review/",
    "https://vbn.aau.dk/en/publications/industrial-applications-of-the-kalman-filter-a-review/",
    "https://vbn.aau.dk/ws/files/72548112/Kalman.pdf"
  ],
  "uses": [
    {
      "line": 134,
      "topic": "卡尔曼滤波在电机状态观测中的应用",
      "verdict": "SUPPORTS",
      "location": "作者稿第 III-B、III-C 节，尤其是 III-C 首段，PDF 第 5 页",
      "url": "https://vbn.aau.dk/ws/files/72548112/Kalman.pdf#page=5",
      "note": "综述讨论感应电机和永磁同步电机的无传感器控制，明确指出扩展卡尔曼滤波广泛用于估计同步电机转子位置与转速，支持该句对电机状态观测的概括。下句的绕组测温与电压残差方案属于本文设计。"
    },
    {
      "line": 241,
      "topic": "离散卡尔曼滤波的状态预测、协方差传播和测量更新",
      "verdict": "SUPPORTS",
      "location": "作者稿第 II 节式（4）、（6）、（8）至（11），PDF 第 3 页",
      "url": "https://vbn.aau.dk/ws/files/72548112/Kalman.pdf#page=3",
      "note": "式（4）、（6）的状态转移矩阵和已知输入项分别对应本文每步的 Φ_k、q_k。式（8）至（10）给出创新校正与增益。原文式（11）采用简化协方差更新，本文采用在该增益下代数等价的 Joseph 形式。具体热模型、绕组观测矩阵和缺测规则由本文给出。"
    }
  ],
  "verdict": "KEEP",
  "note": "书目信息一致，两处引用均有正文依据。文献支持电机观测背景和滤波方法，具体热状态估计方案及效果由本文论证。"
}
