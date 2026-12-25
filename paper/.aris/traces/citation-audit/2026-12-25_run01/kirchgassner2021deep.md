{
  "key": "kirchgassner2021deep",
  "existence": "VERIFIED",
  "metadata": "已核验。作者依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker。题名为 Estimating Electric Motor Temperatures With Deep Residual Machine Learning，刊于 IEEE Transactions on Power Electronics，2021 年 7 月，第 36 卷第 7 期，第 7480–7488 页。IEEE 于 2020 年 12 月 17 日在线发表，现有条目按卷期记为 2021 年正确。作者、题名、刊名、卷期及页码均相符，可补 DOI 10.1109/TPEL.2020.3045596。",
  "urls": [
    "https://doi.org/10.1109/TPEL.2020.3045596",
    "https://ieeexplore.ieee.org/abstract/document/9296842/authors",
    "https://github.com/upb-lea/deep-pmsm#citation",
    "https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning"
  ],
  "uses": [
    {
      "line": 92,
      "topic": "神经网络学习换热和损耗随工况变化的函数关系",
      "verdict": "WEAK",
      "location": "第 II-C 节式 (1)、第 V-B 节、第 VI 节",
      "url": "https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning",
      "note": "残差网络直接估计定子三处和磁体温度。式 (1) 定义跳连，模型没有显式输出热导或损耗。建议改为“神经网络可以从工况序列估计电机各部件温度”，若保留原意则改引热神经网络文献。"
    },
    {
      "line": 128,
      "topic": "利用公开台架数据比较监督学习方法",
      "verdict": "SUPPORTS",
      "location": "第 I 节脚注 1、第 IV-A 节表 IV、第 V-A 节图 7",
      "url": "https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning",
      "note": "原文给出公开数据链接，在同一测试集比较循环网络和时序卷积网络的估计误差，并考察模型大小的影响。可据此陈述已有比较，避免将公开发布与随后研究之间的因果关系写得过强。"
    },
    {
      "line": 344,
      "topic": "公开永磁同步电机台架数据的来源和采样方式",
      "verdict": "SUPPORTS",
      "location": "第 7481 页脚注 1、第 III 节开头及表 I（第 7482 页）、图 4（第 7483 页）",
      "url": "https://www.researchgate.net/publication/347485416_Estimating_Electric_Motor_Temperatures_With_Deep_Residual_Machine_Learning",
      "note": "原文指向同一 Kaggle 数据集并说明 52 kW 永磁同步电机台架和 2 Hz 采样。该文实验使用 140 小时数据，只支持出处和台架说明。稿中 1,330,816 行与 69 段应据所用数据集版本核对，49 段和端点数由本研究的划分与处理记录支持。"
    }
  ],
  "verdict": "FIX",
  "note": "保留监督学习对比及台架来源两处引用，收窄第 92 行的论断或改引直接建模热导与损耗的文献。第 344 行需区分原论文使用的 140 小时数据和本文实际使用的数据版本。"
}
