{
  "key": "wallscheid2016global",
  "existence": "VERIFIED",
  "metadata": "作者原稿署名依次为 Oliver Wallscheid、Joachim Böcker。题名 Global Identification of a Low-Order Lumped-Parameter Thermal Network for Permanent Magnet Synchronous Motors。IEEE Transactions on Energy Conversion，2016 年 3 月，第 31 卷第 1 期，354–365 页。DOI 10.1109/TEC.2015.2473673。第 566 行所列信息正确，未列 DOI。Crossref 将次作者转写为 Bocker，登记日期为 2015 年 9 月，正式卷期年份为 2016 年。",
  "urls": [
    "https://doi.org/10.1109/TEC.2015.2473673",
    "https://api.crossref.org/works/10.1109/TEC.2015.2473673",
    "https://ieeexplore.ieee.org/document/7275139/",
    "https://www.researchgate.net/publication/282332970_Global_Identification_of_a_Low-Order_Lumped-Parameter_Thermal_Network_for_Permanent_Magnet_Synchronous_Motors"
  ],
  "uses": [
    {
      "line": 92,
      "topic": "热容与热导的物理作用，以及是否所有 LPTN 都需预设换热、损耗随工况变化的函数形式",
      "verdict": "WEAK",
      "location": "作者稿第 II 节末关于局部与全局辨识的比较，第 III 节图 2、第 III-A 节式（4）–（7）及第 III-B 节式（8）–（11）",
      "url": "https://www.researchgate.net/publication/282332970_Global_Identification_of_a_Low-Order_Lumped-Parameter_Thermal_Network_for_Permanent_Magnet_Synchronous_Motors",
      "note": "图 2 以节点热容和支路热阻（热导的倒数）表示蓄热与传热。作者先指定损耗分配系数与电流、转速的关系，以及部分热阻与冷却液温度或转速的关系。第 II 节明确将预设函数关系的要求限定在全局 LPV 辨识，原句将其泛化到所有 LPTN。建议将后半句改为“在该文的全局参数辨识中，需预先选定部分热阻和损耗分配系数随工况变化的函数形式”。"
    },
    {
      "line": 128,
      "topic": "利用台架测量数据辨识集总热网络参数",
      "verdict": "SUPPORTS",
      "location": "作者稿摘要、第 III-A 节、第 IV 节式（19）–（22）及末段、表 I",
      "url": "https://www.researchgate.net/publication/282332970_Global_Identification_of_a_Low-Order_Lumped-Parameter_Thermal_Network_for_Permanent_Magnet_Synchronous_Motors",
      "note": "作者用约 40 小时的台架测量数据对 60 kW 永磁同步电机的四节点热网络进行全局辨识。第 IV 节说明了约束优化方法，表 I 列出热容、热阻和损耗模型系数，直接支持该句。"
    }
  ],
  "verdict": "FIX",
  "note": "保留文献及第 128 行引文。第 92 行将预设函数形式的要求限定到文中采用的全局辨识方法。"
}
