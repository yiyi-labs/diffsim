{
  "key": "kirchgassner2021dataset",
  "existence": "VERIFIED",
  "metadata": "DataCite 注册记录与第 555 行相符。依次为 Wilhelm Kirchgässner、Oliver Wallscheid、Joachim Böcker，题名 Electric Motor Temperature，Kaggle 于 2021 年发布的版本，DOI 10.34740/KAGGLE/DSV/2161054。资源类型为数据集，刊会、卷期及页码均不适用。",
  "urls": [
    "https://api.datacite.org/dois/10.34740/KAGGLE/DSV/2161054",
    "https://doi.org/10.34740/KAGGLE/DSV/2161054",
    "https://www.kaggle.com/dsv/2161054",
    "https://www.kaggle.com/wkirgsn/electric-motor-temperature/activity",
    "https://www.kaggle.com/api/v1/datasets/view/wkirgsn/electric-motor-temperature",
    "https://arxiv.org/pdf/2001.06246#page=2",
    "https://arxiv.org/pdf/2001.06246#page=4",
    "https://ena.lpnu.ua/bitstreams/461fcd8e-bc32-4a5b-b560-a13c941507d0/download#page=24"
  ],
  "uses": [
    {
      "line": 88,
      "topic": "台架温度记录与两工况示例直接相关",
      "verdict": "SUPPORTS",
      "location": "Kaggle 数据卡 Content、measures_v2.csv 的 pm 和 stator_winding 字段。开发摘录 measurements.json 中 2、32 号工况的段内零基索引 2400、3600。",
      "url": "https://www.kaggle.com/wkirgsn/electric-motor-temperature/activity",
      "note": "按 2 Hz 复算，32 号工况从 20 到 30 分钟绕组变化 −14.4042 ℃，磁体变化 +15.5246 ℃。第 30 分钟，2、32 号工况的绕组分别为 102.2150、102.2536 ℃，磁体分别为 38.3711、74.2704 ℃，均与舍入值一致。这些数字源于本文对记录的计算，数据卡说明字段及采样条件。"
    },
    {
      "line": 128,
      "topic": "公开数据与监督学习对照相关，但需区分公开版本和研究影响",
      "verdict": "WEAK",
      "location": "Kaggle 数据卡 UPDATE 26.04.2021、Temperature Estimation based on this dataset。同期基准论文预印本第 2 页脚注 1、第 4 页第 III 节首段及摘要。",
      "url": "https://arxiv.org/pdf/2001.06246#page=4",
      "note": "数据卡可证数据已公开。基准论文明确链接同一 Kaggle 项目并比较多种监督学习方法，但用的是约 139 小时记录。2021 年 4 月扩充版增补 17 段，合计约 185 小时。数据卡本身不足以证明公开数据推动了比较。可改为“已有研究利用该台架的早期公开数据比较了多种监督学习方法”，并保留基准论文引文。"
    },
    {
      "line": 344,
      "topic": "公开永磁同步电机台架来源、采样和工况标识直接相关",
      "verdict": "SUPPORTS",
      "location": "Kaggle 数据卡 Context、Content、UPDATE 26.04.2021 及 measures_v2.csv 文件说明。行数和工况数可交叉核对利沃夫理工大学资料第 24 页第 3.1 节。",
      "url": "https://www.kaggle.com/wkirgsn/electric-motor-temperature/activity",
      "note": "原始数据卡确认帕德博恩大学 LEA 的永磁同步电机台架、2 Hz 采样和 profile_id 区分测量段。1,330,816 行、69 段与所列二手资料吻合，未读取完整数据重计。49 段开发集、132.6 小时及 95,498 个端点属于本文划分与处理，单凭本条引文为 UNVERIFIED。"
    }
  ],
  "verdict": "FIX",
  "note": "保留数据集条目及三处来源引用。第 128 行宜明确早期数据版本，并将方法比较的依据落在对应研究上。第 88 行温差由开发摘录复算，第 344 行开发集统计应由本文实验记录支撑。"
}
