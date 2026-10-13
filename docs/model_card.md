# 展示模型卡

模型：structured / seed 33。参数量：2005。模型选择只依据验证集宏MAE，checkpoint epoch 99。文件：artifacts/checkpoints/structured_33.pt。

模型SHA256：`2eff64fe08a68dc1feffe4ba85a215b38007f3682dc14d31b2953cc85c8ce33b`。数据SHA256：`78f3d150f0f2ad9c5dc7ff24dd12c00d386ad530f48c1589ad24fcd88867d3ad`。

任务：同一电机不同完整工况上的四部位温度开环预测。输入7项实测外部工况及统一派生特征；目标顺序pm、stator_yoke、stator_tooth、stator_winding。初值权限：仅profile起始四个温度标签。归一化只在训练profile拟合。

结构：两层32维条件MLP，14条非负有效热导和4个非负热源；3个正相对热容可学习，绕组参考热容固定1。softplus下界1e-5用于热导参数化，再乘0.002；热源softplus乘0.06。温度保留℃。每0.5秒零阶保持输入，5×5增广矩阵指数推进；训练与部署共用同一算子。

测试宏MAE 1.520℃，逐节点结果和失败工况见final_report。三种子离散度为模型分歧，不是置信区间。有效参数与相对热流未经绝对热量标定；不主张唯一可辨识、真实因果解释或实机安全保证。

许可：原始数据CC BY-SA 4.0；所借鉴TNN源码MIT。完整协议和参考资料分别见experiment_protocol.md、references.md。
