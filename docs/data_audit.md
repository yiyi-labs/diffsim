# 实测数据审计

来源：https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature

SHA256：`78f3d150f0f2ad9c5dc7ff24dd12c00d386ad530f48c1589ad24fcd88867d3ad`

实际 1,330,816 行，69 个 profile；无缺失。未删负电流或重复记录。时间依据官方 2 Hz 重建。

完整元数据、长度和划分见 data/manifests。划分按 seed=30 随机完整 profile；不按模型结果调整。
