# 只读审计与环境决策

审计日期：2026-10-13。初始 sim 目录为空，既有源码和 Git 修改均不存在，上级也不是 Git 仓库。已在 sim 边界初始化独立仓库。只读查看了上一级课程资料和明确提供的附件，未扫描其他项目。

Python 3.10.5，NumPy 2.2.6，SciPy 1.15.3，pandas 2.3.3，PyTorch 2.14.0+cpu；Node 24.15.0，npm 11.12.1。CPU 逻辑核 16，磁盘初始可用约 799 GB。检测到 NVIDIA RTX 5070 系列显卡和约 8 GB 显存；当前 PyTorch CUDA 不可用。初始CIM内存查询受限，随后通过只读系统内存接口核对物理内存约63.59GiB，详见artifacts/hardware.json。

采用项目 .venv，初始复用已安装数值库，只在项目环境安装缺失依赖。CPU 小矩阵基准记录在 artifacts/benchmark.json，足以支持本次训练；没有修改 CUDA、驱动或系统 Python。

原始数据通过 Kaggle 官方接口下载，原作者 TNN 通过官方 GitHub 获取。版本、原文件 SHA256、许可和数据划分写入 data/manifests。Git 忽略原始数据、环境、训练产物与可重建缓存。

本地网络及 Vite 路径解析需要沙箱外执行，操作限定本项目依赖、官方公开来源及本地服务。没有读取个人凭据。
