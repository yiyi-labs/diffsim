# 正式实施与复现指南

## 启动与模型发布

在项目目录执行 `scripts/start_demo.cmd`，打开 http://127.0.0.1:18765/ 。可传入其他端口；原 8765 当前属于本机系统保留范围。此入口无需修改 PowerShell 执行策略，启动不训练、不下载。

使用项目 `.venv/Scripts/python.exe` 运行以下脚本：

- scripts/upgrade_models.py：12 配置搜索，seed 11 初筛，前二补齐 22、33；中断后重新运行从各实验 latest 恢复，完成配置不重复训练。
- scripts/verify_integration.py：当前正式配置三种子 × 10 测试工况 × 3 起点 × 4 步长，共 360 例积分核验。
- scripts/verify_upgrade.py：热模态独立 DOP853 核对、PDE 空间误差与收敛阶。
- scripts/api_smoke.py --port 18765：服务启动后的接口核验。
- scripts/freeze_report.py：读取当前正式发布结果生成报告和比较图。
- scripts/project.py export：导出报告、数据清单、训练实验记录和验证证据，不含原始大数据与模型权重。

新实验按 experiment_id 保存在 artifacts/experiments，旧检查点不覆盖。完整配置及数据哈希在 protocol.json。验证集宏 MAE 至少改善 3%，PM/P95/最差工况不恶化，才冻结唯一候选进入测试；测试还要求推理耗时不超过基线两倍。未通过则保留旧模型，禁止用测试结果继续调参。

当前模型由 artifacts/release.json 指定；代表种子只按验证集选择。registry.published_results 是网页与报告的共同结果入口。legacy selected_model.json 保留为原始实验记录。新模型若采用，固定热导消融必须匹配新宽度、训练窗口和损失。

## 数据与文件契约

内置数据按完整工况 49/10/10 划分，标准化只拟合训练集。七运行输入驱动模型，后续温度不进入开环输入；分块不重置真实初温或 GRU 隐藏状态。

网页上传 UTF-8 CSV：七输入必需，profile_id 可选，四温度观测列可选；单位为 ℃、V、A、rpm、s。time_s 若存在须按工况以 0.5 s 递增，否则构造名义时间。每工况至少两行。输入不能缺失或非有限，温度观测可以缺失。四初温优先用首行，缺项由用户显式补齐。

单文件上限 50 MB、25 万行、100 工况。原始 CSV、SHA256、工况数组保存于独立的 .cache/imports，不调用 data.prepare，不改训练划分或归一化。

导入误差只统计 t0 后有效观测并报告覆盖率。无后续温度不生成精度排名。对比模型使用固定验证集选出的代表检查点，同输入、同初值。导出包括源时间、相对时间、预测、观测、误差及模型版本。导入结果不混入正式测试成绩。

## 接口与代码职责

- GET /api/release、/api/models、/api/results：正式发布、可比较模型与当前成绩。
- POST /api/datasets：CSV 原始字节；返回数据标识、工况键、初温及观测可用性。GET /api/datasets/template 下载模板。
- POST /api/sessions：内置 profile_id，或 dataset_id + profile_key；可选 initial_temperature 与 model_id。旧 seed 参数可指定原基线种子，不与 model_id 同时使用。
- 会话下 control、calculation、modes、observability、branches、observer 与 timeline、export 共用同一模型、数据和起点。GRU/TNN 只用于预测对比，不开放不适用的热网络分析。

后端 imports 管推理数据，registry 管正式发布，sessions 管运行状态；models 是训练与推理共用算子；integration/modal/physics/observability/monitoring 各管相应数学计算；server 管请求校验与路由。experiments 管预先规定的搜索及采用门槛。

前端 main 只挂载 App；useSession 统一管理回放及请求取消。工作台、分析、课程、数据与比较按组件职责拆分。应用样式只保留 style.css；Formula 显式引入 KaTeX 样式。

## 验收

先执行完整 pytest 并输出 artifacts/test-results.xml，再执行数学核验与 API 核验；浏览器验证导入、工况切换、三个分析视图、课程实验、启动与响应式布局。网页与报告从相同发布记录读取指标，调参历史和失败实验保存在报告中，不放入默认展示。
