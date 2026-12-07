"""Publish the course report from exactly the same release data as the website."""
import sys,json,os
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from thermotwin import ROOT
from thermotwin.data import dump
from thermotwin.registry import release,published_results


def main():
    search=json.loads((ROOT/'artifacts/experiments/search_report.json').read_text())
    if not search.get('complete'): raise RuntimeError('Search not finalized')
    current=release(); result=published_results()
    integration=json.loads((ROOT/'artifacts/integration_validation.json').read_text())
    verification=json.loads((ROOT/'artifacts/upgrade_validation.json').read_text())
    suites=list(ET.parse(ROOT/'artifacts/test-results.xml').getroot().iter('testsuite'))
    count=sum(int(s.get('tests',0)) for s in suites); failed=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
    dump(ROOT/'artifacts/released_evaluation.json',result)
    labels={'structured':'正式结构保持 ODE','structured_baseline':'升级前结构保持 ODE','lptn':'经典热网络','gru':'GRU','tnn':'受控 TNN','fixed_conductance':'匹配配置的固定热导','hold':'保持初温'}
    summaries={r['model']:r for r in result['summary']}; score=summaries['structured']; chosen=search['chosen']
    table='\n'.join(f"| {labels.get(r['model'],r['model'])} | {r['seeds']} | {r['macro_mae_mean']:.4f} ± {r['macro_mae_std']:.4f} | {r['macro_p95_mean']:.4f} |" for r in result['summary'])
    screen='\n'.join(f"| {r['config']['experiment_id']} | {r['mae']:.4f} | {r['pm_mae']:.4f} | {r['parameters']} | {r['training_seconds']:.1f} |" for r in search['screening'])
    final='\n'.join(f"| {r['config']['experiment_id']} | {r['mae']:.4f} | {r['pm_mae']:.4f} | {r['p95']:.4f} | {r['worst_profile_mae']:.4f} |" for r in search['finalists'])
    outcome='通过全部采用门槛，正式发布候选。' if current['adopted'] else '候选未通过全部采用门槛，保留原正式模型；未根据测试结果继续调参。'
    gates=json.dumps({'validation':search['validation_gate'],'test':search['test_gate']},ensure_ascii=False,indent=2)
    report=f'''# 第30题：电机温度数字孪生课程研究报告

## 研究问题与课程主线

由电流、电压、转速、环境与冷却条件，从四个起始温度出发，能否用微分方程持续预测电机内部温度，并解释温升、冷却和测量的价值？

热传导 PDE → 部件平均温度与集总 ODE → 数据辨识系数 → 区间积分 → 独立工况评估。模型是实测数据驱动的回放原型，未连接实机；四节点不代表完整三维温度场。课程资料对应见 [课程对应表](course_map.md)。

## 数学模型与计算

\\[C_i\\dot T_i=p_i(u)+\\sum_jg_{{ij}}(u)(T_j-T_i)+\\sum_rg_{{ir}}(u)(T_r-T_i).\\]

从守恒 PDE 对部件体积积分并作平均温度和等效换热闭合。热容为正、热导非负且内部连接对称；固定绕组参考热容为 1，参数是有效相对量。神经网络只辨识热源与热导，温度由初值问题求出。

\\[\\dot T=A(u)T+b(u),\\quad A=-C^{{-1}}K,\\quad [F,q;0,1]=\\exp(h[A,b;0,0]).\\]

每 0.5 s 将外部输入保持常值，以增广矩阵指数求 F、q，再计算 T(k+1)=FT(k)+q。避免对 A 求逆；精确性只针对冻结后的仿射方程。正式滚动使用 FP32，演算核验使用相同系数的 FP64 积分。数值误差和实测预测误差分开评价。

相同输入下的初值差满足 CδT′=−KδT，V=δTᵀCδT/2，V′=−δTᵀKδT≤0。冻结工况的对称算子 C^(-1/2)KC^(-1/2)=QΛQᵀ 给出快慢热模态；时间常数为 1/λ。绝热零模态不衰减，重复特征值对应的基向量不唯一。

PDE 教学基准使用两端 20℃、两个正弦初始模态、α=0.05 的一维热传导。4/8/16 内部节点以矩阵指数推进以隔离空间误差，实测收敛阶为 {verification['spatial_orders'][0]:.3f}、{verification['spatial_orders'][1]:.3f}；后向 Euler 教学单独分析时间误差。该杆状问题只解释离散方法，未用于电机几何标定。

可观测性为课程延伸：同一 Φ=e^(At) 传播初温扰动，W=ΣΦᵀHᵀR⁻¹HΦ，后验协方差 (P₀⁻¹+W)⁻¹。P₀=25I、R=I、每 10 s 观测定子，假设准确模型、无过程噪声；它是初温信息分析，不是实测校准的预测置信区间。

## 数据用途与信息权限

Kaggle Electric Motor Temperature：1,330,816 行、69 个 profile，49/10/10 完整工况隔离。七个输入为 ambient、coolant、u_d、u_q、motor_speed、i_d、i_q；四温度目标为 pm、stator_yoke、stator_tooth、stator_winding。profile_id 仅用于分组，torque 未参与训练。派生 I²、U²、绝对转速形成十维特征。归一化仅拟合训练集。

测试只用四节点真实 T(0)，之后连续开环，分块不重置真实温度。观测校正另行允许定子测量，不能与开环权限混同。文件导入只作推理，不改训练划分或归一化；缺失初温必须显式补齐。外部文件指标排除 t0，并报告有效观测覆盖率，与冻结测试成绩分开。

## 正式模型与独立测试

当前发布：`{current['model_id']}`；模型 SHA256：`{current['model_hash']}`。

正式宏 MAE 为 **{score['macro_mae_mean']:.4f} ± {score['macro_mae_std']:.4f} ℃**。每个 profile 等权，再对三个种子等权；± 为种子标准差，不是置信区间。网页与本报告读取相同发布记录及评估结果。

| 方法 | 种子数 | 宏 MAE / ℃ | 宏 P95 / ℃ |
|---|---:|---:|---:|
{table}

基线比较限定于本数据划分、特征和预算；不代表各方法的能力上限。新颖性定位为课程研究中的结构整合、受控改进和可核验应用，已有 TNN 是相关先行研究，不宣称首创或 SOTA。

## 受控优化与采用决定

预先规定 12 配置（宽度 16/32/64，窗口 512→1024 或 1024→2048，MSE 或 Huber δ=0.1）；seed 11 筛选，验证前二补齐 seeds 22、33。原配置 seed 11 复用已有同配置检查点。最多三项单因素回退仅用于归因，不用测试集调参。不同窗口与宽度的计算成本单列，不声称预算等价。

| 配置 | seed 11 验证 MAE | PM MAE | 参数量 | 最佳点训练秒数 |
|---|---:|---:|---:|---:|
{screen}

| 三种子候选 | 宏 MAE | PM MAE | 宏 P95 | 最差工况 MAE（种子均值） |
|---|---:|---:|---:|---:|
{final}

验证选定 `{chosen['config']['experiment_id']}`。{outcome}只有验证门槛通过才评估唯一冻结候选的测试集；未进入测试时 test 为 null。

```json
{gates}
```

单因素回退和逐工况配对误差保存在 artifacts/experiments/search_report.json 及各配置验证文件；测试若运行，仅对应这一个冻结候选。训练全过程和随机状态均保存，可从 latest 恢复。正式界面不展示失败候选作为升级成果。

## 正确性与交互验收

- 自动测试：{count} 项，{failed} 失败；覆盖数学、数据隔离、API、训练恢复、不同网络宽度和导入约束。
- 当前配置三种子单步积分：{integration['cases']} 例，DOP853 最坏差 {integration['worst']['dop853_difference_c']:.3e} ℃。
- 热模态独立 DOP853：{verification['cases']} 个工况起点，最坏差 {verification['worst_dop853_error_c']:.3e} ℃；另测重构、加权正交、重复特征值子空间、绝热零模态。
- PDE 边界、能量衰减与空间收敛已验证；保留原解析解、数值稳定性与合成启动验证。
- 网页布局与交互证据见 artifacts/upgrade_ui_qa.json 和 artifacts/screenshots。已知限制、实测/模型/合成来源均在对应视图简要标识。

## 界面与工程交付

同页三个区域：模型工作台、模型对比、数据与导入。工作台的“怎么算／为什么慢／如何测”共用模型、工况和当前时刻。课程实验与应用推演原位展开；调参过程与失败记录留在报告中。

前端入口仅负责挂载；工作台、分析、课程、数据和比较按职责拆分，共用会话控制。样式为单一设计系统。后端分离导入、注册发布、会话、数学与实验管理；训练和演示复用模型算子。当前模型由 release.json 指定，不根据上传数据重选。

本机 8765 在系统保留端口范围内，默认改为 18765。执行 `scripts/start_demo.cmd`，访问 http://127.0.0.1:18765/；也可传入其他端口。运行不联网、不训练、不修改全局脚本执行策略。

数据来源与许可、原作者 TNN 版本见 [参考资料](references.md)。详细推导见 [数学模型](math_model.md)，演示路线见 [六分钟演示稿](demo_script.md)。
'''
    (ROOT/'docs/final_report.md').write_text(report,encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.hashsalt':'thermotwin-upgrade'})
    chosen_names=['structured','tnn','lptn','gru']; vals=[summaries[n]['macro_mae_mean'] for n in chosen_names]
    fig,ax=plt.subplots(figsize=(8,4));bars=ax.barh([labels[n] for n in chosen_names],vals,color=['#3d60c6','#9eafc7','#9eafc7','#9eafc7']);ax.invert_yaxis();ax.set_xlabel('完整测试工况宏 MAE / ℃');ax.bar_label(bars,fmt='%.3f',padding=5);ax.set_xlim(0,max(vals)*1.18);ax.spines[['top','right']].set_visible(False);fig.tight_layout()
    fig.savefig(ROOT/'artifacts/figures/released_comparison.png',dpi=180);plt.close(fig)
    print(json.dumps({'model_id':current['model_id'],'mae':score['macro_mae_mean'],'tests':count,'failures':failed},ensure_ascii=False))


if __name__=='__main__': main()
