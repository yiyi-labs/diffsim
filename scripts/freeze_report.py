"""Generate reports/figures from frozen evaluations; never hard-code accuracy."""
import sys,os,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
if (root/'artifacts/experiments/search_report.json').exists() and json.loads((root/'artifacts/experiments/search_report.json').read_text()).get('complete'):
    from finalize_upgrade import main
    main()
    raise SystemExit(0)
os.environ['MPLCONFIGDIR']=str(root/'.cache/matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from thermotwin.data import metadata,load_profile,dump
from thermotwin import STATES
result=json.loads((root/'artifacts/evaluation.json').read_text(encoding='utf-8'))
selected=json.loads((root/'artifacts/selected_model.json').read_text())
diagnostics=json.loads((root/'artifacts/diagnostics.json').read_text())
numerical=json.loads((root/'artifacts/numerical_validation.json').read_text())
smoke=json.loads((root/'artifacts/api_smoke.json').read_text())
startup=json.loads((root/'artifacts/startup_validation.json').read_text())
import xml.etree.ElementTree as ET
test_suites=ET.parse(root/'artifacts/test-results.xml').getroot()
test_count=sum(int(s.attrib.get('tests',0)) for s in test_suites.iter('testsuite'))
test_failures=sum(int(s.attrib.get('failures',0))+int(s.attrib.get('errors',0)) for s in test_suites.iter('testsuite'))
run=next(r for r in result['runs'] if r['model']==selected['model'] and r['seed']==selected['seed'])
figdir=root/'artifacts/figures';figdir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#375965','text.color':'#264551','axes.edgecolor':'#a5b7bd','grid.color':'#e6eeee','figure.facecolor':'white'})
summaries=result['summary']; labels=[s['model'] for s in summaries]
fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained');values=[s['macro_mae_mean'] for s in summaries]
ax.bar(range(len(labels)),values,color=['#178e82' if s=='structured' else '#abbec8' for s in labels],width=.6)
for i,name in enumerate(labels):
    vals=[np.mean(r['macro']['mae']) for r in result['runs'] if r['model']==name and r['macro']]
    ax.scatter(np.linspace(i-.12,i+.12,len(vals)),vals,color='#244553',s=20,zorder=3)
    ax.text(i,max(vals)+.3,f'{np.mean(vals):.2f}',ha='center',fontsize=9)
ax.axhline(2,ls='--',color='#c89056',lw=1,label='Engineering target: 2 C')
ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Profile-macro MAE (C)',title='Independent test profiles | Three training seeds (except hold)');ax.tick_params(axis='x',labelrotation=18);ax.legend(frameon=False);ax.grid(axis='y',alpha=.5)
fig.savefig(figdir/'model_comparison.png',dpi=180);fig.savefig(figdir/'model_comparison.svg');plt.close(fig)
worst=max(run['profiles'],key=lambda k:np.mean(run['profiles'][k]['mae']));u,y=load_profile(int(worst));pred=np.load(root/f'artifacts/predictions/structured_{selected["seed"]}_{worst}.npz')['prediction'];t=np.arange(len(y))*.5/60
fig,axs=plt.subplots(2,2,figsize=(11,6),layout='constrained',sharex=True)
for j,ax in enumerate(axs.flat):
    ax.plot(t,y[:,j],color='#7f8e9a',lw=.9,label='Measured');ax.plot(t,pred[:,j],color='#178e82',lw=1.2,label='Open-loop prediction');ax.set(title=STATES[j],xlabel='Time (min)',ylabel='Temperature (C)');ax.grid(alpha=.6)
axs[0,0].legend(frameon=False);fig.suptitle(f'Worst profile by macro MAE: #{worst} | No state reset');fig.savefig(figdir/'worst_profile.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
space=numerical['pde_spatial'];temporal=numerical['pde_temporal'];axs[0].loglog([1/(r['grid']-1) for r in space],[r['semidiscrete_error_c'] for r in space],'o-',color='#178e82');axs[0].set(xlabel='Grid spacing',ylabel='Max error (C)',title='Spatial convergence, independent of time stepping')
axs[1].loglog([r['dt'] for r in temporal],[r['error_vs_semidiscrete_c'] for r in temporal],'o-',color='#bc8059');axs[1].set(xlabel='Time step (s)',ylabel='Max error (C)',title='Backward Euler time convergence');fig.savefig(figdir/'pde_convergence.png',dpi=180);plt.close(fig)

table='\n'.join(f'| {s["model"]} | {s["seeds"]} | {s["macro_mae_mean"]:.3f} ± {s["macro_mae_std"]:.3f} | {s["macro_p95_mean"]:.3f} |' for s in summaries)
node_table='\n'.join(f'| {node} | {run["macro"]["mae"][j]:.3f} | {run["macro"]["rmse"][j]:.3f} | {run["macro"]["p95"][j]:.3f} | {max(p["max"][j] for p in run["profiles"].values()):.3f} |' for j,node in enumerate(STATES))
robust=[]
for perturb in ['initial_plus_5C','input_noise_2pct']:
    values=[np.mean([np.mean(p[perturb]['mae']) for p in r['profiles'].values()]) for r in diagnostics['robustness']]
    robust.append(f'- {perturb}：三种子 profile 宏 MAE {np.mean(values):.3f} ± {np.std(values):.3f}℃。')
obs=diagnostics['observer_test']['profiles'];observer_mae=np.mean([p['metrics']['mae'] for p in obs.values()],axis=0)
warnings=[]
if np.mean(run['macro']['mae'])>2:warnings.append('展示模型宏 MAE 未达到约2℃工程目标。')
if np.mean(run['macro']['p95'])>5:warnings.append('展示模型宏平均 P95 未达到约5℃工程目标。')
worst_mae=float(np.mean(run['profiles'][worst]['mae']))
warnings.append(f'最差测试工况为 #{worst}，四节点平均 MAE {worst_mae:.3f}℃；保留全曲线，不能用整体均值掩盖该工况。')
text=f'''# ThermoTwin Lab 实施与实验交付报告

## 完成内容

研究方案升级后，已实现可审计数据流水线、基线、主模型、必要消融和初值保持参考、三个随机种子、完整 profile 开环评估、减少训练数据实验、初值与输入噪声扰动、部分观测估计、局部敏感度、联合工况支持范围、三维交互、课程实验及离线启动。新增方法的作用通过对照检验，不预设其一定优于现有方法。

数据官方第3版，CC BY-SA 4.0，实际1,330,816行、69个profile。原始 SHA256：`{result['data_sha256']}`。49组训练、10组验证、10组测试；测试共 {sum(p['samples'] for p in run['profiles'].values()):,} 行。最长测试连续滚动 {max(p['duration_s'] for p in run['profiles'].values())/3600:.2f} 小时。

## 统一协议结果

以下均为同一台电机独立测试工况，给定四节点真初值，之后只访问外部工况。每个完整profile等权；±为三种子标准差，不是置信区间。P95列为逐profile逐节点P95的平均，完整逐节点与逐样本指标在 artifacts/evaluation.json。

| 模型 | 种子数 | 宏 MAE ℃ | 宏 P95 ℃ |
|---|---:|---:|---:|
{table}

![模型对比](../artifacts/figures/model_comparison.png)

只依据验证集选择展示模型：structured，seed={selected['seed']}；验证宏MAE {run['validation_macro_mae']:.3f}℃。模型哈希 `{run['model_hash']}`。相同预算不代表不同模型均已达到其最佳可实现精度；本结果不是原论文数字的直接复现或SOTA结论。

| 节点 | 宏 MAE ℃ | 宏 RMSE ℃ | 宏 P95 ℃ | 全测试最大误差 ℃ |
|---|---:|---:|---:|---:|
{node_table}

## 失败与结论边界

{' '.join(warnings)} 全部实验共有 {sum(r['failures'] for r in result['runs'])} 个模型种子工况组合达到预定义计算失败条件。计算未发散不代表精度合格。Euler与指数积分的拟合差异由结果表报告；只有冻结参数的独立参考实验能单独归因积分误差。原始0.5秒采样下两者精度几乎相同，因此不支持“指数积分改善拟合精度”的结论。条件热导模型优于严格固定热导消融，但这仍是同一电机、当前预算与划分内的证据。

![最差工况](../artifacts/figures/worst_profile.png)

## 稳健性与部分观测

{chr(10).join(robust)}
- 少数据模型 structured_reduced 只使用预先固定的24个训练profile，均值、标准差与损失尺度全部重新拟合，三种子结果单列。
- 观测器仅使用每10秒一次的定子观测，pm不参与更新，初始四温度已知。seed=11观测器四节点平均宏MAE {np.mean(observer_mae):.3f}℃，PM宏MAE {observer_mae[0]:.3f}℃。这是额外观测收益，不是开环模型改进。
- 过程噪声密度在验证集的预设三项网格中选择；测量方差1℃²为假设。协方差不宣称具有已验证覆盖率。

## 数学与数值验证

自动检查共 {test_count} 项，失败或错误 {test_failures} 项。中断恢复测试对比连续训练的每个参数和每轮损失，确认恢复优化器、随机数和早停计数后逐项一致。

单节点、常数平衡、奇异A、热交换抵消、对称正参数、梯度有限差分、逐帧对齐、分块连续性、隐藏目标隔离、输入保持无未来读取、PDE最大值与能量衰减等由 tests 自动检查。单节点指数推进误差为浮点量级；不能转述为真实电机预测零误差。

空间误差从 {space[0]['semidiscrete_error_c']:.6f} 降至 {space[-1]['semidiscrete_error_c']:.6f}℃；步长减半时后向Euler误差约减半。绝热常数模态的V变化约 {numerical['adiabatic_constant_mode_change']:.2e}。冻结实测模型参数的积分器诊断见 artifacts/diagnostics.json。

![收敛实验](../artifacts/figures/pde_convergence.png)

## 运行与性能

页面统一为工作台：实测控制、三维温度、四节点读数、温度和转速曲线共享状态，解释与未来分支同页显示；课程和评估原位展开，顶部仅滚动定位。

独立启动实验从静止求解电气、机械和温度状态，允许电压爬升、惯量与黏性负载变化。默认1秒转速 {startup['rpm_at_1s']:.2f}rpm，10秒 {startup['rpm_at_10s']:.2f}rpm；Radau与DOP853最大转速差 {startup['radau_dop853_max_error']['rpm']:.2e}rpm，能量平衡残差 {startup['energy_balance_error_j']:.2e}J。它是合成教学等效电机，未标定为实测PMSM。详细推导与验证入口见 algorithm_validation.md。

启动：`.\\scripts\\start_demo.ps1`。导入、数学验证、训练、评估、导出命令见 README。数据、模型和前端资源本地保存，演示不依赖网络或现场训练。

本机CPU端到端检查：工况载入 {smoke['profile_load_seconds']:.3f}s；控制响应中位数 {smoke['control_median_ms']:.2f}ms，20次检查最大值 {smoke['control_max_ms']:.2f}ms；10分钟未来分支 {smoke['branch_600s_ms']:.2f}ms。这是一次本机测量，不是所有设备保证。浏览器实际帧率和截图另记 artifacts/browser_qa.json 与 artifacts/screenshots。

## 开源与可复现性

原作者TNN源码固定commit并保留MIT许可；本项目调整数据协议、归一化、共同特征和对齐，移除输出裁剪。版本与全部改动见 experiment_protocol.md。训练检查点记录数据、划分、输入、初值、积分器、种子、软件及源码哈希；开发期间没有可用提交号的运行明确记为uncommitted。依赖由requirements-lock.txt与npm锁文件固定。

## 后续改进

真实部署仍需要传感器接入、边界换热和绝对热容量标定、跨电机外部验证及独立故障标签。当前四节点不可提供真实空间热点；合成电路和PDE实验不替代实测多物理场验证。未来可在另留完整校准profile后研究预测区间，并进一步检验参数可辨识性与跨工况解释稳定性。
'''
text=text.replace('启动：`.\\scripts\\start_demo.ps1`。','启动：`.\\scripts\\start_demo.cmd`，或使用 README 中的直接 Python 命令。')
observability=json.loads((root/'artifacts/observability_validation.json').read_text(encoding='utf-8'))
text+=f'''

## 总体设计升级与可观测性深化

早期研究主线的完整数据与推导现收纳在原位展开区，当前主界面以公式和计算为中心。完整工况测试指标、消融对照和算法核验直接读取冻结产物；旧测试和模型不重选、不重训。设计依据见 design_upgrade.md，新版多尺寸交互检查见 artifacts/design_qa.json。

新增测点分析使用同一已训练模型在当前输入下的冻结状态矩阵。假定四节点初值独立标准差5℃、每10秒观测选定定子、独立1℃测量噪声、模型准确且无过程噪声，计算有限采样信息矩阵及初始PM后验协方差。它是课程中状态转移与初值问题的延伸，不是经实测校准的预测区间。

可复现示例为 profile {observability['profile_id']} / {observability['origin_time_s']:.0f}s：三个定子测点将初始PM理论标准差从5降为 {observability['final_pm_initial_std_c']:.4f}℃；数值秩 {observability['numerical_rank']}/4。矩阵指数扰动响应与独立DOP853最大差 {observability['independent_dop853_max_error_c']:.2e}℃。无热耦合反例的PM标准差仍为 {observability['uncoupled_pm_std_c']:.1f}℃。这些数值检验实现，不代表实际预测精度。

新增四项测试覆盖信息矩阵、高斯条件化交叉验证、无耦合反例、观测信息单调性、独立积分和真实目标/未来输入隔离。推导、假设和复现入口见 observability.md。
'''
integration_path=root/'artifacts/integration_validation.json'
if integration_path.exists():
    integration=json.loads(integration_path.read_text(encoding='utf-8'))
    text+=f"""

## 公式计算台与动画更新

当前 ThermoTwin Studio 以电机动画、热平衡右端项、单步积分与连续轨迹为中心；背景、启动教学、干预和观测信息原位展开。矩阵指数、Euler、RK4 使用同一冻结 A、b；默认0.5s演算与回放状态同步返回。单步为FP64，连续回放为FP32，尾数差明确标注。

重新实现分段剖切、端部绕组、拆解缓动和有向热流粒子。启动转角由ODE积分，实测回放按带符号rpm映射；视觉角度缩小1/200。热流粒子速度仅为示意。

3个训练种子、10个独立测试工况、3个时刻、4种步长，共{integration['cases']}例。增广矩阵指数与独立DOP853最大温差{integration['worst']['dop853_difference_c']:.4e}℃；PyTorch与SciPy指数推进最大差{integration['worst']['torch_scipy_difference_c']:.4e}℃；半群一致性差{integration['worst']['semigroup_difference_c']:.4e}℃。大步长Euler/RK4误差完整保留，不能据此声称提高实际预测精度。

实际截图和交互记录见 artifacts/studio_qa.json、artifacts/screenshots/studio-*.png；复现单步核验使用 scripts/verify_integration.py。设计与讲解顺序见 design_upgrade.md 和 demo_script.md。
"""
(root/'docs/final_report.md').write_text(text,encoding='utf-8')
card=f'''# 展示模型卡

模型：structured / seed {selected['seed']}。参数量：{run['parameters']}。模型选择只依据验证集宏MAE，checkpoint epoch {run['epoch']}。文件：artifacts/checkpoints/structured_{selected['seed']}.pt。

模型SHA256：`{run['model_hash']}`。数据SHA256：`{result['data_sha256']}`。

任务：同一电机不同完整工况上的四部位温度开环预测。输入7项实测外部工况及统一派生特征；目标顺序pm、stator_yoke、stator_tooth、stator_winding。初值权限：仅profile起始四个温度标签。归一化只在训练profile拟合。

结构：两层32维条件MLP，14条非负有效热导和4个非负热源；3个正相对热容可学习，绕组参考热容固定1。softplus下界1e-5用于热导参数化，再乘0.002；热源softplus乘0.06。温度保留℃。每0.5秒零阶保持输入，5×5增广矩阵指数推进；训练与部署共用同一算子。

测试宏MAE {np.mean(run['macro']['mae']):.3f}℃，逐节点结果和失败工况见final_report。三种子离散度为模型分歧，不是置信区间。有效参数与相对热流未经绝对热量标定；不主张唯一可辨识、真实因果解释或实机安全保证。

许可：原始数据CC BY-SA 4.0；所借鉴TNN源码MIT。完整协议和参考资料分别见experiment_protocol.md、references.md。
'''
(root/'docs/model_card.md').write_text(card,encoding='utf-8')
print('Reports and figures generated; selected seed',selected['seed'],'worst profile',worst)
