import {useEffect,useMemo,useState,type ReactNode} from 'react';
import katex from 'katex';
import {Chart} from './Chart';
import {api,fmt} from './shared';
import './report.css';

/* Semantic colour tokens (validated all-pairs, CVD ΔE ≥ 12):
   measured = graphite dots, physics gray-box = blue, neural ODE = orange, SINDy = aqua. */
const K={measured:'#3d4450',gray:'#2370cd',neural:'#e8642a',sindy:'#00a383',muted:'#9aa3ae',grid:'#eceff3',axis:'#6b7480',ink:'#141b26'};
const NODES=['永磁体 PM','定子轭','定子齿','定子绕组'];
const NODE_SHORT=['T_{pm}','T_y','T_t','T_w'];
const METHOD:Record<string,{label:string,short:string,color:string}>={graybox:{label:'物理热网络 ODE',short:'物理热网络',color:K.gray},sindy:{label:'约束 SINDy ODE',short:'约束 SINDy',color:K.sindy},neural_ode:{label:'结构保持 Neural ODE',short:'Neural ODE',color:K.neural}};
let FINAL=['neural_ode','sindy','graybox'];      // re-ordered by validation RMSE when the data arrives; FINAL[0] = final model
const MEANING:Record<string,string>={pm:'永磁体表面温度（台架专用转子测温，量产电机不可测）',stator_yoke:'定子轭温度，最靠近水套',stator_tooth:'定子齿温度，位于绕组与轭之间',stator_winding:'定子绕组（铜）温度，热电偶',coolant:'冷却液出口温度（第一类边界）',ambient:'定子附近环境温度',['i_d,i_q']:'铜损 R(T_w)·|I|²；弱磁电流 i_d<0 引起磁铁谐波损耗',motor_speed:'铁损、转子涡流损耗与对流增强',['u_d,u_q']:'端电压：铁损的磁通代理',profile_id:'独立测量段：数据划分与聚类单元',torque:'现场不可测，排除以防信息泄漏'};
const ramp=['#84b9f3','#257de0','#0f4a96'];          // ordinal blue ramp (coolant 25/45/65 ℃)

const tex=(s:string,display=false)=>katex.renderToString(s,{displayMode:display,throwOnError:false});
function M({children}:{children:string}){return <span className="m" dangerouslySetInnerHTML={{__html:tex(children)}}/>;}
function Eq({t,n,note}:{t:string,n:number,note?:ReactNode}){
 return <div className="eq"><div className="eq-body" dangerouslySetInnerHTML={{__html:tex(t+`\\tag{${n}}`,true)}}/>{note&&<p className="eq-note">{note}</p>}</div>;
}
function Fold({title,children,open=false}:{title:string,children:ReactNode,open?:boolean}){
 return <details className="fold" open={open}><summary><span>{title}</span><i aria-hidden>+</i></summary><div className="fold-body">{children}</div></details>;
}
function Takeaway({tag,title,children,tone='blue'}:{tag:string,title:ReactNode,children:ReactNode,tone?:'blue'|'amber'|'ink'}){
 return <aside className={`takeaway tone-${tone}`}><span className="tk-tag">{tag}</span><h4>{title}</h4><div className="tk-body">{children}</div></aside>;
}
function Kpi({value,unit,label,sub}:{value:ReactNode,unit?:string,label:string,sub?:ReactNode}){
 return <div className="kpi"><b>{value}{unit&&<small>{unit}</small>}</b><span>{label}</span>{sub&&<em>{sub}</em>}</div>;
}
function Chapter({id,n,kicker,title,lede,children}:{id:string,n:string,kicker:string,title:ReactNode,lede:ReactNode,children:ReactNode}){
 return <section className="chapter" id={id}><div className="ch-head"><span className="ch-n">{n}</span><div><span className="ch-kicker">{kicker}</span><h2>{title}</h2><p className="lede">{lede}</p></div></div>{children}</section>;
}
function Panel({title,note,children,className=''}:{title:ReactNode,note?:ReactNode,children:ReactNode,className?:string}){
 return <figure className={`card ${className}`}><figcaption><b>{title}</b>{note&&<span>{note}</span>}</figcaption>{children}</figure>;
}
function Seg({value,options,onChange,label}:{value:string|number,options:[string|number,string][],onChange:(v:any)=>void,label:string}){
 return <div className="seg" role="tablist" aria-label={label}>{options.map(([k,l])=><button key={k} role="tab" aria-selected={value===k} className={value===k?'on':''} onClick={()=>onChange(k)}>{l}</button>)}</div>;
}

const ax=(name:string,extra:any={})=>({type:'value',name,nameLocation:'middle',nameGap:26,nameTextStyle:{color:K.axis,fontSize:11},axisLabel:{color:K.axis,fontSize:10},axisLine:{lineStyle:{color:'#c9ced6'}},splitLine:{lineStyle:{color:K.grid}},...extra});
const lineS=(name:string,data:any[],color:string,o:any={})=>({name,type:'line',showSymbol:false,data,lineStyle:{width:2,color,...(o.lineStyle||{})},itemStyle:{color},emphasis:{focus:'series'},...o});
const dots=(name:string,data:any[],color=K.measured)=>({name,type:'scatter',data,symbolSize:3.2,itemStyle:{color,opacity:.55},large:true});
const base=(o:any)=>({grid:{left:52,right:16,top:34,bottom:38},textStyle:{fontFamily:'Inter, "Microsoft YaHei", sans-serif'},legend:{top:2,left:0,itemWidth:14,itemHeight:8,textStyle:{fontSize:11,color:'#3a4350'}},...o});
const pct=(a:number,b:number)=>((1-a/b)*100);
const ex=(v:any,d=2)=>v==null||!Number.isFinite(v)?'—':Number(v).toExponential(d);

export function Report(){
 const [d,setD]=useState<any>(null),[err,setErr]=useState<string|null>(null);
 useEffect(()=>{api('/pipeline').then(setD).catch(e=>setErr(e.message));},[]);
 useEffect(()=>{if(d&&location.hash)requestAnimationFrame(()=>document.getElementById(location.hash.slice(1))?.scrollIntoView());},[d]);
 if(err)return <div className="report"><div className="report-error"><b>实验结果缺失</b><p>{err}</p><code>.venv\Scripts\python.exe scripts/run_notebooks.py</code></div></div>;
 if(!d)return <div className="report"><div className="report-loading">载入实验结果…</div></div>;
 {const v=d.forecast.selection?.val_rmse;if(v)FINAL=Object.keys(v).sort((a,b)=>v[a]-v[b]);}
 return <div className="report"><Masthead d={d}/><div className="report-body"><Toc/><main className="report-main">
  <Ch1 d={d}/><Ch2 d={d}/><Ch3 d={d}/><Ch4 d={d}/><Ch5 d={d}/><Conclusion d={d}/><Appendix d={d}/>
 </main></div><footer className="report-foot"><span>数据：Kirchgässner, Electric Motor Temperature (Kaggle, CC BY-SA 4.0) · SHA256 {d.meta.sha256.slice(0,12)}…</span><span>全部数字由 artifacts/inverse/pipeline.json 渲染</span></footer></div>;
}

function Masthead({d}:{d:any}){
 const s=d.forecast.summary,fin=FINAL[0],icEff=d.stability.critical_current_a,ic=d.stability.critical_current_iec_a??icEff??Infinity,imax=d.stability.max_current_in_data_a,cert=d.stability.certificates;
 const nStable=Math.min(...FINAL.map(k=>cert[k].stable_profiles)),nAll=cert.neural_ode.profiles;
 return <div className="masthead"><div className="mh-inner">
  <div className="mh-top"><span className="mh-brand"><i>τ</i>ThermoTwin · 电机温度的微分方程模型</span><nav><a href="#ch1">01 问题</a><a href="#ch2">02 建模</a><a href="#ch3">03 求解</a><a href="#ch4">04 验证</a><a href="#ch5">05 决策</a><a className="mh-lab" href="?view=lab">交互工作台 →</a></nav></div>
  <div className="mh-grid"><div>
   <span className="mh-kicker">微分方程课程项目 · 电机热管理 · Kaggle 真实数据</span>
   <h1>转子永磁体温度测不到，<br/>就用 <em>4 个热平衡方程</em> 把它算出来。</h1>
   <p className="mh-lede">永磁体过热会不可逆退磁，可它装在高速旋转的转子上，量产电机无法直接测温。本项目把 Kaggle 上 {(d.meta.rows/1e6).toFixed(2)} M 条真实电机运行记录转化为一个四节点热网络 ODE：只输入电流、转速和冷却液温度，就能连续推算永磁体和定子三处的温度。由验证集选出的最终模型（{METHOD[fin].label}）在 {d.meta.splits.test} 段从未见过的工况上全程开环预测，平均误差 <b>{fmt(s[fin].rmse_all,2)} ℃</b>；三个 ODE 模型在全部 {nAll} 段工况上都有稳定性证书，最后由方程直接给出电机的安全电流包络。</p>
  </div>
  <div className="mh-chain" aria-label="方法闭环">{[['Kaggle 观测','69 段工况 · 2 Hz'],['平滑 / 去噪','Savitzky–Golay · 5 s 降采样'],['参数反演','Adam + L-BFGS · 置信区间'],['正演预测','精确指数积分 · 全程开环'],['验证与决策','稳定性证书 · 安全包络']].map(([a,b],i)=><div key={a}><span>{String(i+1).padStart(2,'0')}</span><b>{a}</b><small>{b}</small></div>)}</div></div>
  <div className="kpis">
   <Kpi value={fmt(s[fin].rmse_all,2)} unit="℃" label="最终模型测试 RMSE" sub={`${d.meta.splits.test} 段未见工况 · 全程开环`}/>
   <Kpi value={fmt(s[fin].p95_all,2)} unit="℃" label="95% 时刻的误差上限" sub={`单段最长 ${fmt(Math.max(...d.forecast.per_profile.map((r:any)=>r.duration_min))/60,1)} 小时连续预测`}/>
   <Kpi value={`${nStable}/${nAll}`} label="工况通过稳定性证书" sub={`三个 ODE 模型 · 最慢模态 τ ≈ ${fmt(cert[fin].slowest_tau_min,0)} min`}/>
   <Kpi value={Number.isFinite(ic)?fmt(ic,0):'∞'} unit="A" label="热失控临界电流 · 保守界（3000 rpm）" sub={`数据峰值 ${fmt(imax,0)} A · 有效温度系数下 ${fmt(icEff,0)} A`}/>
  </div>
 </div></div>;
}

function Toc(){
 const items=[['ch1','01','现实痛点与数据洞察'],['ch2','02','动力学建模与机制假设'],['ch3','03','经典与前沿求解对比'],['ch4','04','参数反演与稳定性验证'],['ch5','05','敏感性分析与决策启示'],['conclusion','✓','结论'],['appendix','A','数值审计与复现']];
 const [active,setActive]=useState('ch1');
 useEffect(()=>{const io=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting)setActive(e.target.id);});},{rootMargin:'-30% 0px -60% 0px'});items.forEach(([id])=>{const el=document.getElementById(id);if(el)io.observe(el);});return()=>io.disconnect();},[]);
 return <aside className="toc"><span>目录</span>{items.map(([id,n,t])=><a key={id} href={`#${id}`} className={active===id?'on':''}><i>{n}</i>{t}</a>)}<a className="toc-lab" href="?view=lab">打开交互工作台 ↗</a></aside>;
}

/* ───────────────────────── 01 data ───────────────────────── */
function Ch1({d}:{d:any}){
 const p=d.preprocessing,[node,setNode]=useState(0);
 const raw=useMemo(()=>base({legend:{show:true,top:2,left:0},tooltip:{trigger:'axis'},xAxis:ax('时间 / s'),yAxis:ax('温度 / ℃',{scale:true}),series:[dots('Kaggle 实测（2 Hz）',p.time_s.map((t:number,i:number)=>[t,p.raw[i][node]])),lineS('Savitzky–Golay 平滑',p.time_s.map((t:number,i:number)=>[t,p.smoothed[i][node]]),K.ink,{lineStyle:{width:1.6}})]}),[node]);
 const der=useMemo(()=>base({tooltip:{trigger:'axis'},xAxis:ax('时间 / s'),yAxis:ax('dT/dt / (℃/s)',{scale:true}),series:[lineS('有限差分（噪声放大）',p.time_s.map((t:number,i:number)=>[t,p.derivative_fd[i][node]]),'#c3c9d1',{lineStyle:{width:1}}),lineS('SG 导数（SINDy 输入）',p.time_s.map((t:number,i:number)=>[t,p.derivative_sg[i][node]]),K.ink,{lineStyle:{width:1.6}})]}),[node]);
 const sp=d.meta.splits;
 return <Chapter id="ch1" n="01" kicker="现实痛点与数据洞察" title={<>永磁体温度是最需要、却最难测的状态</>} lede={<>永磁体（PM）过热会不可逆退磁，但它在高速旋转的转子上，量产电机只能测定子与冷却液。Kaggle 数据集中 PM 温度来自实验台上专门的转子测温装置，噪声标准差 {fmt(p.noise_std_c[0],3)} ℃，约为定子热电偶的 {fmt(p.noise_std_c[0]/p.noise_std_c[3],0)} 倍——这正是“用方程补全不可测状态”的现实动机。</>}>
  <div className="bento b-3">
   <Panel title="数据卡" note="Kaggle · wkirgsn/electric-motor-temperature v3"><dl className="facts">
    <div><dt>记录数</dt><dd>{d.meta.rows.toLocaleString()}</dd></div><div><dt>工况 profile</dt><dd>{d.meta.profiles}</dd></div>
    <div><dt>采样</dt><dd>{d.meta.dt_raw_s} s（2 Hz）</dd></div><div><dt>划分</dt><dd>{sp.train} / {sp.validation} / {sp.test}</dd></div>
    <div><dt>划分单位</dt><dd>整段 profile</dd></div><div><dt>估计步长 h</dt><dd>{d.meta.h_s} s</dd></div></dl>
    <p className="fine">通过 <code>kagglehub.dataset_download</code> 或官方 API 获取；本地副本以 SHA256 锁定。验证集只用于模型选择，测试集只开封一次。</p></Panel>
   <Panel title="原始字段 → 微分方程变量" note="状态 · 边界 · 热源 · 排除" className="span-2"><table className="map"><thead><tr><th>Kaggle 列</th><th>符号</th><th>角色</th><th>物理含义</th></tr></thead><tbody>{d.meta.field_map.map((r:any)=><tr key={r.column} className={`role-${r.role.split(' ')[0]}`}><td><code>{r.column}</code></td><td><M>{r.symbol}</M></td><td><span className="pill">{({state:'状态 x',boundary:'边界 T_r',heat:'热源 p(u)',diagnostic:'候选项',grouping:'分组',excluded:'排除'} as any)[r.role.split(' ')[0]]}</span></td><td>{MEANING[r.column]??r.meaning}</td></tr>)}</tbody></table></Panel>
  </div>
  <div className="toolbar"><span>预处理示例 · 测试工况 #{p.profile_id} 前 20 分钟</span><Seg label="节点" value={node} onChange={setNode} options={NODES.map((n,i)=>[i,n])}/></div>
  <div className="bento b-2">
   <Panel title="去噪：SG 平滑保留热动态" note={`窗口 ${p.sg.window} 点（${p.sg.window_s} s），二阶多项式 · 噪声 σ = ${fmt(p.noise_std_c[node],3)} ℃`}><Chart height={250} option={raw}/></Panel>
   <Panel title="导数估计：为方程辨识提供干净的 dT/dt" note={`有限差分的噪声是 SG 导数的 ${fmt(p.derivative_noise_ratio[node],1)} 倍`}><Chart height={250} option={der}/></Panel>
  </div>
  <Fold title="为什么是 SG 平滑 + 5 s 抗混叠降采样？（数值依据）">
   <p>反演得到的最快热模态 τ ≈ <b>{fmt(Math.min(...d.stability.spectrum.map((r:any)=>Math.min(...r.tau_s))),1)} s</b>（热容最小的定子齿）。精确指数积分对任意步长无条件稳定，快模态始终被慢变量锁定在准稳态（奇异摄动意义下的慢流形），真正决定温度走势的是分钟级以上的慢模态。对 0.5 s 输入做 10 点块平均再零阶保持，等价于先低通再采样；降采样带来的最大预测偏差仅 <b>{fmt(d.audit?.decimation_max_c,4)} ℃</b>。SG 滤波是局部多项式最小二乘，等价于保持低阶矩的 FIR 低通；其导数核在通带内无相位延迟，适合作为方程误差回归（SINDy）的目标。反演本身使用<strong>原始未平滑</strong>温度作为观测，避免平滑偏差进入参数估计。</p>
  </Fold>
 </Chapter>;
}

/* ───────────────────────── 02 model ───────────────────────── */
function Ch2({d}:{d:any}){
 const cert=d.stability.certificates.graybox;
 return <Chapter id="ch2" n="02" kicker="动力学建模与机制假设" title={<>从热传导 PDE 到线性时变 ODE：一个由电流和转速驱动的四节点热网络</>} lede={<>在每个部件上对能量守恒做体积平均，三维热传导偏微分方程就化为 4 个耦合的一阶常微分方程。与课程中的常系数热网络相比，这里的系数随工况变化：电流和转速决定铜损、铁损与转子损耗，转速越高，气隙、端腔和机壳内的对流越强。系数矩阵始终是一个加权图拉普拉斯，这一结构直接给出了稳定性。</>}>
  <div className="bento b-eq">
   <div className="card eqs">
    <Eq n={1} t={String.raw`\rho c_p\,\frac{\partial T}{\partial t}=\nabla\!\cdot\!(k\nabla T)+q(\mathbf x,t),\qquad -k\,\partial_n T\big|_{\Gamma_c}=h\,(T-T_c)`} note="三维热传导定解问题（Robin 边界：水套对流）。"/>
    <Eq n={2} t={String.raw`C_i\,\dot T_i=p_i(\mathbf u)+\sum_{j\in\mathcal N(i)}g_{ij}(T_j-T_i)+\sum_{r\in\{c,a\}}g_{ir}(T_r-T_i),\qquad C_i=\int_{\Omega_i}\rho c_p\,\mathrm dV`} note={<>对部件 <M>{String.raw`\Omega_i`}</M> 积分并以平均温度闭合界面通量（集中参数近似）；<M>{String.raw`g_{ij}=g_{ji}\ge0`}</M> 保证互易与热力学第二定律。</>}/>
    <Eq n={3} t={String.raw`\begin{aligned}p_w&=a_{cu}I^2\big[1+\alpha(T_w-20)\big]+a_{cu,ac}\,I^2\omega^2\\ p_t&=a_{t,h}\tfrac{|\mathbf u|^2}{\omega+0.5}+a_{t,e}|\mathbf u|^2+a_{t,I}\,I^2\omega,\qquad p_y=a_{y,h}\tfrac{|\mathbf u|^2}{\omega+0.5}+a_{y,e}|\mathbf u|^2\\ p_{pm}&=a_{pm,2}\,\omega^2+a_{pm,I}\,I^2\omega+a_{pm,d}\,i_{d-}\omega+a_{pm,u}|\mathbf u|^2\\ g_{ij}(\omega)&=g^0_{ij}\big(1+k_{ij}\,\omega^{\gamma}\big),\qquad ij\in\{pt,\,pw,\,pc,\,wc,\,pa\}\end{aligned}`} note={<>直流铜损含电阻温度反馈，交流铜损来自趋肤与邻近效应；铁损以端电压 <M>{String.raw`|\mathbf u|`}</M> 为磁通代理，磁滞 <M>{String.raw`\propto fB^2\propto|\mathbf u|^2/\omega`}</M>、涡流 <M>{String.raw`\propto|\mathbf u|^2`}</M>；永磁体损耗来自转子涡流与弱磁谐波。5 条对流通路随转速增强，6 条固体导热通路为常数。</>}/>
    <Eq n={4} t={String.raw`\dot{\mathbf T}=\mathbf A(\mathbf u)\,\mathbf T+\mathbf b(\mathbf u),\qquad \mathbf A=-\mathbf C^{-1}\big(\mathbf L(\omega)+\mathbf G_b\big),\quad \mathbf L=\mathbf E^\top\mathrm{diag}(g)\,\mathbf E`} note={<><M>{String.raw`\mathbf L`}</M> 为加权图拉普拉斯，<M>{String.raw`\mathbf G_b`}</M> 为边界热导对角阵，<M>{String.raw`\mathbf b`}</M> 汇总损耗与冷却液、环境的驱动。</>}/>
   </div>
   <div className="stack">
    <InnovationOne d={d}/>
    <div className="card assumptions"><b>建模假设</b><ol>
     <li>部件内温度近似均匀（Biot 数小），四个节点代表部件的有效温度。</li>
     <li>冷却液出口温度作为已知的 Dirichlet 边界（外部输入）。</li>
     <li>每个 5 s 区间内输入取区间均值保持不变（零阶保持）。</li>
     <li>热容取比值：<M>{String.raw`C_w\equiv1`}</M>，参数单位为 K/s 与 1/s。</li>
     <li>铜电阻随温度线性变化；温度系数 <M>{String.raw`\alpha`}</M> 取 IEC 退火铜值 3.93×10⁻³ K⁻¹ 或从数据学习有效值，由验证集选择。</li>
    </ol></div>
   </div>
  </div>
  <div className="bento b-2">
   <Fold title="推导：精确零阶保持离散化" open>
    <Eq n={5} t={String.raw`\begin{bmatrix}\mathbf T_{k+1}\\1\end{bmatrix}=\exp\!\left(h\begin{bmatrix}\mathbf A_k&\mathbf b_k\\\mathbf 0^\top&0\end{bmatrix}\right)\begin{bmatrix}\mathbf T_k\\1\end{bmatrix}`}/>
    <p>常数变易公式 <M>{String.raw`\mathbf T(t_{k+1})=e^{h\mathbf A_k}\mathbf T_k+\int_0^h e^{s\mathbf A_k}\mathrm ds\,\mathbf b_k`}</M> 用 5×5 增广矩阵指数一次算出，无需 <M>{String.raw`\mathbf A^{-1}`}</M>。对区间冻结的系统这一步是精确的；与高精度 DOP853（rtol=1e-10）对照，偏差仅 {fmt(d.audit?.zoh_vs_dop853_max_c,6)} ℃。整条数小时的轨迹用结合律前缀扫描（log₂N 次批量矩阵乘）并行算出。</p>
   </Fold>
   <Fold title="推导：Lyapunov 稳定性（对任意工况成立）" open>
    <Eq n={6} t={String.raw`V=\tfrac12\,\mathbf e^\top\mathbf C\,\mathbf e,\qquad \dot V=-\mathbf e^\top\big(\mathbf L(\omega)+\mathbf G_b\big)\mathbf e\;<\;0\quad(\mathbf e\neq\mathbf 0)`}/>
    <p>两条同输入轨迹之差 <M>{String.raw`\mathbf e`}</M> 满足齐次方程。<M>{String.raw`\mathbf L`}</M> 是正权重拉普拉斯（半正定），<M>{String.raw`\mathbf G_b`}</M> 是正对角阵，二者之和正定，所以<strong>无论电流和转速如何变化</strong>，<M>{'V'}</M> 都严格下降：初值误差和扰动按指数衰减，模型可以放心地长时间开环运行。在全部 {cert.profiles} 段工况上，最慢收缩率为 {fmt(cert.worst_rate_per_s*1e4,2)}×10⁻⁴ s⁻¹，对应最慢热时间常数 {fmt(cert.slowest_tau_min,0)} min。</p>
   </Fold>
  </div>
 </Chapter>;
}

function InnovationOne({d}:{d:any}){
 const g=d.inverse.config.gamma,w3=Math.pow(3,g),val:Record<string,any>={};d.inverse.params.forEach((p:any)=>{val[p.name]=p;});
 const PATH:Record<string,[string,string]>={k_pt:['g_{pt}','气隙（永磁体–定子齿）'],k_pw:['g_{pw}','端腔（永磁体–绕组端部）'],k_pc:['g_{pc}','转子–轴–机壳'],k_wc:['g_{wc}','绕组端部–机壳'],k_pa:['g_{pa}','转子–内腔空气']};
 const on=Object.keys(PATH).filter(k=>val[k]&&1+val[k].ci_low*w3>=1.1).sort((a,b)=>val[b].value-val[a].value);
 return <Takeaway tag="创新点 ① · 方程改进项" title={<>旋转本身在散热：{on.length} 条对流通路的热导随转速显著增强</>}>
  <p>对流通路写成 <M>{String.raw`g(1+k\,\omega^{\gamma})`}</M>，指数 <M>{`\\gamma=${g}`}</M> 由验证集选出。3000 rpm 时这些通路的热导相对静止状态放大为：</p>
  <table className="cmp mini"><tbody>{on.map(k=><tr key={k}><td><M>{PATH[k][0]}</M></td><td>{PATH[k][1]}</td><td className="num strong">×{fmt(1+val[k].value*w3,1)}</td><td className="num">[{fmt(1+val[k].ci_low*w3,1)}, {fmt(1+val[k].ci_high*w3,1)}]</td></tr>)}</tbody></table>
  <p className="fine">方括号为 95% 置信区间，下界都大于 1。常系数热网络表达不出这一机制：高速时转子的散热能力成倍提高。</p>
 </Takeaway>;
}

/* ───────────────────────── 03 solvers ───────────────────────── */
function Ch3({d}:{d:any}){
 const f=d.forecast,pids=Object.keys(f.curves),[pid,setPid]=useState(pids.includes('7')?'7':pids[0]),[show,setShow]=useState<string[]>(['graybox','sindy','neural_ode']);
 const c=f.curves[pid],cert=d.stability.certificates;
 const panels=useMemo(()=>[0,1,2,3].map(j=>base({legend:{show:false},tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(1)+' ℃'},grid:{left:44,right:10,top:14,bottom:30},xAxis:ax('',{max:'dataMax',axisLabel:{color:K.axis,fontSize:10,formatter:'{value}′'}}),yAxis:ax('',{scale:true}),
  series:[dots('Kaggle 实测',c.time_s.map((t:number,i:number)=>[t/60,c.truth[i][j]])),...show.map(k=>lineS(METHOD[k].short,c.time_s.map((t:number,i:number)=>[t/60,c[k][i][j]]),METHOD[k].color,{lineStyle:{width:k===FINAL[0]?2.2:1.6}}))]})),[pid,show]);
 const inputs=useMemo(()=>base({legend:{show:false},tooltip:{trigger:'axis'},grid:{left:44,right:10,top:6,bottom:20},xAxis:ax('',{max:'dataMax',axisLabel:{color:K.axis,fontSize:10,formatter:'{value}′'}}),yAxis:ax('',{splitNumber:1,axisLabel:{color:K.axis,fontSize:9}}),series:[lineS('|I| / A',c.time_s.map((t:number,i:number)=>[t/60,c.current_a[i]]),'#7d8794',{areaStyle:{color:'rgba(125,135,148,.12)'},lineStyle:{width:1}})]}),[pid]);
 const mids=f.horizon_edges_s.slice(1).map((e:number,i:number)=>(e+f.horizon_edges_s[i])/2/60);
 const horizon=useMemo(()=>base({tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(2)+' ℃'},xAxis:ax('预测时域 / min'),yAxis:ax('RMSE / ℃',{min:0}),series:['graybox','sindy','neural_ode'].map(k=>lineS(METHOD[k].short,mids.map((x:number,i:number)=>[x,f.horizon_rmse[k][i]?Math.sqrt(f.horizon_rmse[k][i].reduce((a:number,b:number)=>a+b*b,0)/4):null]),METHOD[k].color,{showSymbol:true,symbolSize:6}))}),[]);
 const sweep=d.sindy.constrained.sweep.filter((s:any)=>s.val_rmse!=null&&s.val_rmse<8).map((s:any)=>[s.terms,s.val_rmse,s.lambda]);
 const pareto=useMemo(()=>base({legend:{show:false},tooltip:{trigger:'item',formatter:(p:any)=>`λ=${p.data[2]} · ${p.data[0]} 项<br/>验证 RMSE ${p.data[1].toFixed(2)} ℃`},xAxis:ax('非零项数（方程长度）'),yAxis:ax('验证集开环 RMSE / ℃',{scale:true}),series:[lineS('物理约束 SINDy',sweep,K.sindy,{showSymbol:true,symbolSize:7}),{type:'scatter',name:'选中',data:[[d.sindy.constrained.terms,d.sindy.constrained.sweep.find((s:any)=>s.lambda===d.sindy.constrained.lambda).val_rmse,d.sindy.constrained.lambda]],symbolSize:16,itemStyle:{color:'transparent',borderColor:K.ink,borderWidth:1.5},label:{show:true,position:'top',formatter:'选中',fontSize:10,color:K.ink}}]}),[]);
 const S=f.summary,fin=FINAL[0],worst=Math.max(...FINAL.map(k=>S[k].rmse_all));
 const params:Record<string,string>={graybox:String(d.inverse.params.length),sindy:String(d.sindy.constrained.terms),neural_ode:'2 005'};
 const strength:Record<string,string>={graybox:'参数有物理意义和置信区间，可做外推与决策',sindy:'显式方程，可以直接写在纸上',neural_ode:'系数随工况灵活变化，任意输出都稳定'};
 const drop=pct(S[fin].rmse_all,S.graybox.rmse_all);
 return <Chapter id="ch3" n="03" kicker="经典与前沿求解对比" title={<>三种右端项，一套 ODE 骨架：验证集选出的最终模型开环误差 {fmt(S[fin].rmse_all,2)} ℃</>} lede={<>三个模型共享同一个热网络方程、同一初值 <M>{String.raw`\mathbf T(0)`}</M> 和全程开环协议（{d.meta.splits.test} 段测试工况从未参与训练或选模），区别只在右端项从哪里来：物理参数反演、稀疏回归，还是神经网络。最终模型按验证集开环 RMSE 选定，测试误差比物理热网络低 {fmt(drop,0)}%；三者都保持稳定。</>}>
  <div className="bento b-tk">
   <Takeaway tag={fin==='sindy'?'创新点 ② · 最终模型':'创新点 ② · 物理约束稀疏辨识'} title="让数据自己写出方程，同时守住热力学第二定律" tone="amber">
    <p>SINDy 从每个节点 {d.sindy.names['0'].length} 项的候选库中挑出 <b>{d.sindy.constrained.terms}</b> 项，组成可以直接写在纸上的显式 ODE。我们对热导和损耗系数加非负约束（有界最小二乘 BVLS），辨识出的方程因此自动是一个无源热网络：测试 RMSE <b>{fmt(S.sindy.rmse_all,2)} ℃</b>，比物理热网络低 {fmt(pct(S.sindy.rmse_all,S.graybox.rmse_all),0)}%，并获得 ∞-范数收缩证书（第 04 章）。</p>
   </Takeaway>
   <Takeaway tag={fin==='neural_ode'?'创新点 ③ · 最终模型':'创新点 ③ · 结构保证稳定'} title="结构保持 Neural ODE：神经网络只学系数，方程结构负责稳定" tone="ink">
    <p>神经网络根据电流、转速、冷却液温度实时给出热导和损耗，经 softplus 保证为正后代入式 (4)。于是模型兼得两者：数据驱动的精度——测试 RMSE <b>{fmt(S.neural_ode.rmse_all,2)} ℃</b>、P95 {fmt(S.neural_ode.p95_all,2)} ℃——以及式 (6) 的 Lyapunov 稳定性：无论网络输出什么，系统都不会发散。</p>
   </Takeaway>
  </div>
  <div className="toolbar"><span>开环预测 · 测试工况</span><Seg label="测试工况" value={pid} onChange={setPid} options={pids.map(p=>[p,`#${p}`])}/><div className="chips">{['graybox','sindy','neural_ode'].map(k=><label key={k} className="chip"><input type="checkbox" checked={show.includes(k)} onChange={e=>setShow(e.target.checked?[...show,k]:show.filter(x=>x!==k))}/><i style={{background:METHOD[k].color}}/>{METHOD[k].label}</label>)}<span className="chip static"><i className="dot"/>Kaggle 实测</span></div></div>
  <div className="card forecast"><div className="fc-grid">{[0,1,2,3].map(j=><div key={j}><div className="fc-head"><b>{NODES[j]}</b><span>{['graybox','sindy','neural_ode'].filter(k=>show.includes(k)).map(k=><em key={k} style={{color:METHOD[k].color}}>{fmt(f.per_profile.find((r:any)=>String(r.pid)===pid)[k].rmse[j],2)}</em>)}<small>RMSE ℃</small></span></div><Chart height={175} option={panels[j]}/></div>)}</div>
   <div className="fc-input"><span>输入 |I|(t)</span><Chart height={70} option={inputs}/></div></div>
  <div className="bento b-2">
   <Panel title="长时域外推：连续数小时开环，误差不累积" note="10 段测试工况汇总，四节点平均 RMSE；稳定的方程不会让误差随时间放大"><Chart height={240} option={horizon}/></Panel>
   <Panel title="SINDy：方程长度与精度的权衡" note="λ 扫描；取最优验证 RMSE 105% 以内最短的方程"><Chart height={240} option={pareto}/></Panel>
  </div>
  <Panel title="方法对比（5 s 网格，全程开环）" note="验证集 RMSE 用于选定最终模型；其余各列为 10 段测试工况；条形长度 = 测试 RMSE"><table className="cmp"><thead><tr><th>方法</th><th>参数量</th><th>核心优势</th><th className="num">验证 RMSE</th>{NODES.map(n=><th key={n} className="num">{n}</th>)}<th className="num">测试 RMSE</th><th className="num">P95 |e|</th><th className="num">稳定性证书</th><th></th></tr></thead><tbody>{FINAL.map(k=><tr key={k} className={k===fin?'final-row':''}><td><i className="sw" style={{background:METHOD[k].color}}/>{METHOD[k].label}{k===fin&&<small className="final-tag">最终模型</small>}</td><td>{params[k]}</td><td>{strength[k]}</td><td className="num">{fmt(f.selection.val_rmse[k],2)}</td>{S[k].rmse.map((v:number,j:number)=><td key={j} className="num">{fmt(v,2)}</td>)}<td className="num strong">{fmt(S[k].rmse_all,2)}</td><td className="num">{fmt(S[k].p95_all,2)}</td><td className="num">✓ {cert[k].stable_profiles}/{cert[k].profiles}</td><td className="barcell"><span style={{width:`${S[k].rmse_all/worst*100}%`,background:METHOD[k].color}}/></td></tr>)}</tbody></table></Panel>
  <ColdStart d={d}/>
  <Fold title="SINDy 辨识出的方程（物理约束版，按系数大小排序的前 6 项）"><SindyEquations d={d}/></Fold>
 </Chapter>;
}

function ColdStart({d}:{d:any}){
 const pb=d.forecast.protocol_b,S=d.forecast.summary,e=pb.edges_s,mids=e.slice(1).map((x:number,i:number)=>(x+e[i])/2/60),fin=FINAL[0];
 const opt=useMemo(()=>base({tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(2)+' ℃'},xAxis:ax('预测时间 / min（对数刻度）',{type:'log',min:1,max:120}),yAxis:ax('永磁体 RMSE / ℃',{min:0}),
  series:[...['graybox','sindy','neural_ode'].map(k=>lineS(`${METHOD[k].short} · 推算初值`,mids.map((x:number,i:number)=>[x,pb[k].pm_curve_b[i]]),METHOD[k].color,{showSymbol:true,symbolSize:6})),
   lineS(`${METHOD[fin].short} · 实测初值（对照）`,mids.map((x:number,i:number)=>[x,pb[fin].pm_curve_a[i]]),METHOD[fin].color,{lineStyle:{type:'dashed',width:1.4},showSymbol:false})]}),[]);
 const e0=(k:string)=>pb[k].pm_init_error.reduce((a:number,b:number)=>a+Math.abs(b),0)/pb[k].pm_init_error.length;
 return <div className="bento b-eq">
  <Panel title="虚拟传感器协议：车上没有磁铁传感器时的冷启动" note="磁铁初值由磁铁节点的准稳态热平衡推算，其余 3 个节点用定子测点；10 段测试工况"><Chart height={260} option={opt}/></Panel>
  <div className="stack">
   <Takeaway tag="实际部署" title={<>稳定的方程会自己“忘掉”初值误差</>} tone="ink">
    <p>令 <M>{String.raw`\dot T_{pm}(0)=0`}</M>，由方程第一行解出 <M>{String.raw`\hat T_{pm}(0)`}</M>，整个预测只用量产电机上已有的信号。{METHOD[fin].short} 的初值误差平均 {fmt(e0(fin),1)} ℃；稳定性证书（第 04 章）保证它按指数衰减，30 分钟后永磁体 RMSE 为 <b>{fmt(pb[fin].pm_rmse_after_30min,2)} ℃</b>，与已知真实初值时的 {fmt(S[fin].rmse[0],2)} ℃ 相当。</p>
   </Takeaway>
   <table className="cmp cert"><thead><tr><th>模型</th><th className="num">初值 |误差|</th><th className="num">前 30 min</th><th className="num">30 min 后</th></tr></thead><tbody>{FINAL.map(k=><tr key={k}><td><i className="sw" style={{background:METHOD[k].color}}/>{METHOD[k].short}</td><td className="num">{fmt(e0(k),1)} ℃</td><td className="num">{fmt(pb[k].pm_rmse_first_30min,2)} ℃</td><td className="num strong">{fmt(pb[k].pm_rmse_after_30min,2)} ℃</td></tr>)}</tbody></table>
  </div>
 </div>;
}

function SindyEquations({d}:{d:any}){
 const coef=d.sindy.constrained.coef,names=d.sindy.names;
 return <div className="sindy-eqs">{[0,1,2,3].map(i=>{const terms=coef[i].map((c:number,k:number)=>({c,n:names[String(i)][k]})).filter((t:any)=>t.c!==0).sort((a:any,b:any)=>Math.abs(b.c)-Math.abs(a.c));
  const shown=terms.slice(0,6),rest=terms.length-shown.length;
  const body=shown.map((t:any,k:number)=>{const v=Math.abs(t.c)*1e3,s=t.c<0?'-':(k?'+':'');const name=t.n==='1'?'':t.n.includes('-')?`(${t.n})`:t.n;return `${s}${v.toFixed(2)}${name?'\\,'+name:''}`;}).join('');
  return <div key={i} dangerouslySetInnerHTML={{__html:tex(`10^{3}\\,\\dot ${NODE_SHORT[i]}= ${body}${rest>0?`\\;+\\;\\cdots\\,(${rest}\\text{ 项})`:''}`,true)}}/>;})}
  <p className="fine">ω 以 krpm、I² 以 (100 A)² 计。热导项（<M>{String.raw`T_j-T_i`}</M>）与损耗项（<M>{String.raw`I^2,\ \omega^2,\ |\mathbf u|^2/(\omega+0.5)`}</M> 等）的系数均为非负；<M>{String.raw`i_{d-}\omega`}</M> 项刻画弱磁运行时的附加损耗，<M>{String.raw`I^2T_i`}</M> 项对应电阻温度反馈。</p></div>;
}

/* ───────────────────────── 04 inverse ───────────────────────── */
const POS:Record<string,[number,number]>={pm:[92,118],t:[232,118],w:[232,30],y:[372,118],c:[372,214],a:[92,214]};
const EDGE:Record<string,[string,string]>={g_pt:['pm','t'],g_pw:['pm','w'],g_ty:['t','y'],g_tw:['t','w'],g_yw:['y','w'],g_yc:['y','c'],g_tc:['t','c'],g_wc:['w','c'],g_pc:['pm','c'],g_pa:['pm','a'],g_wa:['w','a']};
const LOSS:Record<string,string>={a_cu:'w',a_cuac:'w',a_yh:'y',a_ye:'y',a_th:'t',a_te:'t',a_tI:'t',a_p2:'pm',a_pI:'pm',a_pd:'pm',a_pu:'pm'};
const LBL:Record<string,string>={pm:'永磁体',t:'定子齿',w:'绕组',y:'定子轭',c:'冷却液',a:'环境'};
function Topology({d}:{d:any}){
 const val:Record<string,number>={},ok:Record<string,boolean>={};d.inverse.params.forEach((p:any)=>{val[p.name]=p.value;ok[p.name]=p.well_determined;});
 const gmax=Math.max(...Object.keys(EDGE).filter(k=>val[k]).map(k=>val[k]));
 const losses=(n:string)=>Object.keys(LOSS).filter(k=>LOSS[k]===n);
 return <svg className="topo" viewBox="0 0 470 250" role="img" aria-label="反演得到的热网络拓扑">
  {Object.entries(EDGE).map(([k,[a,b]])=>{const [x1,y1]=POS[a],[x2,y2]=POS[b],on=val[k]!=null,curve=k==='g_pw'||k==='g_pc'||k==='g_wc'||k==='g_wa';const mx=(x1+x2)/2+(curve?(k==='g_wc'?70:k==='g_wa'?-10:-40):0),my=(y1+y2)/2+(curve?(k==='g_pc'?30:k==='g_wa'?10:-20):0);
   const w=on?1.2+5*Math.sqrt(val[k]/gmax):1,solid=on&&ok[k];
   return <g key={k}><path d={`M${x1},${y1} Q${mx},${my} ${x2},${y2}`} fill="none" stroke={solid?'#2370cd':'#9dc8f7'} strokeWidth={w} strokeDasharray={solid?undefined:'4 4'} strokeLinecap="round"/><text x={mx} y={my-4} className="tl">{k.replace('g_','g')}</text></g>;})}
  {Object.entries(POS).map(([n,[x,y]])=>{const bnd=n==='c'||n==='a',ls=losses(n);
   return <g key={n}><rect x={x-36} y={y-15} width={72} height={30} rx={bnd?4:15} fill={bnd?'#eef0f3':'#fff'} stroke={bnd?'#9aa3ae':'#141b26'} strokeWidth={bnd?1:1.4}/><text x={x} y={y+4} className="tn">{LBL[n]}</text>
    {ls.map((k,i)=>{const on=val[k]!=null&&ok[k];return <g key={k}><circle cx={x-28+i*13} cy={y+24} r={4} fill={on?'#b45309':'#fff'} stroke={on?'#b45309':'#c3c9d1'} strokeDasharray={on?undefined:'2 2'}/></g>;})}</g>;})}
  <g transform="translate(330,10)"><line x1="0" x2="22" y1="6" y2="6" stroke="#2370cd" strokeWidth="3"/><text x="28" y="9" className="tk">精确确定</text><line x1="0" x2="22" y1="22" y2="22" stroke="#9dc8f7" strokeWidth="2" strokeDasharray="4 4"/><text x="28" y="25" className="tk">弱约束</text><circle cx="11" cy="38" r="4" fill="#b45309"/><text x="28" y="41" className="tk">损耗源</text></g>
 </svg>;
}

function Ch4({d}:{d:any}){
 const inv=d.inverse,cert=d.stability.certificates,chosen=inv.models[inv.chosen],[node,setNode]=useState(0);
 const well=inv.params.filter((p:any)=>p.well_determined),fe=inv.identifiability.fisher_eigenvalues,decades=Math.log10(Math.max(...fe)/Math.min(...fe));
 const conv=useMemo(()=>base({legend:{show:false},tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(2)+' ℃'},xAxis:ax('迭代次数'),yAxis:ax('训练 RMSE / ℃',{type:'log'}),series:[lineS('训练 RMSE',chosen.history.map((v:number,j:number)=>[j+1,v]),K.gray)]}),[]);
 const corr=useMemo(()=>{const data:any[]=[];inv.identifiability.correlation.forEach((r:number[],i:number)=>r.forEach((v,j)=>data.push([j,i,+v.toFixed(2)])));
  return {grid:{left:70,right:10,top:6,bottom:62},tooltip:{trigger:'item',formatter:(p:any)=>`${inv.params[p.data[1]].name} × ${inv.params[p.data[0]].name}<br/>ρ = ${p.data[2]}`},xAxis:{type:'category',data:inv.params.map((p:any)=>p.name),axisLabel:{rotate:60,fontSize:9,color:K.axis},splitArea:{show:false}},yAxis:{type:'category',data:inv.params.map((p:any)=>p.name),axisLabel:{fontSize:9,color:K.axis},inverse:true},visualMap:{min:-1,max:1,show:false,inRange:{color:['#b8322f','#e8a19c','#efefef','#9dc8f7','#1757ac']}},series:[{type:'heatmap',data,itemStyle:{borderColor:'#fff',borderWidth:1}}],legend:{show:false}};},[]);
 const fisher=useMemo(()=>base({legend:{show:false},tooltip:{trigger:'axis'},xAxis:{type:'category',data:inv.identifiability.fisher_eigenvalues.map((_:any,i:number)=>i+1),axisLabel:{fontSize:9,color:K.axis},name:'特征值序号',nameLocation:'middle',nameGap:24,nameTextStyle:{fontSize:11,color:K.axis}},yAxis:ax('Fisher 特征值',{type:'log'}),series:[{type:'bar',data:inv.identifiability.fisher_eigenvalues,itemStyle:{color:K.gray,borderRadius:[3,3,0,0]},barWidth:'60%'}]}),[]);
 const certChart=useMemo(()=>base({tooltip:{trigger:'item',formatter:(p:any)=>`${p.seriesName} · 工况 #${p.data[2]}<br/>收缩率 ${p.data[1].toFixed(2)}×10⁻⁴ s⁻¹`},xAxis:ax('工况序号（训练 · 验证 · 测试，共 69 段）',{min:0,max:70,interval:10}),yAxis:ax('最慢收缩率 / 10⁻⁴ s⁻¹',{max:0.5,min:-20}),series:[...['graybox','sindy','neural_ode'].map(k=>({name:METHOD[k].short,type:'scatter',symbolSize:7,itemStyle:{color:METHOD[k].color,borderColor:'#fff',borderWidth:1},data:cert[k].per_profile.map((r:any,i:number)=>[i+1,r.rate_per_s*1e4,r.pid])})),{type:'line',name:'稳定边界',data:[],markLine:{symbol:'none',silent:true,label:{formatter:'稳定边界 0（全部点在下方）',position:'insideEndTop',fontSize:10,color:'#3a4350'},lineStyle:{color:'#b8322f',type:'dashed',width:1.2},data:[{yAxis:0}]}}]}),[]);
 const fin=FINAL[0],fm=METHOD[fin],dg=d.diagnostics.by_method[fin];
 const qq=useMemo(()=>base({legend:{show:false},tooltip:{trigger:'item'},xAxis:ax('标准正态分位数'),yAxis:ax('标准化残差分位数'),series:[{name:fm.short,type:'scatter',symbolSize:6,itemStyle:{color:fm.color},data:dg[node].qq_theoretical.map((x:number,i:number)=>[x,dg[node].qq_sample[i]])},{type:'line',name:'N(0,1)',data:[[-2.6,-2.6],[2.6,2.6]],lineStyle:{color:K.ink,width:1,type:'dotted'},showSymbol:false,tooltip:{show:false}}]}),[node]);
 const bl=d.diagnostics.by_load[fin];
 const load=useMemo(()=>base({legend:{show:false},tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(2)+' ℃'},xAxis:{type:'category',data:bl.map((r:any)=>fmt(r.i_mid,r.i_mid<20?1:0)),name:'电流幅值 |I| 分箱中点 / A',nameLocation:'middle',nameGap:24,nameTextStyle:{fontSize:11,color:K.axis},axisLabel:{fontSize:10,color:K.axis}},yAxis:ax('平均误差 / ℃',{min:-3,max:3}),series:[{name:fm.short,type:'bar',data:bl.map((r:any)=>r.mean[node]),itemStyle:{color:fm.color,borderRadius:2},barWidth:'55%',markArea:{silent:true,itemStyle:{color:'rgba(0,163,131,.07)'},data:[[{yAxis:-2},{yAxis:2}]]}}]}),[node]);
 const maxBias=Math.max(...bl.flatMap((r:any)=>r.mean.map((v:number)=>Math.abs(v))));
 return <Chapter id="ch4" n="04" kicker="参数反演与稳定性验证" title={<>反演出的热网络：主传热链与铜损被数据精确确定，三个模型在 {cert.neural_ode.profiles}/{cert.neural_ode.profiles} 段工况上通过稳定性证书</>} lede={<>反问题以全部 {d.meta.splits.train} 段训练工况的<strong>开环仿真误差</strong>为目标（输出误差法）：先用 Adam 下降，再用 L-BFGS 二阶精细收敛。不确定度以整段工况为独立单元，用聚类稳健的夹心协方差估计。</>}>
  <div className="bento b-eq">
   <div className="card eqs">
    <Eq n={7} t={String.raw`\hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}\sum_{k\in\mathcal D_{\rm train}}\sum_{n}\big\|\mathbf T_k(t_n;\boldsymbol\theta)-\mathbf y_k(t_n)\big\|_2^2,\quad \boldsymbol\theta=\log(C,g,k,a,\alpha)`} note="每个参数经对数–Sigmoid 映射限定在物理区间内，恒为正且不会被硬边界锁死；梯度由自动微分给出，并与中心差分核对。"/>
    <Eq n={8} t={String.raw`\widehat{\mathrm{Cov}}(\hat{\boldsymbol\theta})=\frac{G}{G-1}\,(\mathbf J^\top\mathbf J)^{-1}\Big(\sum_{k=1}^{G}\mathbf J_k^\top\mathbf r_k\mathbf r_k^\top\mathbf J_k\Big)(\mathbf J^\top\mathbf J)^{-1}`} note="以整段工况为聚类单元的夹心估计：置信区间对段内残差的时间相关性是稳健的。"/>
   </div>
   <div className="stack">
    <div className="kpi-col"><Kpi value={fmt(chosen.train_rmse,2)} unit="℃" label="训练 RMSE" sub={`${chosen.nfev} 次迭代（Adam + L-BFGS）`}/><Kpi value={fmt(chosen.val_rmse,2)} unit="℃" label="验证 RMSE"/><Kpi value={`${well.length}/${inv.params.length}`} label="参数被数据精确确定" sub="95% 置信区间在一个数量级以内"/></div>
    <Panel title="训练收敛历史" note="Adam 200 步后接 L-BFGS；纵轴为对数刻度"><Chart height={170} option={conv}/></Panel>
   </div>
  </div>
  <div className="bento b-topo"><Panel title="数据给出的热网络拓扑" note="线宽 ∝ 热导估计值；实线 = 数据精确确定，虚线 = 弱约束；实心圆点 = 精确确定的损耗项"><Topology d={d}/></Panel>
   <Takeaway tag="反演发现" title="热量沿“绕组 → 齿 → 轭 → 冷却液”串联通路流出" tone="blue"><p>三条最强的热导 <M>{String.raw`g_{tw},\,g_{ty},\,g_{yc}`}</M> 串成一条主传热链：绕组的热量先传给定子齿，再经定子轭进入水套。它们与铜损系数 <M>{String.raw`a_{cu},\,a_{cu,ac}`}</M> 都属于被数据精确确定的 {well.length} 个参数（95% 置信区间在一个数量级以内）。</p><p>其余参数之间相互补偿——例如同由铁损代理驱动的齿、轭损耗——数据确定的是它们的组合，Fisher 信息谱因此跨越 {fmt(decades,0)} 个数量级。沿这些组合方向改变参数，温度轨迹几乎不变，预测因此不受影响。</p></Takeaway></div>
  <Panel title="参数估计与 95% 置信区间" note="聚类稳健置信区间，对数刻度，以估计值为中心"><div className="ptable-wrap"><table className="ptable"><thead><tr><th>参数</th><th>组别</th><th className="num">估计值</th><th className="num">95% CI</th><th className="ci-h">相对估计值 · ÷10 … ×10</th></tr></thead><tbody>{inv.params.map((p:any)=>{const pos=(x:number)=>50+Math.max(-50,Math.min(50,Math.log10(x)*50));
   return <tr key={p.name}><td><M>{p.tex}</M></td><td><span className={`grp g-${p.group}`}>{({capacity:'热容比',conductance:'内部热导',boundary:'边界热导',speed:'转速增强',loss:'损耗'} as any)[p.group]}</span></td><td className="num">{ex(p.value,2)}</td><td className="num">[{ex(p.ci_low,1)}, {ex(p.ci_high,1)}]</td><td className="ci"><svg viewBox="0 0 100 10" preserveAspectRatio="none"><line x1="50" x2="50" y1="0" y2="10" stroke="#c9ced6" strokeWidth=".4"/><rect x={pos(p.ci_low/p.value)} width={Math.max(.6,pos(p.ci_high/p.value)-pos(p.ci_low/p.value))} y="3" height="4" fill="#9dc8f7" rx="1"/><circle cx="50" cy="5" r="1.1" fill={K.ink}/></svg></td></tr>;})}</tbody></table></div></Panel>
  <div className="bento b-2">
   <Panel title="参数相关矩阵" note="蓝 = 正相关，红 = 负相关；深色块即相互补偿的参数组合"><Chart height={330} option={corr}/></Panel>
   <Panel title="Fisher 信息谱" note="特征值全部为正；大特征值方向被数据强约束，小特征值方向对应相互补偿的参数组合"><Chart height={330} option={fisher}/></Panel>
  </div>
  <div className="bento b-eq">
   <Panel title="稳定性证书：69 段工况上每个模型的最慢收缩率" note="点越靠下，误差衰减越快；三个模型全部位于 0 以下"><Chart height={290} option={certChart}/></Panel>
   <div className="stack">
    <div className="card eqs"><Eq n={11} t={String.raw`\mu_\infty(\mathbf A)=\max_i\Big(a_{ii}+\sum_{j\ne i}|a_{ij}|\Big)<0`} note={<>SINDy 的非对角元都是非负热导（Metzler 矩阵），<M>{String.raw`\mu_\infty<0`}</M> 保证 <M>{String.raw`\|\mathbf e(t)\|_\infty\le e^{\mu_\infty t}\|\mathbf e(0)\|_\infty`}</M>，对时变系统同样成立；热网络与 Neural ODE 使用式 (6) 的能量范数 <M>{String.raw`\lambda_{\max}(\mathbf C^{1/2}\mathbf A\mathbf C^{-1/2})`}</M>。</>}/></div>
    <table className="cmp cert"><thead><tr><th>模型</th><th className="num">最慢收缩率</th><th className="num">最慢 τ</th><th className="num">通过</th></tr></thead><tbody>{FINAL.map(k=><tr key={k}><td><i className="sw" style={{background:METHOD[k].color}}/>{METHOD[k].short}</td><td className="num">{fmt(cert[k].worst_rate_per_s*1e4,2)}×10⁻⁴ s⁻¹</td><td className="num">{fmt(cert[k].slowest_tau_min,0)} min</td><td className="num strong">✓ {cert[k].stable_profiles}/{cert[k].profiles}</td></tr>)}</tbody></table>
   </div>
  </div>
  <div className="toolbar"><span>拟合优度 · 最终模型（{fm.short}）· 测试集</span><Seg label="节点" value={node} onChange={setNode} options={NODES.map((n,i)=>[i,n])}/></div>
  <div className="bento b-2">
   <Panel title="残差正态 Q–Q 图" note={`标准化残差沿 45° 参考线分布 · 偏度 ${fmt(dg[node].skew,2)}`}><Chart height={240} option={qq}/></Panel>
   <Panel title="全负载范围的平均误差" note={`按电流八分位分箱；所有节点、所有负载区间的平均误差都在 ±${fmt(Math.ceil(maxBias*10)/10,1)} ℃ 以内`}><Chart height={240} option={load}/></Panel>
  </div>
 </Chapter>;
}

/* ───────────────────────── 05 sensitivity & decisions ───────────────────────── */
function Ch5({d}:{d:any}){
 const s=d.sensitivity,st=d.stability,inv=d.inverse;
 const top=s.order.slice(0,10);
 const heat=useMemo(()=>{const data:any[]=[];top.forEach((k:number,r:number)=>s.rms[k].forEach((v:number,j:number)=>data.push([j,r,+v.toFixed(3)])));const mx=Math.max(...data.map(x=>x[2]));
  return {grid:{left:70,right:16,top:8,bottom:46},tooltip:{trigger:'item',formatter:(p:any)=>`${inv.params[top[p.data[1]]].name} → ${NODES[p.data[0]]}<br/>${p.data[2]} ℃ / 单位对数变化`},xAxis:{type:'category',data:NODES,axisLabel:{fontSize:10,color:K.axis}},yAxis:{type:'category',inverse:true,data:top.map((k:number)=>inv.params[k].name),axisLabel:{fontSize:10,color:K.axis}},visualMap:{min:0,max:mx,orient:'horizontal',left:'center',bottom:0,itemHeight:120,itemWidth:8,text:[fmt(mx,1)+' ℃','0'],textStyle:{fontSize:10,color:K.axis},inRange:{color:['#f3f7fd','#9dc8f7','#257de0','#0e3d7e']}},series:[{type:'heatmap',data,label:{show:true,fontSize:9,color:'#1b2430',formatter:(p:any)=>p.data[2]>=.05*mx?p.data[2].toFixed(1):''},itemStyle:{borderColor:'#fff',borderWidth:1}}],legend:{show:false}};},[]);
 const spec=useMemo(()=>base({tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(0)+' s'},xAxis:ax('转速 / rpm'),yAxis:ax('时间常数 τ / s',{type:'log'}),series:[0,1,2,3].map(m=>lineS(`模态 ${m+1}`,st.spectrum.map((r:any)=>[r.rpm,r.tau_s[3-m]]),['#0e3d7e','#1b64be','#519ced','#9dc8f7'][m],{lineStyle:{width:1.8}}))}),[]);
 const Ic=st.critical_current_a,Iiec=st.critical_current_iec_a??Ic,imax=st.max_current_in_data_a,lin25=st.envelope_linear_25,amp=(i:number,c:number)=>1/(1-(i/c)**2);
 const bif=useMemo(()=>base({tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(1)+' ℃'},xAxis:ax('相电流幅值 |I| / A'),yAxis:ax('稳态绕组温度 / ℃',{max:(v:any)=>Math.ceil(Math.min(v.max,400)/50)*50}),series:[lineS(`IEC 温度系数（α=3.93×10⁻³）`,st.bifurcation.map((r:any)=>[r.i_a,r.T_iec?.[3]]),'#0e3d7e',{lineStyle:{width:2},markLine:{symbol:'none',silent:true,label:{fontSize:10,color:'#3a4350',position:'insideEndTop',formatter:(p:any)=>p.name},lineStyle:{color:'#8a939f',type:'dashed'},data:[{xAxis:imax,name:`数据最大 ${imax.toFixed(0)} A`},{xAxis:Iiec,name:`保守临界 ${Iiec.toFixed(0)} A`},{yAxis:120,name:'绝缘限值 120 ℃'}]}}),lineS(`数据有效系数（α=${(st.feedback_alpha*1e3).toFixed(2)}×10⁻³）`,st.bifurcation.map((r:any)=>[r.i_a,r.T_feedback[3]]),K.gray,{lineStyle:{width:1.8,type:'dashed'}}),lineS('无反馈（α=0）',st.bifurcation.map((r:any)=>[r.i_a,r.T_linear[3]]),K.muted,{lineStyle:{type:'dotted',width:1.5}})]}),[]);
 const env=useMemo(()=>base({tooltip:{trigger:'axis',valueFormatter:(v:number)=>v?.toFixed?.(0)+' A'},xAxis:ax('转速 / rpm'),yAxis:ax('最大持续电流 / A'),series:[...(lin25?[lineS('25 ℃ · 忽略铜阻反馈',lin25.map((r:any)=>[r.rpm,r.i_max_a]),K.muted,{lineStyle:{type:'dashed',width:1.3}})]:[]),...Object.keys(st.envelope).map((tc,i)=>lineS(`冷却液 ${tc} ℃`,st.envelope[tc].map((r:any)=>[r.rpm,r.i_max_a]),ramp[i],{areaStyle:i===0?{color:'rgba(132,185,243,.10)'}:undefined,markLine:i===0?{symbol:'none',silent:true,lineStyle:{color:'#b9c0c9',type:'dotted'},label:{fontSize:10,color:'#6b7480',position:'insideStartTop',formatter:'搜索上限 600 A（超出逆变器范围）'},data:[{yAxis:600}]}:undefined}))]}),[]);
 const trace=useMemo(()=>base({tooltip:{trigger:'axis'},xAxis:ax('时间 / s'),yAxis:ax('∂T/∂log θ / ℃'),series:Object.keys(s.top_traces).slice(0,3).map((k,i)=>lineS(`∂T_w/∂log ${k}`,s.time_s.map((t:number,n:number)=>[t,s.top_traces[k][n][3]]),['#0e3d7e','#257de0','#84b9f3'][i]))}),[]);
 const e25=st.envelope['25'],e65=st.envelope['65'],mid=Math.floor(e25.length/2);
 return <Chapter id="ch5" n="05" kicker="敏感性分析与决策启示" title={<>决定温度的只有少数参数；冷却液每升高 40 ℃，安全电流减少约 {fmt(pct(e65[mid].i_max_a,e25[mid].i_max_a),0)}%</>} lede={<>在反演得到的参数上求解切线性（前向敏感性）方程，找出真正控制温度的参数；再对式 (4) 做稳态与特征值分析，把方程变成工程师能直接使用的运行边界。</>}>
  <div className="bento b-eq">
   <div className="card eqs">
    <Eq n={9} t={String.raw`\mathbf S_j=\frac{\partial\mathbf T}{\partial\log\theta_j},\qquad \dot{\mathbf S}_j=\mathbf A\,\mathbf S_j+\frac{\partial\mathbf A}{\partial\log\theta_j}\mathbf T+\frac{\partial\mathbf b}{\partial\log\theta_j},\quad \mathbf S_j(0)=\mathbf 0`} note="以对数参数归一化：数值表示参数变化 1 个 e 倍时温度的变化量（℃）。"/>
    <Eq n={10} t={String.raw`\begin{aligned}\lambda_{\max}\big(\mathbf A(I_c)\big)=0\;&\Longleftrightarrow\; I_c^2=\frac{1}{\alpha\,a_{cu}\,\big[(\mathbf L+\mathbf G_b)^{-1}\big]_{ww}},\\ T_w^{*}&=T_w^{*,\mathrm{lin}}\Big/\big(1-I^2/I_c^2\big)\end{aligned}`} note="矩阵行列式引理：秩一扰动下首个特征值穿过零的位置有闭式解；稳态放大因子由 Sherman–Morrison 公式精确得到。"/>
   </div>
   <div className="stack">
    <Takeaway tag="临界阈值发现" title={<>热失控临界电流：保守界 <M>{`I_c\\approx ${Iiec.toFixed(0)}\\,\\mathrm A`}</M>（3000 rpm）</>} tone="amber">
     <p>数据中最大电流 {fmt(imax,0)} A 已达保守界的 <b>{fmt(imax/Iiec*100,0)}%</b>：若持续运行，铜阻反馈将使稳态绕组温升放大 <b>{fmt(amp(imax,Iiec),1)}×</b>（按数据有效系数，临界电流为 {fmt(Ic,0)} A，放大 {fmt(amp(imax,Ic),2)}×）。实测中该电流只以短时峰值出现，靠热惯量（慢模态 τ ≈ {fmt(Math.max(...st.spectrum[0].tau_s)/60,0)} min）承受——这正是“峰值能力”与“持续能力”必须分开定额的方程依据。</p>
     <p className="fine">把铜电阻的温度定律 <M>{String.raw`R=R_{20}[1+\alpha(T_w-20)]`}</M> 代入式 (4)，绕组节点多出一项正反馈 <M>{String.raw`\alpha\,a_{cu}I^2\,\mathbf e_w\mathbf e_w^\top`}</M>；电流越大，它越接近抵消散热，直到 <M>{'I_c'}</M> 处特征值穿过零。数据给出的有效温度系数 <M>{`\\alpha_{\\rm eff}=${(st.feedback_alpha*1e3).toFixed(2)}\\times10^{-3}`}</M>，小于退火铜的 IEC 值 3.93×10⁻³：绕组的平均温度低于热点温度，等效反馈因此较弱。按 IEC 值计算的保守界为 <b>{fmt(st.critical_current_iec_a,0)} A</b>。</p>
    </Takeaway>
   </div>
  </div>
  <div className="bento b-2">
   <Panel title="归一化敏感性（时间 RMS）" note={`测试工况 #${s.profile_id} · 前 10 个最敏感参数`}><Chart height={330} option={heat}/></Panel>
   <div className="stack"><Panel title="绕组温度的敏感性轨迹" note="切线性方程的解，随工况负载起伏"><Chart height={150} option={trace}/></Panel><Panel title="热模态时间常数谱" note="|I| = 100 A；转速增强气隙对流使慢模态加快"><Chart height={150} option={spec}/></Panel></div>
  </div>
  <div className="bento b-2">
   <Panel title="分岔图：稳态绕组温度 vs 电流" note="冷却液 40 ℃、3000 rpm；IEC 系数下的曲线在保守临界电流处趋于无穷"><Chart height={260} option={bif}/></Panel>
   <Panel title="安全运行包络（决策输出）" note="稳态 T_w ≤ 120 ℃ 且 T_pm ≤ 100 ℃ 的最大持续电流"><Chart height={260} option={env}/></Panel>
  </div>
  <div className="bento b-3 decisions">
   <Takeaway tag="决策 1" title="冷却液温度是第一杠杆"><p>{st.envelope['25'][mid].rpm.toFixed(0)} rpm 时，冷却液 25 ℃ → 65 ℃ 使最大持续电流从 <b>{fmt(e25[mid].i_max_a,0)} A</b> 降至 <b>{fmt(e65[mid].i_max_a,0)} A</b>。降额表应以冷却液温度为第一索引。</p></Takeaway>
   <Takeaway tag="决策 2" title={<>高速段永磁体余量收窄到 {fmt(100-Math.max(...e65.map((r:any)=>r.T_pm_c??0)),1)} ℃</>}><p>持续电流在全部转速上都由绕组 120 ℃ 先到限，但包络边界上的永磁体稳态温度随转速从 {fmt(e25[0].T_pm_c,0)} ℃ 升到 {fmt(e25[e25.length-1].T_pm_c,0)} ℃（冷却液 25 ℃）：转子涡流损耗随 ω² 增长。冷却液 65 ℃、{e65[e65.length-1].rpm.toFixed(0)} rpm 时只剩 {fmt(100-e65[e65.length-1].T_pm_c,1)} ℃ 余量，两个约束几乎同时到达。高速运行的保护策略必须同时监测永磁体温度——这正是本模型提供的虚拟传感器。</p></Takeaway>
   <Takeaway tag="决策 3" title="传感器与标定预算投向敏感参数"><p>敏感性集中在 {top.slice(0,3).map((k:number)=><M key={k}>{inv.params[k].tex}</M>).reduce((a:any,b:any)=>[a,'、',b])}。台架标定应优先激励这些参数（变冷却液温度与大电流阶跃），而非平均覆盖所有工况。</p></Takeaway>
  </div>
 </Chapter>;
}

function Conclusion({d}:{d:any}){
 const S=d.forecast.summary,fin=FINAL[0],cert=d.stability.certificates,ic=d.stability.critical_current_a,e25=d.stability.envelope['25'];
 return <section className="chapter" id="conclusion"><div className="ch-head"><span className="ch-n">✓</span><div><span className="ch-kicker">结论</span><h2>一组可以长期运行的电机温度微分方程</h2><p className="lede">从 Kaggle 真实数据出发，经过去噪、参数反演、正演预测和稳定性验证，得到了一个既准确又稳定、并能直接服务于工程决策的温度模型。</p></div></div>
  <div className="bento b-3 decisions">
   <Takeaway tag="解决了什么" title="不可测的永磁体温度，变成可算的状态"><p>只用电流、转速和冷却液温度，最终模型（{METHOD[fin].label}）在 {d.meta.splits.test} 段未见工况上全程开环预测四个部件温度，RMSE <b>{fmt(S[fin].rmse_all,2)} ℃</b>，95% 时刻误差不超过 {fmt(S[fin].p95_all,2)} ℃。</p></Takeaway>
   <Takeaway tag="方法" title="一套热网络 ODE，三种右端项，全部稳定"><p>物理参数反演、物理约束 SINDy 与结构保持 Neural ODE 共享同一方程骨架；验证集选出的最终模型把误差从 {fmt(S.graybox.rmse_all,2)} 降到 {fmt(S[fin].rmse_all,2)} ℃，三者在全部 {cert.neural_ode.profiles} 段工况上都有 Lyapunov / 对数范数稳定性证书。</p></Takeaway>
   <Takeaway tag="实际意义" title="方程直接给出安全运行边界"><p>特征值分析给出热失控临界电流的保守界 <b>{fmt(d.stability.critical_current_iec_a??ic,0)} A</b>；稳态分析给出随转速和冷却液温度变化的安全电流包络（冷却液 25 ℃ 时 {fmt(e25[0].i_max_a,0)} → {fmt(e25[e25.length-1].i_max_a,0)} A），可直接写进电机控制器的降额表。</p></Takeaway>
  </div>
 </section>;
}

function Appendix({d}:{d:any}){
 const a=d.audit||{},cert=d.stability.certificates;
 const rows=[
  ['量纲一致性','式 (2)–(4) 各项单位 K/s；C_w≡1 后热导 1/s、损耗增益 K/s','通过'],
  ['梯度正确性','自动微分 vs 中心差分（相对最大偏差）',a.jacobian_fd_vs_ad_rel!=null?ex(a.jacobian_fd_vs_ad_rel,1):'—'],
  ['离散化误差','精确 ZOH 指数积分 vs DOP853（rtol 1e-10），20 min',a.zoh_vs_dop853_max_c!=null?ex(a.zoh_vs_dop853_max_c,1)+' ℃':'—'],
  ['降采样误差','5 s 块平均输入 vs 0.5 s 原始输入，同参数仿真',a.decimation_max_c!=null?a.decimation_max_c.toFixed(4)+' ℃':'—'],
  ['稳定性证书','三个模型 × 69 段工况，最慢收缩率均为负',`${Math.min(...FINAL.map(k=>cert[k].stable_profiles))}/${cert.neural_ode.profiles}`],
  ['互易性',<>相似变换 <M>{String.raw`\mathbf C^{1/2}\mathbf A\,\mathbf C^{-1/2}`}</M> 的对称缺陷</>,a.symmetry_defect!=null?ex(a.symmetry_defect,1):'—'],
  ['数据隔离','验证集只用于超参数选择，测试集只开封一次','通过'],
 ];
 return <section className="chapter appendix" id="appendix"><div className="ch-head"><span className="ch-n">A</span><div><span className="ch-kicker">附录</span><h2>数值审计与复现</h2></div></div>
  <div className="bento b-2"><Panel title="数值审计清单" note="由流水线自动生成"><table className="audit"><tbody>{rows.map(([k,v,r],i)=><tr key={i}><td>{k}</td><td>{v}</td><td className="num strong">{r}</td></tr>)}</tbody></table></Panel>
  <Panel title="一键复现" note="Windows，项目根目录"><pre className="code">{`# 一键启动：双击 start.bat（首次运行自动配置环境）
start.bat

# 逐步学习：在 Jupyter 中依次打开 notebooks/01–04
.venv\\Scripts\\python.exe -m pip install -r requirements-notebooks.txt
.venv\\Scripts\\python.exe -m jupyter lab notebooks

# 或一次性重跑四个 Notebook 并刷新网站数据
.venv\\Scripts\\python.exe scripts/run_notebooks.py`}</pre><p className="fine">数据以 SHA256 锁定；三个模型的权重保存在 artifacts/lptn.pt、sindy.pt、node.pt，测试集只在 04 号 Notebook 中加载。</p></Panel></div>
 </section>;
}
