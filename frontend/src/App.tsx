import {useEffect,useState} from 'react';
import {Formula} from './Formula';
import {Workspace} from './Workspace';
import {Comparison} from './Comparison';
import {DataPanel} from './DataPanel';
import {CourseExperiments} from './Course';
import {Scenarios} from './Scenarios';
import {useSession} from './useSession';
import {api,fmt} from './shared';
import {Report} from './Report';

const isLab=()=>new URLSearchParams(location.search).get('view')==='lab';
export function App(){return isLab()?<Studio/>:<Report/>;}
function Studio(){
 const c=useSession();const [profiles,setProfiles]=useState<any[]>([]),[results,setResults]=useState<any>(null),[study,setStudy]=useState<any>(null),[release,setRelease]=useState<any>(null);
 const [course,setCourse]=useState(false),[scenario,setScenario]=useState(false);
 useEffect(()=>{const a=new AbortController();Promise.all([api('/profiles',undefined,a.signal),api('/results',undefined,a.signal),api('/study',undefined,a.signal),api('/release',undefined,a.signal)]).then(([p,r,s,m])=>{setProfiles(p.profiles);setResults(r);setStudy(s);setRelease(m);c.load({profile_id:p.profiles.find((x:any)=>x.split==='test').id});}).catch(e=>{if(e.name!=='AbortError')c.setError(e.message);});return()=>a.abort();},[]);
 const metric=results?.summary?.find((s:any)=>s.model==='structured');
 return <><header><a className="brand" href="#"><span className="brand-mark">τ</span><div><strong>ThermoTwin <em>Studio</em></strong><small>微分方程 · 电机温度数字孪生</small></div></a><nav><a href="?">← 研究报告</a><a href="#workspace">模型工作台</a><a href="#comparison">模型对比</a><a href="#data">数据与导入</a></nav><span className="local-status"><i/>本地离线运行</span></header><main>
 <section className="hero"><div><span className="eyebrow">TOPIC 30 / DIFFERENTIAL EQUATIONS</span><h1>以方程，洞见温度。</h1><p>由运行条件预测电机内部温度，解释变化，也理解测量。</p><div className="hero-metrics"><span><b>{fmt(metric?.macro_mae_mean,3)} <small>℃</small></b>测试宏 MAE</span><span><b>4 <small>节点</small></b>热平衡状态</span><span><b>69 <small>工况</small></b>真实数据</span></div></div><div className="hero-formula"><div className="method-chain"><span>热传导 PDE</span><i>→</i><span>热网络 ODE</span><i>→</i><span>数据辨识</span><i>→</i><span>积分预测</span></div><Formula tex={String.raw`C_i\dot T_i=p_i+\sum_jg_{ij}(T_j-T_i)+\sum_rg_{ir}(T_r-T_i)`}/><div className="formula-caption"><span>正热容 · 非负热导 · 内部换热对称</span><span title={release?.model_hash}>当前模型 {release?.model_id??'加载中'}</span></div></div></section>
 {c.error&&<div className="error" role="alert">{c.error}</div>}<Workspace controller={c} profiles={profiles}/>
 <details className="integrated-section" onToggle={e=>setCourse(e.currentTarget.open)}><summary><span><small>课程联系</small><b>从热传导方程，到可计算的温度模型</b></span><span>PDE → ODE · 解析解 · 稳定性 · 启动耦合 ＋</span></summary>{course&&<div className="section-body"><CourseExperiments onError={c.setError}/></div>}</details>
 <details className="integrated-section" onToggle={e=>setScenario(e.currentTarget.open)}><summary><span><small>模型应用</small><b>冷却推演与部分观测校正</b></span><span>同一模型，改变输入或测量权限 ＋</span></summary>{scenario&&<div className="section-body"><Scenarios controller={c}/></div>}</details>
 <Comparison results={results}/><DataPanel controller={c} study={study}/><footer><span>第 30 题 · 数字孪生驱动的多物理场耦合智能监测</span><span>实测数据驱动的回放原型 · 四节点为集中参数近似</span></footer></main></>;
}
