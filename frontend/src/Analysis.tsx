import {useEffect,useMemo,useState} from 'react';
import {Formula} from './Formula';
import {Chart,line,axes} from './Chart';
import {api,names,colors,fmt} from './shared';

export function Analysis({session,state,kind,playing=false}:{session:any,state:any,kind:'modes'|'observability',playing?:boolean}){
 const [sensors,setSensors]=useState([1,2,3]),[result,setResult]=useState<any>(null),[error,setError]=useState('');
 const [mode,setMode]=useState(0),[time,setTime]=useState(0),[animated,setAnimated]=useState(false);
 useEffect(()=>{
  if(!session||!state||playing)return;
  setError('');const a=new AbortController();
  api('/sessions/'+session.session_id+'/'+kind,{index:state.index,sensors,horizon_s:600},a.signal).then(data=>{
   if(!a.signal.aborted){setResult({...data,session_id:session.session_id});setTime(0);setAnimated(false);}
  }).catch(e=>{if(e.name!=='AbortError')setError(e.message);});return()=>a.abort();
 },[session?.session_id,state?.index,kind,sensors,playing]);
 useEffect(()=>{if(!animated)return;const timer=setInterval(()=>setTime(t=>{if(t>=120){setAnimated(false);return 120;}return t+1;}),100);return()=>clearInterval(timer);},[animated]);
 const valid=!!(result&&state&&session&&result.session_id===session.session_id&&result.model_id===state.model_id&&result.model_hash===state.model_hash&&JSON.stringify(result.sensors)===JSON.stringify(sensors));
 const plot=useMemo(()=>!result?null:kind==='modes'?{...axes,yAxis:{type:'value',name:'初温扰动 / ℃',min:-5,max:5},series:names.map((n,j)=>line(n,result.time_s,result.responses_c.map((v:number[][])=>v[mode][j]),colors[j],sensors.includes(j)?'solid':'dashed'))}:{...axes,yAxis:{type:'value',name:'理论标准差 / ℃',min:0,max:5},series:[line('PM 初值不确定度',result.time_s,result.pm_initial_std_c,colors[0])]},[result,kind,mode,sensors]);
 return <section className="analysis-panel"><div className="eyebrow">{kind==='modes'?'THERMAL MODES / 热响应时间尺度':'OBSERVABILITY / 课程延伸'}</div>
 <h3>{kind==='modes'?'为什么有的部件冷得慢？':'测定子，能了解内部温度吗？'}</h3>
 <Formula tex={kind==='modes'?String.raw`C^{-1/2}KC^{-1/2}=Q\Lambda Q^\mathsf T`:String.raw`P_{0|y}=\left(P_0^{-1}+\sum_k\Phi_k^TH^TR^{-1}H\Phi_k\right)^{-1}`}/>
 <div className="sensor-options">{[1,2,3].map(j=><label className="check" key={j}><input type="checkbox" disabled={playing} checked={sensors.includes(j)} onChange={e=>setSensors(e.target.checked?[...sensors,j].sort():sensors.filter(i=>i!==j))}/>{names[j]}</label>)}</div>
 <div className="analysis-origin">{valid?'冻结输入 · t = '+fmt(result.origin_time_s,1)+' s':'冻结工况分析'}<span>{playing?'暂停回放后更新':valid&&result.origin_time_s!==state.sim_time_s?'更新中…':''}</span></div>
 {error?<p className="error">{error}</p>:!valid?<div className="placeholder">{playing?'暂停回放以分析当前工况':'计算当前工况…'}</div>:kind==='modes'?<>
 <div className="mode-tabs">{result.time_constants_s.map((t:number|null,j:number)=><button key={j} className={mode===j?'active':''} onClick={()=>{setMode(j);setTime(0);setAnimated(false);}}>模态 {j+1}<strong>{t==null?'∞':fmt(t,0)} s</strong></button>)}</div>
 <Formula tex={String.raw`\delta T(t)=C^{-1/2}q_${mode+1}\,a_${mode+1}(0)e^{-\lambda_${mode+1}t}`}/>
 <div className="mode-nodes">{names.map((n,j)=>{const v=result.responses_c[time][mode][j];return <button key={n} className={sensors.includes(j)?'measured':''}><div className="mode-orb" style={{background:v>=0?'#c57152':'#4b78b6',transform:`scale(${.5+Math.abs(v)/10})`}}/><b>{fmt(v)}℃</b><small>{n}{sensors.includes(j)?' · 测点':''}</small></button>;})}</div>
 <div className="button-row"><button onClick={()=>{if(time===120)setTime(0);setAnimated(!animated);}}>{animated?'暂停衰减':'播放衰减'}</button><span>{result.time_s[time]} / 600 s</span></div><input aria-label="模态衰减时间" type="range" min={0} max={120} value={time} onChange={e=>{setAnimated(false);setTime(+e.target.value);}}/>
 <Chart height={185} option={plot} cursor={result.time_s[time]} smoothCursor={animated}/>
 <p className="muted">最大初始扰动统一为 5℃。暖色为正、蓝色为负；实线表示测点响应。</p>
 </>:<><div className="poster-number"><small>PM 初温的理论标准差</small><strong>5.00 <em>→</em> {fmt(result.final_pm_initial_std_c)} <small>℃</small></strong></div>
 <Chart height={240} option={plot}/>
 <div className="sensor-ranking">{result.alternatives.filter((r:any)=>r.sensors.length===1).map((r:any)=><div key={r.sensors[0]}><small>只测{names[r.sensors[0]]}</small><b>{fmt(r.final_pm_initial_std_c)} ℃</b></div>)}</div>
 <p className="muted">每 10 s 观测，四初温先验标准差 5℃，测量噪声 1℃。理论后验不等于实测预测误差。</p></>}
 <details><summary>数学依据与适用条件</summary><p>冻结当前输入，使用同一已训练模型。模态解释相同输入下的初值差异；重复特征值的模态基不唯一。观测分析假定模型准确、无过程噪声，不读取未来温度。</p><Formula tex={String.raw`V=\tfrac12\delta T^TC\delta T,\qquad\dot V=-\delta T^TK\delta T\leq0`}/></details>
 </section>;
}
