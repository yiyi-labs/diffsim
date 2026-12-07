import {useEffect,useState} from 'react';
import {Formula} from './Formula';

const names=['永磁体','定子轭','定子齿','绕组'];
const subs=['p','y','t','w'];
const f=(v:number|undefined,n=4)=>v==null?'—':v.toFixed(n);
const sci=(v:number|undefined)=>v==null?'—':v.toExponential(1);
export function Calculation({session,state,node,onStep,playing}:{session:any,state:any,node:number,onStep:()=>void,playing:boolean}){
 const [requestedH,setH]=useState(.5);const h=playing ? .5 : requestedH;const [method,setMethod]=useState('exponential');const [result,setResult]=useState<any>(null);const [error,setError]=useState('');
 useEffect(()=>{setError('');if(!session||!state||h===.5)return;const abort=new AbortController();
 fetch(`/api/sessions/${session.session_id}/calculation`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:state.index,h_s:h}),signal:abort.signal})
 .then(async r=>{const d=await r.json();if(!r.ok)throw Error(d.detail||'计算失败');return d;}).then(d=>{if(!abort.signal.aborted)setResult({...d,session_id:session.session_id});}).catch(e=>{if(e.name!=='AbortError')setError('单步计算暂不可用，请重启服务。');});return()=>abort.abort();},[session?.session_id,state?.index,h]);
 const snapshot=h===.5?state?.calculation:result?.session_id===session?.session_id&&result?.profile_id===state?.profile_id&&result?.model_hash===state?.model_hash?result:null;
 const r=snapshot&&snapshot.index===state?.index&&snapshot.h_s===h?snapshot:null;
 const c=state?.contributions;const source=c?.source[node];const exchange=c?.internal[node].reduce((a:number,b:number)=>a+b,0);const boundary=c?.boundary[node].reduce((a:number,b:number)=>a+b,0);
 const next=r?.[method==='exponential'?'next_c':method==='euler'?'euler_c':'rk4_c']?.[node];
 const methodTex=method==='exponential'?String.raw`\begin{bmatrix}F&q\\0&1\end{bmatrix}=\exp\!\left(h\begin{bmatrix}A&b\\0&0\end{bmatrix}\right)`:
 method==='euler'?String.raw`T_{k+1}=T_k+h\,f(T_k)`:
 String.raw`T_{k+1}=T_k+\frac h6(k_1+2k_2+2k_3+k_4)`;
 return <section className={'calculation-panel '+(playing?'is-running':'')} aria-label="微分方程单步计算"><div className="calc-title"><span className="eyebrow">LIVE EQUATION</span><span>{names[node]} / T<sub>{subs[node]}</sub></span></div>
 <div className="calc-stage"><div className="stage-marker">01</div><div className="stage-content"><small>建立变化率 · 热平衡</small><Formula tex={String.raw`\dot T_i=\underbrace{\frac{p_i}{C_i}}_{\text{热源}}+\underbrace{\sum_j\frac{g_{ij}}{C_i}(T_j-T_i)}_{\text{部件换热}}+\underbrace{\sum_r\frac{g_{ir}}{C_i}(T_r-T_i)}_{\text{边界换热}}`}/>
 <div className="rate-sum"><span>{f(source)}<small>热源</small></span><i>+</i><span>{f(exchange)}<small>内部交换</small></span><i>+</i><span>{f(boundary)}<small>环境 / 冷却</small></span><i>=</i><b>{f(c?.rhs[node])}<small>℃/s</small></b></div><div className="heat-budget" aria-label="各项对温升率的有符号贡献">{[source,exchange,boundary].map((value,j)=><div key={j} className={(value??0)<0?'negative':'positive'}><i style={{width:Math.abs(value??0)/Math.max(1e-12,...[source,exchange,boundary].map(v=>Math.abs(v??0)))*48+'%'}}/></div>)}</div></div></div>
 <div className="calc-stage"><div className="stage-marker">02</div><div className="stage-content"><div className="solver-choice"><small>积分 · 输入在步内保持</small><select aria-label="积分步长" disabled={playing} title={playing?'暂停后可比较其他步长':'冻结当前输入的积分步长'} value={h} onChange={e=>setH(+e.target.value)}>{[.5,5,50,500].map(v=><option key={v} value={v}>h = {v} s</option>)}</select></div><div className="method-tabs" role="group" aria-label="积分算法">{[['exponential','矩阵指数'],['euler','Euler'],['rk4','RK4']].map(([key,label])=><button key={key} aria-pressed={method===key} className={method===key?'active':''} onClick={()=>setMethod(key)}>{label}</button>)}</div><Formula tex={methodTex}/>
 {method==='rk4'&&<div className="rk-values">{['k₁','k₂','k₃','k₄'].map((s,j)=><span key={s}>{s} = {f(r?.rk_slopes[j][node],5)}</span>)}</div>}
 {method==='exponential'&&<div className="matrix-product" aria-label="状态转移矩阵行计算">{names.map((name,j)=><span key={name} className={node===j?'current':''}><b>{f(r?.F[node][j],5)}</b><small>× {f(r?.initial_c[j],2)}</small></span>)}<i>+</i><span><b>{f(r?.q[node],5)}</b><small>q<sub>{subs[node]}</sub></small></span></div>}
 </div></div><div className="calc-stage result-stage"><div className="stage-marker">03</div><div className="stage-content"><small>更新状态 · {method==='exponential'?'FTₖ + q':method==='euler'?'Tₖ + hf(Tₖ)':'四阶加权增量'}</small><div className="step-result" data-next-temperature={next} data-calculation-index={r?.index}><span>{f(r?.initial_c[node],4)}<small>T(t) / ℃</small></span><i className={playing?'flowing':''}>⟶<small>+ {h} s</small></i><strong>{f(next,4)}<small>T(t + h) / ℃</small></strong></div><div className="step-meta"><span>独立 DOP853 核对 <b>{sci(r?.errors_c[method]?.[node])} ℃</b></span><button disabled={!session} onClick={onStep}>回放前进一步 · 0.5 s →</button></div></div></div>
 <div className="calc-foot">{error|| (h===.5?'FP64 单步演算 · 回放使用 FP32；求解误差不等于预测误差。':`冻结当前输入 ${h} s 的方法比较；回放采样间隔仍为 0.5 s。`)}</div>
 <details className="matrix-details"><summary>查看 A、b 与算法定义</summary><Formula tex={String.raw`\dot T=AT+b,\quad A=-C^{-1}K,\quad b=C^{-1}(p+B T_b)`}/><div className="matrix-table"><table><thead><tr><th>A / s⁻¹</th>{names.map(n=><th key={n}>{n}</th>)}<th>b / ℃·s⁻¹</th></tr></thead><tbody>{names.map((n,i)=><tr key={n}><th>{n}</th>{names.map((_,j)=><td key={j}>{r?.A[i][j]?.toExponential(3)??'—'}</td>)}<td>{f(r?.b[i],6)}</td></tr>)}</tbody></table></div><Formula tex={String.raw`\begin{aligned}k_1&=f(T_k),&k_2&=f(T_k+\tfrac h2 k_1)\\k_3&=f(T_k+\tfrac h2 k_2),&k_4&=f(T_k+hk_3)\end{aligned}`}/><small>kⱼ 单位为 ℃/s。矩阵指数避免求 A⁻¹，也适用于奇异 A；仅对当前冻结的仿射系统精确。</small></details>
 </section>;
}
