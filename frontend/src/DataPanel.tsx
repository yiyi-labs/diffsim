import {useEffect,useMemo,useRef,useState} from 'react';
import {api,fmt,names,colors} from './shared';
import {Chart,line,axes} from './Chart';
import type {SessionController} from './useSession';
export function DataPanel({controller,study}:{controller:SessionController,study:any}){
 const [dataset,setDataset]=useState<any>(null),[key,setKey]=useState(''),[initial,setInitial]=useState<string[]>(['','','','']);
 const [catalog,setCatalog]=useState<any[]>([]),[selected,setSelected]=useState<string[]>([]),[comparisons,setComparisons]=useState<any[]>([]);
 const [error,setError]=useState(''),[busy,setBusy]=useState(false),[node,setNode]=useState(0);const pending=useRef<AbortController|null>(null);
 useEffect(()=>{const a=new AbortController();api('/models',undefined,a.signal).then(setCatalog).catch(e=>{if(e.name!=='AbortError')setError(e.message);});return()=>{a.abort();pending.current?.abort();};},[]);
 const profile=dataset?.profiles.find((p:any)=>p.key===key);
 const request=()=>({dataset_id:dataset.dataset_id,profile_key:key,initial_temperature:initial.map((v,j)=>profile.initial_temperature[j]??(v.trim()?Number(v):null))});
 function clear(){pending.current?.abort();setComparisons([]);setError('');setBusy(false);}
 async function upload(file:File){clear();const a=new AbortController();pending.current=a;setBusy(true);setDataset(null);try{
  if(file.size>50*1024*1024)throw Error('文件超过 50 MB，请拆分后上传。');
  const r=await fetch('/api/datasets',{method:'POST',body:file,headers:{'Content-Type':'text/csv'},signal:a.signal});const d=await r.json();if(!r.ok)throw Error(d.detail);
  if(a.signal.aborted)return;setDataset(d);setKey(d.profiles[0].key);setInitial(['','','','']);
 }catch(e:any){if(e.name!=='AbortError')setError(e.message);}finally{if(!a.signal.aborted)setBusy(false);}}
 async function compare(){clear();const a=new AbortController();pending.current=a;setBusy(true);try{
  const current=catalog.find(m=>m.current);const ids=[current.model_id,...selected.filter(x=>x!==current.model_id)];const rows=[];
  for(const id of ids){const s=await api('/sessions',{...request(),model_id:id},a.signal);rows.push({...s,label:catalog.find(m=>m.model_id===id).label});}
  if(!a.signal.aborted)setComparisons(rows);
 }catch(e:any){if(e.name!=='AbortError')setError(e.message);}finally{if(!a.signal.aborted)setBusy(false);}}
 const comparisonPlot=useMemo(()=>comparisons.length?({...axes,series:[...comparisons.map((r,i)=>line(r.label,r.timeline.time_s,r.timeline.prediction.map((v:number[])=>v[node]),colors[i])),line('实测',comparisons[0].timeline.time_s,comparisons[0].timeline.observations.map((v:number[])=>v[node]),'#293e58','dashed')]}):null,[comparisons,node]);
 const canRun=!!profile&&profile.initial_temperature.every((v:number|null,j:number)=>v!==null||(initial[j].trim()!==''&&Number.isFinite(+initial[j])));
 return <section id="data"><div className="workspace-bar"><div><span className="eyebrow">03 / DATA & IMPORT</span><h2>从真实数据，到你的工况</h2></div><a href="/api/datasets/template">下载 CSV 模板 ↓</a></div>
 <div className="data-grid"><section className="panel"><span className="eyebrow">KAGGLE · ELECTRIC MOTOR TEMPERATURE</span><h3>学习的是热源与热导，温度由方程求出</h3><div className="dataset-count"><strong>{(study?.rows??1330816).toLocaleString()}</strong><span>采样点 · 69 个完整工况 · 0.5 s</span></div><div className="split-bar"><span>训练 <b>49</b></span><span>验证 <b>10</b></span><span>测试 <b>10</b></span></div><dl className="fields"><dt>运行输入</dt><dd>ambient · coolant · u_d · u_q<br/>motor_speed · i_d · i_q</dd><dt>温度观测</dt><dd>pm · stator_yoke · stator_tooth · stator_winding</dd></dl><p className="muted">单位：温度 ℃、电压 V、电流 A、转速 rpm、时间 s。</p><p className="muted">整组划分；仅训练集归一化。开环预测只用起始四温度，后续实测只用于比较。</p><a href="https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature" target="_blank" rel="noreferrer">Wilhelm Kirchgässner · CC BY-SA 4.0 ↗</a></section>
 <section className="panel import-panel"><label className="upload-box"><span className="upload-symbol">↑</span><b>导入你的电机运行记录</b><span>UTF-8 CSV · 50 MB 内 · 0.5 s 采样</span><input aria-label="上传 CSV" type="file" accept=".csv,text/csv" disabled={busy} onChange={e=>{if(e.target.files?.[0])upload(e.target.files[0]);e.target.value='';}}/></label>
 {dataset&&<><label>导入工况<select value={key} onChange={e=>{clear();setKey(e.target.value);setInitial(['','','','']);}}>{dataset.profiles.map((p:any)=><option key={p.key} value={p.key}>{p.key} · {p.samples} 行 · {fmt(p.duration_s/60,1)} min</option>)}</select></label><div className="initial-grid">{names.map((n,j)=><label key={n}>{n}初温 / ℃<input type="number" step="any" placeholder="请补齐" disabled={profile?.initial_temperature[j]!=null} value={profile?.initial_temperature[j]??initial[j]} onChange={e=>{clear();setInitial(v=>v.map((x,i)=>i===j?e.target.value:x));}}/></label>)}</div><p className="muted">{dataset.time_source==='provided'?'时间间隔已核验':'无时间列，按 0.5 s 构造相对时间'} · {dataset.profiles.length} 个工况 · 不进入训练集</p><button className="primary" disabled={!canRun||busy||controller.busy} onClick={()=>{controller.load(request());document.getElementById('workspace')?.scrollIntoView({behavior:'smooth'});}}>用当前模型预测 →</button></>}
 {error&&<p className="error" role="alert">{error}</p>}{busy&&<p role="status">正在处理数据与模型预测…</p>}
 </section></div>
 {dataset&&<section className="panel imported-comparison"><div className="section-top"><h3>导入数据 · 模型比较</h3><span className="source-tag">独立于正式测试成绩</span></div><div className="button-row">{catalog.filter(m=>!m.current).map(m=><label className="check" key={m.model_id}><input type="checkbox" disabled={busy} checked={selected.includes(m.model_id)} onChange={e=>{clear();setSelected(e.target.checked?[...selected,m.model_id]:selected.filter(x=>x!==m.model_id));}}/>{m.label}</label>)}<button disabled={!canRun||busy} onClick={compare}>比较所选模型</button><select aria-label="导入比较节点" value={node} onChange={e=>setNode(+e.target.value)}>{names.map((n,j)=><option value={j} key={n}>{n}</option>)}</select></div>{comparisons.length>0&&<><Chart height={260} option={comparisonPlot}/><div className="table-scroll"><table><thead><tr><th>模型</th><th>{names[node]} MAE</th><th>观测覆盖率</th><th>推理时间</th><th>结果</th></tr></thead><tbody>{comparisons.map(r=><tr key={r.model_id}><td>{r.label}</td><td>{r.metrics.mae[node]==null?'无后续观测':`${fmt(r.metrics.mae[node],3)} ℃`}</td><td>{fmt(r.metrics.coverage[node]*100,1)}%</td><td>{fmt(r.inference_seconds,3)} s</td><td><a href={`/api/sessions/${r.session_id}/export`}>导出 CSV</a></td></tr>)}</tbody></table></div></>}<p className="muted">统一初值与运行输入。只对已有后续观测计算误差，初值不计入；无观测时仅显示预测轨迹。</p></section>}
 </section>;
}
