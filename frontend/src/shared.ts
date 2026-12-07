export const names=['永磁体','定子轭','定子齿','绕组'];
export const colors=['#2b9a9b','#6879bc','#c59b37','#cc7252'];
export const modelNames:Record<string,string>={structured:'结构保持 ODE',structured_baseline:'升级前 ODE',lptn:'经典热网络',gru:'GRU',tnn:'受控 TNN',fixed_conductance:'固定热导消融',structured_euler:'同结构 Euler',structured_reduced:'减半训练数据',hold:'保持初温'};
export const fmt=(v:number|null|undefined,d=2)=>v==null||!Number.isFinite(v)?'—':v.toFixed(d);
export async function api(path:string,data?:unknown,signal?:AbortSignal){
 const r=await fetch('/api'+path,{signal,...(data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})});
 const result=await r.json();if(!r.ok)throw Error(typeof result.detail==='string'?result.detail:JSON.stringify(result.detail));return result;
}
