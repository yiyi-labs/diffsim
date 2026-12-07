// Local component lifecycle tests; no browser or graphical environment required.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import ts from 'typescript';
import * as echarts from 'echarts';

function harness(file,imports={},globals={}){
 const slots=[];let cursor=0,effects=[];
 const changed=(old,next)=>!old||!next||old.length!==next.length||old.some((v,i)=>!Object.is(v,next[i]));
 const react={
  memo:component=>component,
  useRef:initial=>{const i=cursor++;return slots[i]??(slots[i]={current:initial});},
  useState:initial=>{const i=cursor++;if(!slots[i])slots[i]={value:typeof initial==='function'?initial():initial};return [slots[i].value,value=>{slots[i].value=typeof value==='function'?value(slots[i].value):value;}];},
  useMemo:(compute,deps)=>{const i=cursor++;if(changed(slots[i]?.deps,deps))slots[i]={value:compute(),deps};return slots[i].value;},
  useEffect:(effect,deps)=>{const i=cursor++;if(changed(slots[i]?.deps,deps)){const previous=slots[i];slots[i]={deps};effects.push(()=>{previous?.cleanup?.();slots[i].cleanup=effect();});}},
 };
 const jsx=(type,props,key)=>({type,props:props??{},key});
 const code=ts.transpileModule(fs.readFileSync(new URL('../src/'+file,import.meta.url),'utf8'),{compilerOptions:{module:ts.ModuleKind.CommonJS,jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2022}}).outputText;
 const exports={};vm.runInNewContext(code,{exports,require:name=>name==='react'?react:name==='react/jsx-runtime'?{jsx,jsxs:jsx,Fragment:'fragment'}:imports[name]??{},console,AbortController,setInterval,clearInterval,...globals});
 function elements(tree){if(!tree)return [];if(Array.isArray(tree))return tree.flatMap(elements);if(typeof tree!=='object')return [];return [tree,...elements(tree.props?.children)];}
 return {render(name,props,attach){cursor=0;effects=[];const tree=exports[name](props);attach?.(elements(tree));effects.forEach(effect=>effect());return tree;},elements,dispose(){slots.forEach(slot=>slot?.cleanup?.());}};
}

test('1000 playback frames keep the chart instance and data; only cursor moves',()=>{
 const calls=[],resizes=[],disposed=[];let observer,mediaListener;
 const plot={clientWidth:640,clientHeight:240},marker={style:{}};
 const instance={setOption:(...args)=>calls.push(args),getOption:()=>calls.length?{}:null,resize:()=>resizes.push(1),dispose:()=>disposed.push(1),on(){},off(){},convertToPixel:(_,value)=>50+value,containPixel:(_,p)=>p[0]>=50&&p[0]<=615};
 const media={matches:false,addEventListener:(_,fn)=>mediaListener=fn,removeEventListener(){}};
 const h=harness('Chart.tsx',{'echarts':{init:()=>instance}},{matchMedia:()=>media,ResizeObserver:class{constructor(fn){observer=fn;}observe(){}disconnect(){}}});
 const option={xAxis:{type:'value'},yAxis:{type:'value'},series:[{id:'temperature',type:'line',data:[[0,20],[500,40]]}]};
 const attach=els=>els.forEach(el=>{if(el.props.ref)el.props.ref.current=el.props.className==='chart-canvas'?plot:marker;});
 for(let i=0;i<1000;i++)h.render('Chart',{option,height:240,cursor:i/2,smoothCursor:true},attach);
 assert.equal(calls.length,1,'playback must not reset/re-submit the plot');
 assert.equal(disposed.length,0);assert.equal(marker.style.transform,'translateX(549.5px)');
 assert.equal(calls[0][1].notMerge,false);
 observer();observer();assert.equal(resizes.length,0,'unchanged layout must not clear a canvas');
 plot.clientWidth=800;observer();assert.equal(resizes.length,1);
 media.matches=true;mediaListener();assert.equal(calls.at(-1)[0].animation,false);
 h.render('Chart',{option,height:240,cursor:99999},attach);assert.equal(marker.style.visibility,'hidden');
 h.dispose();assert.equal(disposed.length,1);
});

test('real ECharts merge preserves legend choice and removes stale model series',()=>{
 const chart=echarts.init(null,null,{renderer:'svg',ssr:true,width:640,height:240});
 const plot=series=>({animation:false,legend:{},xAxis:{type:'value'},yAxis:{type:'value'},series});
 const line=(id,value)=>({id,name:id,type:'line',data:[[0,20],[1,value]]});
 chart.setOption(plot([line('prediction',22),line('measurement',23)]),{notMerge:false,replaceMerge:['series']});
 chart.dispatchAction({type:'legendUnSelect',name:'measurement'});
 chart.setOption(plot([line('prediction',24),line('measurement',25)]),{notMerge:false,replaceMerge:['series']});
 assert.equal(chart.getOption().legend[0].selected.measurement,false);
 chart.setOption(plot([line('prediction',26)]),{notMerge:false,replaceMerge:['series']});
 assert.equal(chart.getOption().series.length,1);assert.equal(chart.getOption().series[0].data[1][1],26);
 chart.dispose();
});

const shared={names:['PM','Yoke','Tooth','Winding'],colors:['a','b','c','d'],fmt:value=>String(value)};
const charts={Chart:'chart',axes:{},line:(name,t,y)=>({name,t,y})};
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function modeResult(index){return {origin_time_s:index*.5,model_id:'model',model_hash:'hash',sensors:[1,2,3],time_s:[0,5],time_constants_s:[1,2,3,4],responses_c:[[[5,1,2,3],[1,2,3,4],[1,2,3,4],[1,2,3,4]],[[4,1,2,3],[1,2,3,4],[1,2,3,4],[1,2,3,4]]]};}

test('frozen mode analysis persists during playback and refreshes once on pause',async()=>{
 const requests=[];const api=async(url,body,signal)=>{requests.push({url,body,signal});return modeResult(body.index);};
 const h=harness('Analysis.tsx',{'./Formula':{Formula:'formula'},'./Chart':charts,'./shared':{...shared,api}});
 const session={session_id:'first'},state=index=>({index,sim_time_s:index*.5,model_id:'model',model_hash:'hash'});
 const render=(index,playing=false,s=session)=>h.render('Analysis',{session:s,state:state(index),kind:'modes',playing});
 render(0);await tick();let tree=render(0);
 assert.equal(h.elements(tree).filter(e=>e.type==='chart').length,1);
 const plot=h.elements(tree).find(e=>e.type==='chart').props.option;
 for(let i=1;i<=100;i++){
  tree=render(i,true);
  assert.equal(h.elements(tree).some(e=>e.props.className==='placeholder'),false);
  assert.equal(h.elements(tree).find(e=>e.type==='chart').props.option,plot);
 }
 assert.equal(requests.length,1);
 tree=render(100,false);assert.equal(h.elements(tree).some(e=>e.props.className==='placeholder'),false);
 await tick();tree=render(100,false);assert.equal(requests.length,2);
 assert.match(JSON.stringify(tree),/冻结输入 · t = 50 s/);
 tree=render(0,true,{session_id:'second'});
 assert.equal(h.elements(tree).filter(e=>e.type==='chart').length,0,'never expose the previous dataset analysis');
 h.dispose();
});

test('late analysis response from a replaced session cannot overwrite the new one',async()=>{
 const queue=[];const api=(url,body)=>new Promise(resolve=>queue.push({url,body,resolve}));
 const h=harness('Analysis.tsx',{'./Formula':{Formula:'formula'},'./Chart':charts,'./shared':{...shared,api}});
 const props=id=>({session:{session_id:id},state:{index:0,sim_time_s:0,model_id:'model',model_hash:'hash'},kind:'modes'});
 h.render('Analysis',props('old'));h.render('Analysis',props('new'));
 queue[1].resolve(modeResult(0));await tick();queue[0].resolve(modeResult(900));await tick();
 const tree=h.render('Analysis',props('new'));
 assert.equal(h.elements(tree).filter(e=>e.type==='chart').length,1);
 assert.match(JSON.stringify(tree),/冻结输入 · t = 0 s/);assert.doesNotMatch(JSON.stringify(tree),/450 s/);
 h.dispose();
});

test('playback uses the synchronized 0.5 s snapshot after a large-step experiment',async()=>{
 let fetches=0;
 const h=harness('Calculation.tsx',{'./Formula':{Formula:'formula'}},{fetch:async()=>{fetches++;return {ok:true,json:async()=>({index:0,h_s:500,profile_id:21,model_hash:'hash'})};}});
 const session={session_id:'one'},sample=index=>({index,profile_id:21,model_hash:'hash',calculation:{index,h_s:.5,initial_c:[20,20,20,20],F:Array.from({length:4},()=>[1,0,0,0]),q:[0,0,0,0],next_c:[21,21,21,21],errors_c:{exponential:[0,0,0,0]},A:Array.from({length:4},()=>[0,0,0,0]),b:[0,0,0,0]}});
 const props=(index,playing=false)=>({session,state:sample(index),node:0,onStep(){},playing});
 let tree=h.render('Calculation',props(0));
 h.elements(tree).find(e=>e.type==='select').props.onChange({target:{value:'500'}});
 h.render('Calculation',props(0));await tick();assert.equal(fetches,1);
 for(let i=1;i<=50;i++){
  tree=h.render('Calculation',props(i,true));
  const result=h.elements(tree).find(e=>e.props.className==='step-result');
  assert.equal(result.props['data-calculation-index'],i);assert.equal(result.props['data-next-temperature'],21);
  assert.equal(h.elements(tree).find(e=>e.type==='select').props.value,.5);
 }
 assert.equal(fetches,1,'continuous playback must not start asynchronous large-step experiments');
 h.dispose();
});
