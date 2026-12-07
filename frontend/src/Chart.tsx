import {memo,useEffect,useRef} from 'react';
import * as echarts from 'echarts';

// Playback moves a separate cursor: the plot and legend remain mounted.
export const Chart=memo(function Chart({option,height=270,cursor,smoothCursor=false}:{option:any,height?:number,cursor?:number,smoothCursor?:boolean}){
 const plot=useRef<HTMLDivElement>(null),marker=useRef<HTMLDivElement>(null);
 const chart=useRef<echarts.ECharts|null>(null),current=useRef({option,cursor});
 current.current={option,cursor};
 const position=useRef(()=>{});
 useEffect(()=>{
  const el=plot.current!,instance=echarts.init(el);chart.current=instance;
  const media=matchMedia('(prefers-reduced-motion: reduce)');
  position.current=()=>{
   const {option,cursor}=current.current,m=marker.current;
   if(!m||!instance.getOption())return;
   const x=cursor==null?NaN:instance.convertToPixel({xAxisIndex:0},cursor) as number;
   const inside=Number.isFinite(x)&&instance.containPixel({gridIndex:0},[x,height/2]);
   m.style.visibility=inside?'visible':'hidden';
   if(inside)m.style.transform=`translateX(${x}px)`;
   m.style.top=`${option.grid?.top??45}px`;m.style.bottom=`${option.grid?.bottom??35}px`;
  };
  let width=el.clientWidth,lastHeight=el.clientHeight;
  const observer=new ResizeObserver(()=>{
   const w=el.clientWidth,h=el.clientHeight;
   if(w>0&&h>0&&(w!==width||h!==lastHeight)){width=w;lastHeight=h;instance.resize();position.current();}
  });
  const reduced=()=>instance.setOption({animation:!media.matches});media.addEventListener('change',reduced);
  observer.observe(el);instance.on('finished',position.current);
  return()=>{observer.disconnect();media.removeEventListener('change',reduced);instance.off('finished',position.current);instance.dispose();chart.current=null;};
 },[height]);
 useEffect(()=>{
  chart.current?.setOption({animation:!matchMedia('(prefers-reduced-motion: reduce)').matches,animationDuration:550,animationDurationUpdate:180,animationEasing:'cubicOut',animationEasingUpdate:'linear',textStyle:{fontFamily:'Microsoft YaHei, sans-serif'},grid:{left:55,right:25,top:45,bottom:35},tooltip:{trigger:'axis'},legend:{top:4,textStyle:{fontSize:11}},...option},{notMerge:false,replaceMerge:['series']});
  position.current();
 },[option,height]);
 useEffect(()=>{position.current();},[cursor]);
 return <div className="chart-shell" data-cursor-time={cursor} style={{height,width:'100%'}}><div ref={plot} className="chart-canvas"/><div ref={marker} aria-hidden="true" className={`chart-cursor ${smoothCursor?'is-moving':''}`}><i/></div></div>;
});
export const line=(name:string,t:number[],y:(number|null)[],color:string,type='solid')=>({id:name,name,type:'line',showSymbol:false,data:t.map((x,i)=>[x,y[i]]),lineStyle:{color,width:2,type},itemStyle:{color},connectNulls:false});
export const axes={xAxis:{type:'value',name:'时间 / s',nameLocation:'middle',nameGap:23,axisLabel:{color:'#70818d'},splitLine:{show:false}},yAxis:{type:'value',name:'温度 / ℃',axisLabel:{color:'#70818d'},splitLine:{lineStyle:{color:'#edf1f3'}}}};
