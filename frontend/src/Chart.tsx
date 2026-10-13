import {useEffect,useRef} from 'react';
import * as echarts from 'echarts';
export function Chart({option,height=270}:{option:any,height?:number}){const ref=useRef<HTMLDivElement>(null);const chart=useRef<echarts.ECharts|null>(null);
useEffect(()=>{chart.current=echarts.init(ref.current!);const observer=new ResizeObserver(()=>chart.current?.resize());observer.observe(ref.current!);return()=>{observer.disconnect();chart.current?.dispose();};},[]);
useEffect(()=>{chart.current?.setOption({animation:false,textStyle:{fontFamily:'Microsoft YaHei, sans-serif'},grid:{left:55,right:25,top:45,bottom:35},tooltip:{trigger:'axis'},legend:{top:4,textStyle:{fontSize:11}},...option},true);},[option]);
return <div ref={ref} style={{height,width:'100%'}}/>;}
export const line=(name:string,t:number[],y:(number|null)[],color:string,type='solid')=>({name,type:'line',showSymbol:false,data:t.map((x,i)=>[x,y[i]]),lineStyle:{color,width:2,type},itemStyle:{color},connectNulls:false});
export const axes={xAxis:{type:'value',name:'时间 / s',nameLocation:'middle',nameGap:23,axisLabel:{color:'#70818d'},splitLine:{show:false}},yAxis:{type:'value',name:'温度 / ℃',axisLabel:{color:'#70818d'},splitLine:{lineStyle:{color:'#edf1f3'}}}};
