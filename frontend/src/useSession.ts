import {useEffect,useRef,useState} from 'react';
import {api} from './shared';

export function useSession(){
 const [session,setSession]=useState<any>(null),[state,setState]=useState<any>(null),[timeline,setTimeline]=useState<any>(null);
 const [index,setIndex]=useState(0),[playing,setPlaying]=useState(false),[speed,setSpeed]=useState(60);
 const [visible,setVisible]=useState([true,true,true,true]),[error,setError]=useState(''),[busy,setBusy]=useState(false);
 const pending=useRef<AbortController|null>(null);const generation=useRef(0);
 const load=async(request:unknown)=>{
  const g=++generation.current;pending.current?.abort();const abort=new AbortController();pending.current=abort;
  setBusy(true);setError('');setPlaying(false);setSession(null);setState(null);setTimeline(null);setIndex(0);
  try{const s=await api('/sessions',request,abort.signal);if(g===generation.current){setSession(s);setState(s.state);setTimeline(s.timeline);setVisible([true,true,true,true]);}}
  catch(e:any){if(g===generation.current&&e.name!=='AbortError')setError(String(e.message));}
  finally{if(g===generation.current)setBusy(false);}
 };
 useEffect(()=>()=>{pending.current?.abort();++generation.current;},[]);
 useEffect(()=>{if(!session)return;const abort=new AbortController();const g=generation.current;
  api(`/sessions/${session.session_id}/control`,{index,visible},abort.signal).then(async s=>{
   if(g!==generation.current||abort.signal.aborted)return;setState(s);
  }).catch(e=>{if(e.name!=='AbortError'&&g===generation.current){setError(e.message);setPlaying(false);}});
  return()=>abort.abort();
 },[session?.session_id,index,visible]);
 useEffect(()=>{if(!session)return;
  // Display masking is local; never delay state updates behind a full timeline response.
  setTimeline({...session.timeline,observations:session.timeline.observations.map((row:any[])=>row.map((v,j)=>visible[j]?v:null))});
 },[session?.session_id,visible]);
 useEffect(()=>{if(!playing||!session)return;let last=performance.now(),fraction=0;
  const timer=setInterval(()=>{const now=performance.now();fraction+=(now-last)/1000*speed/.5;last=now;const steps=Math.floor(fraction);fraction-=steps;
   if(steps)setIndex(k=>{const next=Math.min(session.samples-1,k+steps);if(next===session.samples-1)setPlaying(false);return next;});},200);
  return()=>clearInterval(timer);
 },[playing,speed,session?.session_id]);
 return {session,state,timeline,index,setIndex,playing,setPlaying,speed,setSpeed,visible,setVisible,error,setError,busy,load};
}
export type SessionController=ReturnType<typeof useSession>;
