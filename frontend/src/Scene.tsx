import {useEffect,useRef} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';

const labels=['永磁体','定子轭','定子齿','定子绕组'];
export function Scene({temperatures,selected,onSelect,explode,slice,links,rpm,active=false,angle,internal}:{temperatures:number[],selected:number,onSelect:(n:number)=>void,explode:boolean,slice:boolean,links:boolean,rpm:number,active?:boolean,angle?:number,internal?:number[][]}){
 const host=useRef<HTMLDivElement>(null);const current=useRef({temperatures,selected,onSelect,explode,slice,links,rpm,active,angle,internal});
 current.current={temperatures,selected,onSelect,explode,slice,links,rpm,active,angle,internal};
 useEffect(()=>{
  const el=host.current!,scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(35,el.clientWidth/el.clientHeight,.1,80);camera.position.set(6,4.2,6.8);camera.lookAt(0,0,0);
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(el.clientWidth,el.clientHeight);renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.25;el.appendChild(renderer.domElement);
  const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.minDistance=5;orbit.maxDistance=14;orbit.target.set(0,-.05,0);orbit.enablePan=false;
  scene.add(new THREE.HemisphereLight(0xc5d9ff,0x21334a,2));
  const light=new THREE.DirectionalLight(0xffe9cc,4);light.position.set(3,5,4);scene.add(light);
  const rim=new THREE.DirectionalLight(0x80b9ff,4);rim.position.set(-4,2,-4);scene.add(rim);
  const root=new THREE.Group();root.position.set(.12,0,0);scene.add(root);
  const meshes:THREE.Mesh[]=[],parts:THREE.Group[]=[],cuts:THREE.Object3D[]=[];
  const mat=(color:string,metalness=.65)=>new THREE.MeshStandardMaterial({color,metalness,roughness:.3,side:THREE.DoubleSide});
  const add=(geo:THREE.BufferGeometry,material:THREE.Material,parent:THREE.Object3D,node=-1,cut=false)=>{const m=new THREE.Mesh(geo,material);m.userData.node=node;m.userData.base=(material as THREE.MeshStandardMaterial).color.clone();parent.add(m);meshes.push(m);if(cut)cuts.push(m);return m;};
  const cyl=(radius:number,length:number,color:string,parent:THREE.Object3D,node=-1)=>{const m=add(new THREE.CylinderGeometry(radius,radius,length,64),mat(color,.85),parent,node);m.rotation.z=Math.PI/2;return m;};
  const ring=(inner:number,outer:number,length:number,start:number,span:number,parent:THREE.Object3D,node:number,color:string)=>{
   const shape=new THREE.Shape();shape.absarc(0,0,outer,start,start+span,false);shape.absarc(0,0,inner,start+span,start,true);shape.closePath();
   const geo=new THREE.ExtrudeGeometry(shape,{depth:length,bevelEnabled:true,bevelSize:.025,bevelThickness:.025,bevelSegments:2,steps:1,curveSegments:32});geo.translate(0,0,-length/2);geo.rotateY(Math.PI/2);return add(geo,mat(color),parent,node);
  };
  // Complete ring sectors are hidden only by the explicit illustrative cutaway.
  for(let n=0;n<4;n++){const part=new THREE.Group();root.add(part);parts.push(part);}
  cyl(.145,4.7,'#a9b6c8',parts[0]);cyl(.65,2.38,'#3f5169',parts[0],0);
  for(const x of [-1.22,1.22]){const cap=cyl(.68,.09,'#9ca9ba',parts[0]);cap.position.x=x;const hub=cyl(.28,.35,'#b8c2cf',parts[0]);hub.position.x=x;}
  for(let j=0;j<8;j++){const a=j*Math.PI/4;const m=add(new THREE.BoxGeometry(2.2,.13,.4),mat(j%2?'#c6aa82':'#7297b1'),parts[0],0);m.position.set(0,.72*Math.cos(a),.72*Math.sin(a));m.rotation.x=a;}
  // Laminated yoke, eight visible individual lamination bands.
  for(let j=0;j<16;j++){const start=j*Math.PI/8,span=Math.PI/8-.014;const m=ring(1.47,1.66,2.75,start,span,parts[1],1,'#60758f');if(Math.cos(start+span/2)<-0.25)cuts.push(m);}
  for(let j=0;j<12;j++){const a=j*Math.PI/6;const cut=Math.sin(a)>.25;
   const tooth=add(new THREE.BoxGeometry(2.55,.49,.2),mat('#91a8ba'),parts[2],2,cut);tooth.position.set(0,1.21*Math.cos(a),1.21*Math.sin(a));tooth.rotation.x=a;
   const b=a+Math.PI/12;const cutCoil=Math.sin(b)>.25;
   // Four parallel copper strands and rounded end windings replace solid blocks.
   for(let strand=0;strand<4;strand++){const r=1.1+strand*.065;const winding=add(new THREE.CylinderGeometry(.038,.038,2.78,10),mat('#c79362'),parts[3],3,cutCoil);winding.rotation.z=Math.PI/2;winding.position.set(0,r*Math.cos(b),r*Math.sin(b));
    for(const end of [-1,1]){const coil=add(new THREE.TorusGeometry(.13+strand*.017,.029,8,24),mat('#d8a16b'),parts[3],3,cutCoil);coil.rotation.y=Math.PI/2;coil.position.set(end*1.4,r*Math.cos(b),r*Math.sin(b));}
   }
  }
  // Grounding circles and an axis baseline give depth without a distracting grid.
  const floor=new THREE.Group();floor.position.y=-1.95;scene.add(floor);
  for(const r of [2.2,2.6,3.05]){const points=Array.from({length:97},(_,i)=>new THREE.Vector3(r*Math.cos(i/96*2*Math.PI),0,r*Math.sin(i/96*2*Math.PI)));const circle=new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),new THREE.LineBasicMaterial({color:0x6b89aa,transparent:true,opacity:.16}));floor.add(circle);}
  const centerDot=add(new THREE.CircleGeometry(2.2,64),new THREE.MeshBasicMaterial({color:0x0a1627,transparent:true,opacity:.18,depthWrite:false}),floor);centerDot.rotation.x=-Math.PI/2;
  const pairList=[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]];
  const flowGroup=new THREE.Group();scene.add(flowGroup);
  const arrows=pairList.map(()=>{const a=new THREE.ArrowHelper(new THREE.Vector3(1,0,0),new THREE.Vector3(),1,0xc5d6ef,.1,.045);flowGroup.add(a);return a;});
  const particles=pairList.map(()=>{const m=new THREE.Mesh(new THREE.SphereGeometry(.038,12,8),new THREE.MeshBasicMaterial({color:0xf0c89b}));flowGroup.add(m);return m;});
  const markers=parts.map((_,i)=>{const canvas=document.createElement('canvas');canvas.width=260;canvas.height=58;const ctx=canvas.getContext('2d')!;ctx.fillStyle='#c7d8ed';ctx.font='400 25px Microsoft YaHei, sans-serif';ctx.fillText(labels[i],12,38);const texture=new THREE.CanvasTexture(canvas);const s=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,transparent:true,depthTest:false}));s.scale.set(1.12,.25,1);scene.add(s);return s;});
  const ray=new THREE.Raycaster();let downX=0,downY=0;
  const down=(e:PointerEvent)=>{downX=e.clientX;downY=e.clientY;};
  const click=(event:MouseEvent)=>{if(Math.hypot(event.clientX-downX,event.clientY-downY)>5)return;const rect=el.getBoundingClientRect();ray.setFromCamera(new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),camera);const hit=ray.intersectObjects(meshes).find(x=>x.object.visible&&x.object.userData.node>=0);if(hit)current.current.onSelect(hit.object.userData.node);};
  renderer.domElement.addEventListener('pointerdown',down);renderer.domElement.addEventListener('click',click);
  let width=0,height=0;const size=()=>{const w=el.clientWidth,h=el.clientHeight;if(!w||!h||(w===width&&h===height))return;width=w;height=h;camera.aspect=w/h;camera.zoom=Math.min(1,camera.aspect/1.3);camera.updateProjectionMatrix();renderer.setSize(w,h);};const resize=new ResizeObserver(size);resize.observe(el);size();
  let frame=0,last=performance.now(),count=0,mark=last,flowPhase=0;const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');const targetColor=new THREE.Color();const color=new THREE.Color(),cool=new THREE.Color('#60b5cb'),warm=new THREE.Color('#d9b976'),hot=new THREE.Color('#df6570');
  const animate=(now:number)=>{frame=requestAnimationFrame(animate);const p=current.current,delta=Math.min((now-last)/1000,.05);last=now;const ease=reducedMotion.matches?1:1-Math.exp(-7*delta);
   parts.forEach((part,i)=>{const target=p.explode?(i-1.5)*1.35:0;part.position.x+=(target-part.position.x)*ease;});
   if(p.angle!==undefined)parts[0].rotation.x=p.angle;
   else if(p.active)parts[0].rotation.x+=p.rpm*(2*Math.PI/60)/200*delta;
   el.dataset.rotorAngle=parts[0].rotation.x.toFixed(6);el.dataset.rpm=String(p.rpm);el.dataset.active=String(p.active);el.dataset.flowCount=String(pairList.filter(([i,j])=>Math.abs(p.internal?.[i]?.[j]??0)>1e-6).length);
   meshes.forEach(m=>{const n=m.userData.node;if(n>=0){const material=m.material as THREE.MeshStandardMaterial,f=Math.max(0,Math.min(1,((p.temperatures[n]??20)-20)/120));color.copy(f<.55?cool:warm).lerp(f<.55?warm:hot,f<.55?f/.55:(f-.55)/.45);const base=m.userData.base as THREE.Color;targetColor.copy(base).lerp(color,.68);material.color.lerp(targetColor,ease);targetColor.copy(color).multiplyScalar(p.selected===n?.09:.015);material.emissive.lerp(targetColor,ease);material.roughness+=( (p.selected===n?.4:.5)-material.roughness)*ease;}});
   cuts.forEach(m=>{m.visible=!p.slice;});
   const locations=[new THREE.Vector3(parts[0].position.x,.7,0),new THREE.Vector3(parts[1].position.x,1.7,-.1),new THREE.Vector3(parts[2].position.x,1.1,.65),new THREE.Vector3(parts[3].position.x,1.2,-.8)].map(v=>v.add(root.position));
   markers.forEach((s,i)=>{s.position.copy(locations[i]).add(new THREE.Vector3(0,.5,0));s.visible=p.explode&&p.selected===i;});
   flowGroup.visible=p.links;if(p.active)flowPhase+=delta*.35;
   arrows.forEach((a,j)=>{const [i,k]=pairList[j],flow=p.internal?.[i]?.[k]??0;const start=flow>=0?locations[k]:locations[i],end=flow>=0?locations[i]:locations[k];const vector=end.clone().sub(start),length=vector.length();a.position.copy(start);a.setDirection(vector.normalize());a.setLength(Math.max(length,.01),.1,.04);a.visible=Math.abs(flow)>1e-6;particles[j].visible=a.visible;particles[j].position.copy(start).lerp(end,(flowPhase+j*.17)%1);});
   orbit.update();renderer.render(scene,camera);count++;if(now-mark>1500){(window as any).__thermoFps=count*1000/(now-mark);el.dataset.fps=((window as any).__thermoFps).toFixed(1);mark=now;count=0;}
  };frame=requestAnimationFrame(animate);
  return()=>{cancelAnimationFrame(frame);resize.disconnect();orbit.dispose();renderer.domElement.removeEventListener('pointerdown',down);renderer.domElement.removeEventListener('click',click);scene.traverse(o=>{if(o instanceof THREE.Mesh||o instanceof THREE.Line){o.geometry.dispose();(Array.isArray(o.material)?o.material:[o.material]).forEach(m=>m.dispose());}});markers.forEach(s=>{s.material.map?.dispose();s.material.dispose();});renderer.dispose();el.removeChild(renderer.domElement);};
 },[]);
 return <div className="scene-canvas" ref={host}/>;
}
