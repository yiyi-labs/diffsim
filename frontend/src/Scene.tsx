import {useEffect,useRef} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';

const labels=['永磁体','定子轭','定子齿','定子绕组'];
export function Scene({temperatures,selected,onSelect,explode,slice,links,rpm,active=false,angle,internal}:{temperatures:number[],selected:number,onSelect:(n:number)=>void,explode:boolean,slice:boolean,links:boolean,rpm:number,active?:boolean,angle?:number,internal?:number[][]}){
 const host=useRef<HTMLDivElement>(null); const current=useRef({temperatures,selected,onSelect,explode,slice,links,rpm,active,angle,internal});
 current.current={temperatures,selected,onSelect,explode,slice,links,rpm,active,angle,internal};
 useEffect(()=>{
  const el=host.current!; const scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(38,el.clientWidth/el.clientHeight,.1,100);camera.position.set(5.5,4.5,6.5);
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(el.clientWidth,el.clientHeight);el.appendChild(renderer.domElement);
  const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.minDistance=4;orbit.maxDistance=14;
  scene.add(new THREE.AmbientLight(0xb7d1e8,2));const key=new THREE.DirectionalLight(0xffffff,4);key.position.set(4,6,5);scene.add(key);
  const rim=new THREE.DirectionalLight(0x52d2ce,3);rim.position.set(-4,1,-4);scene.add(rim);
  const root=new THREE.Group();scene.add(root);const meshes:THREE.Mesh[]=[];const parts:THREE.Group[]=[];
  const material=(color:string,metalness=.55)=>new THREE.MeshStandardMaterial({color,metalness,roughness:.35,side:THREE.DoubleSide});
  function mesh(geo:THREE.BufferGeometry,mat:THREE.Material,parent:THREE.Group,node=-1){const m=new THREE.Mesh(geo,mat);m.userData.node=node;parent.add(m);meshes.push(m);return m;}
  const shaft=mesh(new THREE.CylinderGeometry(.17,.17,4.8,32),material('#98abb4',.9),root);shaft.rotation.z=Math.PI/2;
  for(let node=0;node<4;node++){const group=new THREE.Group();root.add(group);parts.push(group);
    if(node===0){const rotor=mesh(new THREE.CylinderGeometry(.68,.68,2.5,48),material('#293f50'),group);rotor.rotation.z=Math.PI/2;
      for(let j=0;j<8;j++){const theta=j*Math.PI/4;const m=mesh(new THREE.BoxGeometry(2.35,.17,.4),material('#f3a171'),group,node);m.position.set(0,.74*Math.cos(theta),.74*Math.sin(theta));m.rotation.x=theta;}}
    if(node===1){const ring=mesh(new THREE.CylinderGeometry(1.55,1.55,2.6,64,1,true,Math.PI/4,Math.PI*1.55),material('#6b8794'),group,node);ring.rotation.z=Math.PI/2;}
    if(node===2)for(let j=0;j<12;j++){const theta=j*Math.PI/6;const m=mesh(new THREE.BoxGeometry(2.5,.42,.18),material('#8cabb4'),group,node);m.position.set(0,1.16*Math.cos(theta),1.16*Math.sin(theta));m.rotation.x=theta;}
    if(node===3)for(let j=0;j<12;j++){const theta=(j+.5)*Math.PI/6;const m=mesh(new THREE.BoxGeometry(2.8,.26,.22),material('#d39055'),group,node);m.position.set(0,1.22*Math.cos(theta),1.22*Math.sin(theta));m.rotation.x=theta;
      for(const side of [-1,1]){const tor=mesh(new THREE.TorusGeometry(.17,.065,8,20),material('#cf8550'),group,node);tor.rotation.y=Math.PI/2;tor.position.set(side*1.38,1.22*Math.cos(theta),1.22*Math.sin(theta));}}
  }
  const casing=mesh(new THREE.CylinderGeometry(1.68,1.68,3.0,48,1,true),new THREE.MeshStandardMaterial({color:0x8bb5c4,transparent:true,opacity:.09,wireframe:true,depthWrite:false}),root);casing.rotation.z=Math.PI/2;
  const grid=new THREE.GridHelper(14,28,0x284756,0x1b3240);grid.position.y=-2.1;scene.add(grid);
  const arrowGroup=new THREE.Group();scene.add(arrowGroup);
  const pairList=[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]];const arrows=pairList.map(()=>{const a=new THREE.ArrowHelper(new THREE.Vector3(1,0,0),new THREE.Vector3(),1,0x6af4c9,.12,.07);arrowGroup.add(a);return a;});
  const markers=parts.map((_,i)=>{const canvas=document.createElement('canvas');canvas.width=300;canvas.height=70;const ctx=canvas.getContext('2d')!;ctx.fillStyle='#e4f0f4';ctx.font='500 30px Microsoft YaHei, sans-serif';ctx.fillText(labels[i],15,46);const texture=new THREE.CanvasTexture(canvas);const s=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,transparent:true,depthTest:false}));s.scale.set(1.3,.3,1);scene.add(s);return s;});
  const ray=new THREE.Raycaster();const click=(event:MouseEvent)=>{const rect=el.getBoundingClientRect();ray.setFromCamera(new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),camera);const hit=ray.intersectObjects(meshes).find(x=>x.object.userData.node>=0);if(hit)current.current.onSelect(hit.object.userData.node);};renderer.domElement.addEventListener('click',click);
  const resize=new ResizeObserver(()=>{camera.aspect=el.clientWidth/el.clientHeight;camera.zoom=Math.min(1,camera.aspect/.85);camera.updateProjectionMatrix();renderer.setSize(el.clientWidth,el.clientHeight);});resize.observe(el);
  let frame=0;let last=performance.now();let count=0;let mark=last; const color=new THREE.Color();
  const animate=(now:number)=>{frame=requestAnimationFrame(animate);const p=current.current;const delta=Math.min((now-last)/1000,.05);last=now;
   parts.forEach((part,i)=>{const target=p.explode?(i-1.5)*1.55:0;part.position.x+=(target-part.position.x)*.12;});
   // Linear signed mapping without RPM clipping; synthetic startup uses integrated angle.
   if(p.angle!==undefined)parts[0].rotation.x=p.angle;
   else if(p.active)parts[0].rotation.x+=p.rpm*(2*Math.PI/60)/200*delta;
   el.dataset.rotorAngle=parts[0].rotation.x.toFixed(6);el.dataset.rpm=String(p.rpm);el.dataset.active=String(p.active);
   meshes.forEach(m=>{const node=m.userData.node;if(node>=0){const mat=m.material as THREE.MeshStandardMaterial;const temperature=p.temperatures[node]??20;const f=Math.max(0,Math.min(1,(temperature-20)/120));color.setHSL(.49*(1-f),.7,.53);mat.color.copy(color);mat.emissive.copy(color).multiplyScalar(p.selected===node?.24:.035);m.visible=!(p.slice&&m.position.z>.2);}});
   casing.visible=!p.slice;
   const locations=[new THREE.Vector3(parts[0].position.x,.6,0),new THREE.Vector3(parts[1].position.x,1.55,0),new THREE.Vector3(parts[2].position.x,.9,.6),new THREE.Vector3(parts[3].position.x,1.1,-.8)];
   markers.forEach((s,i)=>{s.position.copy(locations[i]).add(new THREE.Vector3(0,.45,0));s.visible=p.explode||p.selected===i;});
   arrowGroup.visible=p.links;
   arrows.forEach((a,j)=>{const [i,k]=pairList[j];const flow=p.internal?.[i]?.[k]??0;const start=flow>=0?locations[k]:locations[i],end=flow>=0?locations[i]:locations[k];const vector=end.clone().sub(start);const length=vector.length();a.position.copy(start);a.setDirection(vector.normalize());a.setLength(Math.max(length,.01),.08+Math.min(Math.abs(flow)*8,.25),.04+Math.min(Math.abs(flow)*3,.1));a.visible=Math.abs(flow)>1e-6;});
   orbit.update();renderer.render(scene,camera);count++;if(now-mark>1500){(window as any).__thermoFps=count*1000/(now-mark);el.dataset.fps=((window as any).__thermoFps).toFixed(1);mark=now;count=0;}
  };frame=requestAnimationFrame(animate);
  return()=>{cancelAnimationFrame(frame);resize.disconnect();orbit.dispose();renderer.domElement.removeEventListener('click',click);scene.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();const mats=Array.isArray(o.material)?o.material:[o.material];mats.forEach(m=>m.dispose());}});markers.forEach(s=>{s.material.map?.dispose();s.material.dispose();});renderer.dispose();el.removeChild(renderer.domElement);};
 },[]);
 return <div className="scene-canvas" ref={host}/>;
}
