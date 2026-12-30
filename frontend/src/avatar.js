import * as THREE from 'three';
import {joints} from './pose.js';
const links=[['pelvis','neck',.27,.18],['lhip','rhip',.17,.17],['lshoulder','rshoulder',.13,.13],
 ['lshoulder','lelbow',.095,.082],['lelbow','lwrist',.075,.055],['rshoulder','relbow',.095,.082],['relbow','rwrist',.075,.055],
 ['lhip','lknee',.14,.10],['lknee','lankle',.105,.067],['rhip','rknee',.14,.10],['rknee','rankle',.105,.067],
 ['lankle','ltoe',.083,.061],['rankle','rtoe',.083,.061]];
export function makeAvatar(container) {
  let disposed=false, renderer, alternate=null, observe=null;
  try { renderer=new THREE.WebGLRenderer({alpha:true,antialias:true, powerPreference:'low-power'}); }
  catch {return fallback(container);}
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.35));
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.2;
  renderer.domElement.setAttribute('aria-hidden','true'); container.prepend(renderer.domElement);
  const scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(36,1,.1,30); camera.position.set(2.8,2.15,3.5); camera.lookAt(0,1.10,0);
  scene.add(new THREE.HemisphereLight(0xd3fff6,0x284b59,2.2));
  const key=new THREE.DirectionalLight(0x9fffe9,3.3); key.position.set(3,4,5);scene.add(key);
  const rim=new THREE.DirectionalLight(0x86adff,2.4);rim.position.set(-4,2,-3);scene.add(rim);
  const body=new THREE.MeshStandardMaterial({color:0x9ac8c3,roughness:.27,metalness:.55});
  const jointMat=new THREE.MeshStandardMaterial({color:0x2c6573,roughness:.30,metalness:.62});
  const sensorMat=new THREE.MeshStandardMaterial({color:0x93f1d7,emissive:0x40cdae,emissiveIntensity:.7,roughness:.36});
  const meshes=links.map(([a,b,r1,r2])=>{
    const mesh=new THREE.Mesh(new THREE.CylinderGeometry(r2,r1,1,24),body);scene.add(mesh);return {a,b,mesh};
  });
  const jointNames=['pelvis','neck','lhip','rhip','lshoulder','rshoulder','lelbow','relbow','lwrist','rwrist','lknee','rknee','lankle','rankle'];
  const spheres=jointNames.map(n=>{
    const r=n==='pelvis'?.22:n==='neck'?.105:n.includes('hip')?.115:n.includes('shoulder')?.115:n.includes('knee')?.105:n.includes('wrist')?.062:.077;
    const m=new THREE.Mesh(new THREE.SphereGeometry(r,24,16),jointMat);scene.add(m);return {n,m};
  });
  const head=new THREE.Mesh(new THREE.SphereGeometry(.19,32,24),body); head.scale.set(.88,1.13,.91);scene.add(head);
  const chest=new THREE.Mesh(new THREE.SphereGeometry(.26,24,16),body);chest.scale.set(1.12,1.18,.58);scene.add(chest);
  const sensor=new THREE.Mesh(new THREE.BoxGeometry(.14,.19,.05),sensorMat);scene.add(sensor);
  const ground=new THREE.GridHelper(4.0,16,0x476a6d,0x264047);ground.position.y=-.015;scene.add(ground);
  for(const r of [.78,1.05,1.37]){
    const ring=new THREE.Mesh(new THREE.RingGeometry(r,r+.009,96),new THREE.MeshBasicMaterial({color:0x79e3c9,transparent:true,opacity:.36,side:THREE.DoubleSide}));
    ring.rotation.x=-Math.PI/2;ring.position.y=.001;scene.add(ring);
  }
  const base=new THREE.Mesh(new THREE.CircleGeometry(1.37,64),new THREE.MeshBasicMaterial({color:0x193c43,transparent:true,opacity:.42,side:THREE.DoubleSide}));
  base.rotation.x=-Math.PI/2;base.position.y=-.006;scene.add(base);
  const up=new THREE.Vector3(0,1,0);let current=['STANDING',0];
  function draw(activity,time){
    if(disposed)return;current=[activity,time];if(alternate){alternate.draw(activity,time);return;}
    const coords=joints(activity,time);
    const pos=Object.fromEntries(Object.entries(coords).map(([k,v])=>[k,new THREE.Vector3(...v)]));
    for(const {a,b,mesh} of meshes){const vector=pos[b].clone().sub(pos[a]);mesh.position.copy(pos[a]).addScaledVector(vector,.5);mesh.scale.y=vector.length();mesh.quaternion.setFromUnitVectors(up,vector.normalize());}
    for(const {n,m} of spheres)m.position.copy(pos[n]);
    head.position.copy(pos.head);head.rotation.x=activity==='LAYING'?Math.PI/2:0;
    chest.position.copy(pos.pelvis).lerp(pos.neck,.65);chest.quaternion.setFromUnitVectors(up,pos.neck.clone().sub(pos.pelvis).normalize());
    sensor.position.copy(pos.pelvis);sensor.position.x+=.20;sensor.position.z+=.15;
    try {renderer.render(scene,camera);if(renderer.getContext().isContextLost()) activateFallback();} catch {activateFallback();}
  }
  function resize(){if(disposed||alternate)return;const {width,height}=container.getBoundingClientRect();if(!width||!height)return;renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();draw(...current);}
  function releaseGL(){
    observe?.disconnect();
    renderer.domElement.removeEventListener('webglcontextlost',contextLost);
    const geometries=new Set(), materials=new Set();
    scene.traverse(o=>{if(o.geometry)geometries.add(o.geometry);if(o.material)materials.add(o.material);});
    geometries.forEach(g=>g.dispose());materials.forEach(m=>m.dispose());
    renderer.dispose();renderer.domElement.remove();
  }
  function activateFallback(){
    if(disposed||alternate)return;
    releaseGL();
    alternate=fallback(container);alternate.draw(...current);
  }
  function contextLost(e){e.preventDefault();activateFallback();}
  renderer.domElement.addEventListener('webglcontextlost',contextLost);
  container.dataset.renderer='3d';
  observe=new ResizeObserver(resize);observe.observe(container);resize();
  return {draw,dispose(){if(disposed)return;disposed=true;if(alternate)alternate.dispose();else releaseGL();}};

}
function fallback(container){
  const canvas=document.createElement('canvas');canvas.setAttribute('aria-hidden','true');container.prepend(canvas);
  const ctx=canvas.getContext('2d');let current=['STANDING',0];if(!ctx){canvas.remove();container.dataset.renderer='unavailable';return {draw(){},dispose(){delete container.dataset.renderer;}};}
  function draw(activity,time){current=[activity,time];const rect=container.getBoundingClientRect();if(!rect.width||!rect.height)return;const d=Math.min(devicePixelRatio||1,1.5);if(canvas.width!==Math.round(rect.width*d)||canvas.height!==Math.round(rect.height*d)){canvas.width=Math.round(rect.width*d);canvas.height=Math.round(rect.height*d);}ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,rect.width,rect.height);
    const scale=Math.min(rect.height*.30,rect.width*.26), p=joints(activity,time), project=([x,y,z])=>[rect.width/2+(x+z*.42)*scale,rect.height*.86-y*scale-z*.16*scale];
    ctx.strokeStyle='#466d71';ctx.lineWidth=1;ctx.beginPath();ctx.ellipse(rect.width/2,rect.height*.88,scale*.95,scale*.22,0,0,Math.PI*2);ctx.stroke();
    ctx.lineCap='round';
    for(const [a,b,r] of links){
      const start=project(p[a]),end=project(p[b]),g=ctx.createLinearGradient(start[0],start[1],end[0]+.01,end[1]+.01);
      g.addColorStop(0,'#6fa5a7');g.addColorStop(.5,'#b3ddd5');g.addColorStop(1,'#82b7b5');
      ctx.lineWidth=r*scale*1.65;ctx.strokeStyle=g;ctx.beginPath();ctx.moveTo(...start);ctx.lineTo(...end);ctx.stroke();
    }
    for(const name of ['lshoulder','rshoulder','lelbow','relbow','lknee','rknee','lwrist','rwrist']){
      const [x,y]=project(p[name]);ctx.fillStyle='#447f87';ctx.beginPath();ctx.arc(x,y,scale*.055,0,Math.PI*2);ctx.fill();
    }
    ctx.fillStyle='#9bcecc';ctx.beginPath();ctx.ellipse(...project(p.head),scale*.17,scale*.20,0,0,Math.PI*2);ctx.fill(); const [sx,sy]=project([p.pelvis[0]+.20,p.pelvis[1],p.pelvis[2]+.15]);ctx.fillStyle='#8ff4d7';ctx.fillRect(sx-3,sy-5,6,10);
  }
  const ro=new ResizeObserver(()=>draw(...current));ro.observe(container);draw(...current);container.dataset.renderer='2d';
  return{draw,dispose(){ro.disconnect();canvas.remove();delete container.dataset.renderer;}};
}
