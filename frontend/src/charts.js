export const axisColors=['#4cae9b','#d79a58','#8a9eda'];
function canvasContext(canvas){
  const r=canvas.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,2);
  if(!r.width||!r.height)return null;
  if(canvas.width!==Math.round(r.width*d)||canvas.height!==Math.round(r.height*d)){canvas.width=Math.round(r.width*d);canvas.height=Math.round(r.height*d);}
  const c=canvas.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,r.width,r.height);
  return {c,w:r.width,h:r.height};
}
function colors(){const s=getComputedStyle(document.documentElement);return {line:s.getPropertyValue('--line'),muted:s.getPropertyValue('--muted'),accent:s.getPropertyValue('--accent')};}
export function signalChart(canvas,series,rate){
  const count=series[0].length;
  const abs=Math.max(.01,...series.flat().map(Math.abs));
  const top=Math.ceil(abs*10)/10;
  let index=0;const visible=[true,true,true];
  function draw(next=index){
    index=next;const setup=canvasContext(canvas);if(!setup)return;const {c,w,h}=setup,p=colors(),left=42,right=10,topY=9,bottom=26,cw=w-left-right,ch=h-topY-bottom;
    const x=i=>left+i/(count-1)*cw,y=v=>topY+(1-v/top)*ch/2;
    c.font='11px Consolas, monospace'; c.textBaseline='middle';
    for(let i=0;i<=4;i++){const v=top*(1-i/2),py=y(v);c.strokeStyle=p.line;c.lineWidth=1;c.beginPath();c.moveTo(left,py);c.lineTo(w-right,py);c.stroke();c.fillStyle=p.muted;c.textAlign='right';c.fillText(v.toFixed(2),left-7,py);}
    for(let i=0;i<=4;i++){const px=left+cw*i/4;c.strokeStyle=p.line;c.beginPath();c.moveTo(px,topY);c.lineTo(px,h-bottom);c.stroke();c.fillStyle=p.muted;c.textAlign=i===0?'left':i===4?'right':'center';c.fillText(((count-1)*i/(4*rate)).toFixed(2)+'s',px,h-12);}
    series.forEach((values,j)=>{if(!visible[j])return;c.strokeStyle=axisColors[j];c.lineWidth=2;c.beginPath();values.forEach((v,i)=>i?c.lineTo(x(i),y(v)):c.moveTo(x(i),y(v)));c.stroke();});
    const cx=x(index);c.strokeStyle=p.accent;c.lineWidth=1.2;c.beginPath();c.moveTo(cx,topY);c.lineTo(cx,h-bottom);c.stroke();
    series.forEach((v,j)=>{if(!visible[j])return;c.fillStyle=axisColors[j];c.beginPath();c.arc(cx,y(v[index]),3,0,Math.PI*2);c.fill();});
  }
  const ro=new ResizeObserver(()=>draw());ro.observe(canvas);draw();return {draw,setAxis(i,on){visible[i]=on;draw();},indexAt(clientX){const r=canvas.getBoundingClientRect();return Math.max(0,Math.min(count-1,Math.round((clientX-r.left-42)/(r.width-52)*(count-1))));},dispose(){ro.disconnect();}};
}
export function pcaChart(canvas,values){
  function draw(){const setup=canvasContext(canvas);if(!setup)return;const {c,w,h}=setup,p=colors(),l=45,r=16,t=15,b=30;
    const x=i=>l+i/values.length*(w-l-r),y=v=>t+(1-v)*(h-t-b);
    c.font='11px Consolas, monospace';c.textBaseline='middle';
    for(let j=0;j<=4;j++){const v=j/4;c.strokeStyle=p.line;c.beginPath();c.moveTo(l,y(v));c.lineTo(w-r,y(v));c.stroke();c.textAlign='right';c.fillStyle=p.muted;c.fillText(Math.round(v*100)+'%',l-6,y(v));}
    for(let j=0;j<=4;j++){const n=Math.round(j*values.length/4);c.textAlign=j===0?'left':j===4?'right':'center';c.fillStyle=p.muted;c.fillText(String(n),x(n),h-12);}
    c.strokeStyle=p.accent;c.lineWidth=2;c.beginPath();c.moveTo(x(0),y(0));values.forEach((v,i)=>c.lineTo(x(i+1),y(v)));c.stroke();
    c.setLineDash([4,4]);c.strokeStyle='#d79a58';c.beginPath();c.moveTo(l,y(.95));c.lineTo(w-r,y(.95));c.stroke();c.setLineDash([]);
    c.fillStyle=p.accent;c.beginPath();c.arc(x(values.length),y(values.at(-1)),4,0,Math.PI*2);c.fill();
    const k=values.findIndex(v=>v>=.95)+1;
    if(k>0){c.setLineDash([3,4]);c.strokeStyle=p.accent;c.beginPath();c.moveTo(x(k),y(values[k-1]));c.lineTo(x(k),y(0));c.stroke();c.setLineDash([]);c.textAlign='right';c.fillStyle=p.accent;c.font='12px Consolas, monospace';c.fillText(k+' components · '+(values[k-1]*100).toFixed(2)+'%',w-r-6,y(.86));}
  }
  const ro=new ResizeObserver(draw);ro.observe(canvas);draw();return{draw,dispose(){ro.disconnect();}};
}
