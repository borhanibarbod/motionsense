// Local, dependency-free motion and contextual help. Foreground text is never distorted.
import {escapeHTML as esc} from './data.js';
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const curve='cubic-bezier(.16,1,.3,1)';
const tip=document.createElement('div');
tip.id='context-help';tip.className='context-help';tip.setAttribute('role','tooltip');tip.hidden=true;
document.body.append(tip);
let anchor=null, pinned=false;
function place(){if(!anchor||tip.hidden)return;const r=anchor.getBoundingClientRect(),t=tip.getBoundingClientRect();let left=Math.min(innerWidth-t.width-10,Math.max(10,r.left+r.width/2-t.width/2));let top=r.bottom+9;if(top+t.height>innerHeight-8)top=Math.max(8,r.top-t.height-9);tip.style.left=left+'px';tip.style.top=top+'px';}
function show(el){if(anchor!==el)hide();anchor=el;tip.textContent=el.dataset.help;tip.hidden=false;el.setAttribute('aria-describedby',tip.id);place();}
export function hide(){if(anchor)anchor.removeAttribute('aria-describedby');anchor=null;pinned=false;tip.hidden=true;}
const rootHelp=e=>e.target.closest?.('[data-help]');
document.addEventListener('pointerover',e=>{const a=rootHelp(e);if(a&&e.pointerType!=='touch'&&!pinned)show(a);});
document.addEventListener('pointerout',e=>{if(anchor&&!pinned&&!anchor.contains(e.relatedTarget)&&rootHelp(e)===anchor&&document.activeElement!==anchor)hide();});
document.addEventListener('focusin',e=>{const a=rootHelp(e);if(a)show(a);else if(anchor)hide();});
document.addEventListener('focusout',e=>{if(anchor===e.target&&!pinned)hide();});
document.addEventListener('click',e=>{const a=rootHelp(e);if(a?.classList.contains('help-trigger')){if(pinned&&anchor===a)hide();else{show(a);pinned=true;}}else if(anchor&&!anchor.contains(e.target))hide();});
document.addEventListener('keydown',e=>{if(e.key==='Escape')hide();});
window.addEventListener('resize',place);window.addEventListener('scroll',hide,{passive:true,capture:true});
export const help=(label,description)=>'<button type="button" class="help-trigger" aria-label="'+esc('About '+label)+'" data-help="'+esc(description)+'">?</button>';
// Generate an original edge-localized displacement map, with a neutral center.
export function installLens(){
  const canvas=document.createElement('canvas');canvas.width=256;canvas.height=64;
  const ctx=canvas.getContext('2d');if(!ctx)return;
  const w=canvas.width,h=canvas.height,img=ctx.createImageData(w,h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const dx=x-w/2,dy=y-h/2,rx=Math.max(Math.abs(dx)-(w/2-h/2),0),ry=dy;
    const dist=Math.hypot(rx,ry),edge=Math.min(1,Math.max(0,(dist-(h/2-13))/13));
    const force=Math.sin(edge*Math.PI/2)*.43;const len=dist||1,idx=(y*w+x)*4;
    img.data[idx]=128+Math.sign(dx)*rx/len*force*255;
    img.data[idx+1]=128+ry/len*force*255;img.data[idx+2]=128;img.data[idx+3]=255;
  }
  ctx.putImageData(img,0,0);
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');
  svg.setAttribute('width','0');svg.setAttribute('height','0');svg.setAttribute('aria-hidden','true');svg.classList.add('lens-definitions');
  svg.innerHTML='<defs><filter id="edge-refraction" x="0%" y="0%" width="100%" height="100%" color-interpolation-filters="sRGB"><feImage href="'+canvas.toDataURL()+'" x="0" y="0" width="100%" height="100%" preserveAspectRatio="none" result="map"/><feDisplacementMap in="SourceGraphic" in2="map" scale="15" xChannelSelector="R" yChannelSelector="G"/></filter></defs>';
  document.body.prepend(svg);
}
export function syncIndicator(group){
  if(!group)return;let lens=group.querySelector(':scope > .selection-lens');
  if(!lens){lens=document.createElement('span');lens.className='selection-lens';lens.setAttribute('aria-hidden','true');group.prepend(lens);}
  const selected=group.querySelector('[aria-current="page"],[aria-pressed="true"]');
  if(!selected){lens.hidden=true;return;}
  lens.hidden=false;const r=selected.getBoundingClientRect(),g=group.getBoundingClientRect();
  const x=r.left-g.left-group.clientLeft+group.scrollLeft,y=r.top-g.top-group.clientTop+group.scrollTop;
  // Offset-based placement independent of viewport and scroll.
  lens.style.width=selected.offsetWidth+'px';lens.style.height=selected.offsetHeight+'px';
  lens.style.transform='translate('+x+'px,'+y+'px)';
}
export function syncIndicators(){document.querySelectorAll('.rail nav,.seg,.sample-chips').forEach(syncIndicator);}
window.addEventListener('resize',syncIndicators);
const numberParts=text=>{const m=text.match(/^(-?\d+(?:\.\d+)?)(.*)$/);return m?{number:Number(m[1]),suffix:m[2],digits:(m[1].split('.')[1]||'').length}:null;};
export function refreshMetrics(previous,root){
  if(reduced.matches)return;
  root.querySelectorAll('.metric').forEach((m,i)=>{
    const el=m.querySelector('.value'),old=previous[i],target=el?.textContent;
    if(!old||!el||old.label!==m.querySelector('.label')?.textContent||old.value===target)return;
    const a=numberParts(old.value),b=numberParts(target);if(!a||!b||a.suffix!==b.suffix)return;
    // Actual value remains available to assistive tech; animate visual digits, not numerical claims.
    el.textContent='';
    const visual=document.createElement('span');visual.textContent=target;el.append(visual);
    const from=old.value.slice(0,old.value.length-a.suffix.length),to=target.slice(0,target.length-b.suffix.length);
    visual.textContent='';visual.className='metric-digits';
    // Slide changed digit slots without interpolating through fabricated measurements.
    for(let i=0;i<to.length;i++){
      const ch=to[i],prior=from[i+from.length-to.length];
      const slot=document.createElement('span');slot.className='digit-slot';slot.textContent=ch;visual.append(slot);
      if(/\d/.test(ch)&&prior!==ch)slot.animate([{opacity:.2,transform:'translateY(45%)'},{opacity:1,transform:'translateY(0)'}],{duration:280,easing:curve,delay:Math.min(55,i*12)});
    }
    visual.append(document.createTextNode(b.suffix));

  });
}
export function snapshotMetrics(root){return [...root.querySelectorAll('.metric')].map(m=>({label:m.querySelector('.label')?.textContent,value:m.querySelector('.value')?.textContent}));}
export function enter(root){if(reduced.matches)return;root.animate([{opacity:.65,transform:'translateY(9px)'},{opacity:1,transform:'translateY(0)'}],{duration:270,easing:curve});}
export function animateBars(root){if(reduced.matches)return;root.querySelectorAll('.bar-fill').forEach((bar,i)=>bar.animate([{transform:'scaleX(.15)',opacity:.55},{transform:'scaleX(1)',opacity:1}],{duration:310,easing:curve,delay:Math.min(i*12,90)}));}
