import {help,hide,installLens,syncIndicators,refreshMetrics,snapshotMetrics,enter,animateBars} from './interactions.js';
import {makeAvatar} from './avatar.js';
import {signalChart,pcaChart,axisColors} from './charts.js';
import {activities,modelNames,pageNames,shortNames,pct,mib,ms,pretty,escapeHTML as esc,normalizedRows,frameAt,predictionKey} from './data.js';
const $=id=>document.getElementById(id);
const content=$('content'), health=$('health');
const state={page:'lab',sample:0,model:'',engine:'onnx',evalModel:'',featureModel:'',phase:'development',normalized:false,playing:false,index:0,result:null,error:null,pending:false};
let data, cleanup=[], avatar, charts=[], raf=0, requestSerial=0, controller=null, reduced=matchMedia('(prefers-reduced-motion: reduce)');
function readTheme(){try{return localStorage.getItem('motionsense-theme');}catch{return null;}}
function setTheme(theme){document.documentElement.dataset.theme=theme;try{localStorage.setItem('motionsense-theme',theme);}catch{}const light=theme==='light';$('theme').innerHTML='<span aria-hidden="true">'+(light?'☾':'☼')+'</span><span class="theme-text">'+(light?'Dark':'Light')+'</span>';$('theme').setAttribute('aria-label','Switch to '+(light?'dark':'light')+' theme');charts.forEach(c=>c.draw(state.index));}
installLens();setTheme(readTheme()==='light'?'light':'dark');
$('theme').addEventListener('click',()=>setTheme(document.documentElement.dataset.theme==='dark'?'light':'dark'));
async function api(path,options={}){
  const timeout=AbortSignal.timeout(12000);
  const signal=options.signal?AbortSignal.any([options.signal,timeout]):timeout;
  const res=await fetch(path,{...options,signal,headers:{Accept:'application/json',...options.headers}});
  if(!res.ok)throw new Error('Request failed ('+res.status+').');
  return res.json();
}
const title=(name,description,extra='')=>`<header class="page-head"><div><h1 id="page-title">${esc(name)}</h1><p>${esc(description)}</p></div>${extra}</header>`;
const explanations={
 'Official test accuracy':'Fraction of correctly classified windows on the official UCI HAR test partition, explored during earlier coursework.',
 'Test accuracy':'Fraction of correctly classified windows on the official test split.',
 'Accuracy':'Correct classifications divided by all test windows.',
 'Macro F1':'Mean of class-specific F1 scores, weighting all six activities equally.',
 'Balanced accuracy':'Mean recall across the six classes, weighting each class equally.',
 'Median benchmark':'Median single-window model execution time from 600 measured CPU predictions. Not API latency.',
 'Artifact size':'Byte size of the serialized model on disk; not process memory.',
 'Components':'Number of PCA components retained from 561 input features inside the fitted pipeline.',
 'Variance retained':'Cumulative explained variance of the training data retained by PCA, not classification accuracy.',
 'Nested OOF macro F1':'Macro F1 of out-of-fold predictions from three subject-disjoint outer training folds.',
 'Candidate configurations':'Number of predefined configurations ranked on development folds.',
 'Training subjects':'Distinct people in the official training partition; test subjects are separate.'
};
const metric=(label,value,detail)=>`<div class="metric"><span class="label">${esc(label)}${explanations[label]?help(label,explanations[label]):''}</span><strong class="value">${esc(value)}</strong><span class="detail">${esc(detail)}</span></div>`;
const legend=()=>`<div class="legend">${['X','Y','Z'].map((v,i)=>`<button type="button" class="axis-toggle" data-axis="${i}" aria-pressed="true" aria-label="Show ${v} axis" style="--axis-color:${axisColors[i]}"><i></i>${v}</button>`).join('')}</div>`;
const bar=(label,value,max=1,formatted=pct(value),amber=false,description='')=>`<div class="bar-row"><span>${esc(label)}${description?help(label,description):''}</span><div class="bar-track" aria-hidden="true"><div class="bar-fill ${amber?'amber':''}" style="width:${Math.max(0,Math.min(100,100*value/max))}%"></div></div><span class="bar-val">${esc(formatted)}</span></div>`;
const modelOptions=(selected)=>Object.keys(data.evaluation.selected_models).map(key=>`<option value="${esc(key)}" ${key===selected?'selected':''}>${esc(pretty(key))}</option>`).join('');
const selectModel=(id,selected)=>`<div><label class="control-label" for="${id}">Model</label><select id="${id}" class="select">${modelOptions(selected)}</select></div>`;
const sample=()=>data.samples.samples[state.sample];
const sampleOptions=()=>data.samples.samples.map((s,i)=>`<option value="${i}" ${i===state.sample?'selected':''}>${esc(activities[s.actual])} · Window ${s.test_index} / S${s.subject}</option>`).join('');
const sampleControl=()=>`<div><label class="control-label" for="sample-select">Recorded window</label><select id="sample-select" class="select">${sampleOptions()}</select></div>`;
const signalPanel=(name,id,unit)=>`<section class="panel chart-panel"><div class="section-head"><div><h2>${name}</h2><p class="sub">${unit} · 50 Hz</p></div>${legend()}</div><canvas id="${id}" role="img" aria-label="${name} waveform, three axes, for the selected recorded window"></canvas><p id="${id}-values" class="chart-note"></p></section>`;
function resetPlayback(){state.playing=false;cancelAnimationFrame(raf);raf=0;state.index=0;}
function release(){cancelAnimationFrame(raf);raf=0;state.playing=false;charts.forEach(c=>c.dispose());cleanup.forEach(fn=>fn());cleanup=[];charts=[];avatar=null;}
function cancelPrediction(){requestSerial++;controller?.abort();controller=null;state.pending=false;}
function resetResult(){cancelPrediction();state.result=null;state.error=null;}
let renderedPage=null;
function render(focusId){
  if(!data)return;
  hide();
  const same=renderedPage===state.page, previous=same?snapshotMetrics(content):[];
  release();
  document.querySelectorAll('[data-page]').forEach(b=>b.getAttribute('data-page')===state.page?b.setAttribute('aria-current','page'):b.removeAttribute('aria-current'));
  $('crumb').textContent=pageNames[state.page];
  const pages={lab:labPage,signals:signalsPage,models:modelsPage,evaluation:evaluationPage,features:featurePage,experiments:experimentsPage};
  content.innerHTML=pages[state.page]();
  if(!same)enter(content);
  const bind={lab:bindLab,signals:bindSignals,models:()=>{},evaluation:bindEvaluation,features:bindFeatures,experiments:bindExperiments};
  bind[state.page]();renderedPage=state.page;syncIndicators();refreshMetrics(previous,content);animateBars(content);
  if(focusId)$(focusId)?.focus({preventScroll:true});
}
function route(){
  const raw=location.hash.slice(1);const next=Object.hasOwn(pageNames,raw)?raw:'lab';
  if(next!==state.page){cancelPrediction();resetPlayback();state.page=next;}
  render();window.scrollTo({top:0,behavior:'instant'});
}
document.querySelectorAll('[data-page]').forEach(b=>b.addEventListener('click',()=>{const page=b.dataset.page;if(state.page===page&&renderedPage===page)return;location.hash=page;}));
window.addEventListener('hashchange',route);
function labPage(){
  const s=sample();
  return title('Activity lab','Replay a recorded sensor window and compare real model predictions.','<div class="meta">UCI HAR<br>128 samples · 2.56 s</div>')+
  `<div class="lab-grid">
    <section class="panel stage">
      <div class="stage-top"><div><h2>Activity illustration ${help("Activity illustration","Procedural 3D motion illustrates the predicted class. It is not reconstructed from sensor data. If the graphics context fails, the same pose is drawn in 2D.")}</h2><p class="sub" id="pose-label">Awaiting inference</p></div><span class="stage-badge">Recorded sample</span></div>
      <div id="avatar" class="viewport" role="img" aria-label="Illustrative articulated human figure"><span class="viewport-label">ACTIVITY SIMULATION</span><span class="renderer-status" aria-hidden="true"></span><span class="axis-key"><b>●</b> Phone position (schematic)</span></div>
      <div class="stage-bottom"><div class="play-row"><button id="play" class="play" aria-label="Play recorded window">▶︎</button><div class="timeline"><label class="sr-only" for="timeline">Window position</label><input id="timeline" type="range" min="0" max="127" value="${state.index}" step="1"><div class="time-row"><span id="time">0.00 s</span><span>2.54 s</span></div></div><button id="restart" class="glass-control" aria-label="Reset playback">↺</button></div><p class="stage-note">The figure illustrates the predicted activity, not recovered joint positions. The waveform below is recorded sensor data.</p></div>
    </section>
    <section class="panel panel-pad controls">
      <div><h2>Inference control</h2><p class="sub">Choose a window and run a model locally.</p></div>
      ${sampleControl()}
      ${selectModel('lab-model',state.model)}
      <div><span class="control-label" id="engine-label">Runtime ${help("Runtime","ONNX Runtime executes the portable model graph. scikit-learn executes the original fitted pipeline. Both use the same 561 ordered features.")}</span><div class="seg" role="group" aria-labelledby="engine-label"><button id="engine-onnx" data-engine="onnx" aria-pressed="${state.engine==='onnx'}" ${data.health.onnx_models.includes(state.model)?'':'disabled'}>ONNX Runtime</button><button id="engine-sklearn" data-engine="sklearn" aria-pressed="${state.engine==='sklearn'}">scikit-learn</button></div></div>
      <button class="primary" id="predict">Run inference</button>
      <div class="prediction" id="prediction" role="status" aria-live="polite"><h3>Predicted activity ${help("Prediction","The predicted activity is a class label, not a calibrated confidence score. The reference label is recorded in the dataset.")}</h3><div class="pred-title" id="pred-title">—</div><div id="pred-info" class="pred-info"></div><p id="pred-note" class="pred-note">One 561-feature vector; no calibrated probability.</p></div>
      <div class="source-pair"><div><span>Source label</span><strong id="source-label">${activities[s.actual]}</strong></div><div><span>Subject</span><strong id="source-subject">S${s.subject}</strong></div></div>
    </section></div>
    <div class="metrics-strip" id="lab-metrics">${labMetrics()}</div>
    <div class="signal-grid">${signalPanel('Body acceleration','acc','Acceleration (g)')}${signalPanel('Body gyroscope','gyro','Angular velocity (rad/s)')}</div>
    <p class="info-line">Activities and sensor windows from the UCI HAR dataset. Performance metrics describe the recorded evaluation, not a new external test.</p>`;
}
function labMetrics(){
 const m=data.evaluation.selected_models[state.model], bench=data.benchmark.models[state.model];
 return metric('Official test accuracy',pct(m.test.accuracy),'2,947 windows · historical test set')+metric('Median benchmark',ms(bench[state.engine].p50_ms),state.engine==='onnx'?'ONNX · 600 timings':'sklearn · 600 timings')+metric('Artifact size',mib(state.engine==='onnx'?bench.onnx_bytes:bench.joblib_bytes),state.engine==='onnx'?'ONNX graph':'Compressed joblib');
}
function updateLabControls(){
 const previous=snapshotMetrics($('lab-metrics'));
 $('lab-metrics').innerHTML=labMetrics();refreshMetrics(previous,$('lab-metrics'));
 for(const b of document.querySelectorAll('button[data-engine]')){
   b.setAttribute('aria-pressed',String(state.engine===b.dataset.engine));
   if(b.dataset.engine==='onnx')b.disabled=!data.health.onnx_models.includes(state.model);
 }
 syncIndicators();updatePrediction();
}
function signalsPage(){
  const s=sample();
  return title('Signal explorer','Inspect all nine inertial channels from the same recorded activity window.')+
  `<section class="panel panel-pad"><div class="section-head"><div><h2>Recorded window</h2><p class="sub">128 measurements per channel · 50 Hz</p></div><div style="min-width:min(100%,260px)">${sampleControl()}</div></div>
  <div class="sample-chips" role="group" aria-label="Choose activity">${Object.entries(activities).map(([k,v])=>`<button data-activity="${k}" aria-pressed="${s.actual===k}">${v}</button>`).join('')}</div>
  <div class="play-row" style="margin-top:16px"><button id="play" class="play" aria-label="Play recorded window">▶︎</button><div class="timeline"><label class="sr-only" for="timeline">Window position</label><input id="timeline" type="range" min="0" max="127" step="1" value="${state.index}"><div class="time-row" style="color:var(--muted)"><span id="time">0.00 s</span><span>2.54 s</span></div></div><button id="restart" class="glass-control" aria-label="Reset playback">↺</button></div></section>
  <div class="signal-grid">${signalPanel('Body acceleration','acc','Acceleration (g)')}${signalPanel('Body gyroscope','gyro','Angular velocity (rad/s)')}${signalPanel('Total acceleration','total','Acceleration (g)')}
  <section class="panel panel-pad"><h2>Window metadata</h2><div class="bar-list" style="margin-top:18px"><div class="data-pair"><span>Activity</span><strong id="meta-activity">${activities[s.actual]}</strong></div><div class="data-pair"><span>Subject</span><strong id="meta-subject">S${s.subject}</strong></div><div class="data-pair"><span>Test row (zero-based)</span><strong id="meta-index">${s.test_index}</strong></div><div class="data-pair"><span>Sample rate</span><strong>50 Hz</strong></div><div class="data-pair"><span>Window duration</span><strong>2.56 s</strong></div><div class="data-pair"><span>Feature vector length</span><strong id="meta-length">${s.features.length}</strong></div></div><p class="info-line">Signals are aligned preprocessed UCI inertial windows. Their time series is displayed for inspection, not used directly by the inference endpoint.</p></section></div>`;
}
function updateSignalSample(){
 const s=sample();
 $('sample-select').value=state.sample;
 for(const b of document.querySelectorAll('[data-activity]'))b.setAttribute('aria-pressed',String(b.dataset.activity===s.actual));
 $('meta-activity').textContent=activities[s.actual];$('meta-subject').textContent='S'+s.subject;$('meta-index').textContent=s.test_index;$('meta-length').textContent=s.features.length;
 charts.forEach(c=>c.dispose());charts=[];setupSignals();pause();drawFrame();syncIndicators();
}
function bindSample(){
  $('sample-select').addEventListener('change',e=>{state.sample=Number(e.target.value);resetPlayback();resetResult();if(state.page==='lab'){charts.forEach(c=>c.dispose());charts=[];setupSignals();$('source-label').textContent=activities[sample().actual];$('source-subject').textContent='S'+sample().subject;updatePrediction();}else updateSignalSample();});
}
function setupSignals(){
  const s=sample();
  for(const [id,prefix] of [['acc','body_acc'],['gyro','body_gyro'],['total','total_acc']]){
    if(!$(id))continue;
    const series=['x','y','z'].map(axis=>s.signals[prefix+'_'+axis]);
    const canvas=$(id), panel=canvas.closest('.chart-panel');
    const chart=signalChart(canvas,series,data.samples.sample_rate_hz);
    const toggles=[...panel.querySelectorAll('[data-axis]')];
    const abort=new AbortController(),opts={signal:abort.signal};
    toggles.forEach((b,j)=>{b.setAttribute('aria-pressed','true');b.addEventListener('click',()=>{const visible=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',String(visible));chart.setAxis(j,visible);},opts);});
    canvas.addEventListener('click',e=>{pause();state.index=chart.indexAt(e.clientX);drawFrame();},opts);
    canvas.addEventListener('pointermove',e=>{if(!state.playing){const i=chart.indexAt(e.clientX);canvas.title=(i/data.samples.sample_rate_hz).toFixed(2)+' s · '+series.map((v,j)=>['X','Y','Z'][j]+' '+v[i].toFixed(3)).join(' / ');}},opts);
    charts.push({draw(i){chart.draw(i);$(id+'-values').textContent=series.map((v,j)=>['X','Y','Z'][j]+' '+v[i].toFixed(3)).join('  ·  ');},dispose(){abort.abort();chart.dispose();}});
  }

}
function bindPlayback(){
  $('play').addEventListener('click',()=>state.playing?pause():play());
  $('restart').addEventListener('click',()=>{pause();state.index=0;drawFrame();});
  $('timeline').addEventListener('input',e=>{pause();state.index=Number(e.target.value);drawFrame();});
  drawFrame();
}
function drawFrame(){
  if(!$('timeline'))return;const duration=state.index/data.samples.sample_rate_hz;
  $('timeline').value=state.index;$('timeline').style.setProperty('--progress',(state.index/127*100)+'%');$('time').textContent=duration.toFixed(2)+' s';
  $('timeline').setAttribute('aria-valuetext',duration.toFixed(2)+' seconds');
  charts.forEach(c=>c.draw(state.index));
  avatar?.draw(state.result?.key===predictionKey(state)?state.result.activity:'STANDING',duration);
}
function pause(){state.playing=false;cancelAnimationFrame(raf);raf=0;if($('play')){$('play').textContent='▶︎';$('play').setAttribute('aria-label','Play recorded window');}}
function play(){
  if(state.index>=127)state.index=0;
  state.playing=true;const start=performance.now()-state.index*20;
  $('play').textContent='Ⅱ';$('play').setAttribute('aria-label','Pause recorded window');
  function tick(now){if(!state.playing||document.hidden){pause();return;}const idx=frameAt((now-start)/1000,data.samples.sample_rate_hz,128);
    if(idx!==state.index){state.index=idx;drawFrame();}
    if(idx>=127){pause();return;}raf=requestAnimationFrame(tick);}
  raf=requestAnimationFrame(tick);
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
reduced.addEventListener('change',()=>{if(reduced.matches)pause();});
function updatePrediction(){
  if(!$('prediction'))return;
  const result=state.result?.key===predictionKey(state)?state.result:null;
  const pred=$('pred-title'),info=$('pred-info'),note=$('pred-note'),button=$('predict');
  button.disabled=state.pending;button.classList.toggle('busy',state.pending);button.textContent=state.pending?'Running inference…':'Run inference';
  pred.dataset.error=state.error?'true':'false';$('prediction').dataset.status=state.pending?'pending':state.error?'error':result?(result.activity===sample().actual?'match':'different'):'idle';
  pred.textContent=state.pending?'Processing…':state.error?'Inference failed':result?activities[result.activity]:'—';
  info.textContent=result&&!state.pending?ms(result.inference_ms)+' · '+(result.activity===sample().actual?'Matches source label':'Differs from source label'):'';
  note.textContent=state.error||'One 561-feature vector; no calibrated probability.';
  $('pose-label').textContent=result?activities[result.activity]+' · model illustration':'Awaiting inference';
  $('avatar').setAttribute('aria-label',result?'Illustrative human figure: '+activities[result.activity]:'Neutral standing illustration');
  if(result&&!reduced.matches)pred.animate([{opacity:.25,transform:'translateY(6px)'},{opacity:1,transform:'translateY(0)'}],{duration:260,easing:'cubic-bezier(.16,1,.3,1)'});
  drawFrame();
}
async function predict(){
  if(state.pending)return;
  pause();const serial=++requestSerial,key=predictionKey(state);
  controller=new AbortController();state.pending=true;state.error=null;state.result=null;updatePrediction();
  try{const response=await api('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features:sample().features,model:state.model,engine:state.engine}),signal:controller.signal});
    if(serial!==requestSerial||key!==predictionKey(state))return;
    if(!activities[response.activity]||response.model!==state.model||response.engine!==state.engine||!Number.isFinite(response.inference_ms))throw new Error('Unexpected prediction response.');
    state.result={...response,key};
  }catch(error){if(serial===requestSerial)state.error=error.name==='TimeoutError'?'Request timed out. Try again.':error.message;}
  finally{if(serial===requestSerial){state.pending=false;controller=null;updatePrediction();}}
}
function bindLab(){
  bindSample();setupSignals();avatar=makeAvatar($('avatar'));cleanup.push(()=>avatar?.dispose());bindPlayback();updatePrediction();
  $('lab-model').addEventListener('change',e=>{state.model=e.target.value;if(!data.health.onnx_models.includes(state.model))state.engine='sklearn';resetResult();updateLabControls();});
  document.querySelectorAll('button[data-engine]').forEach(b=>b.addEventListener('click',()=>{if(['onnx','sklearn'].includes(b.dataset.engine)&&state.engine!==b.dataset.engine){state.engine=b.dataset.engine;resetResult();updateLabControls();}}));
  $('predict').addEventListener('click',predict);
}
function bindSignals(){bindSample();setupSignals();bindPlayback();document.querySelectorAll('[data-activity]').forEach(b=>b.addEventListener('click',()=>{state.sample=data.samples.samples.findIndex(s=>s.actual===b.dataset.activity);resetResult();resetPlayback();updateSignalSample();}));}
function modelsPage(){
 const entries=Object.entries(data.evaluation.selected_models);
 return title('Model comparison','Compare classification quality, artifact size and measured runtime performance.')+
 `<div class="grid2">${entries.map(([key,m])=>{const b=data.benchmark.models[key];return `<section class="panel panel-pad"><div class="compare-title"><h2>${pretty(key)}</h2><span class="tag">${key===data.evaluation.winner?'CV winner':'PCA candidate'}</span></div><div class="metrics-strip" style="grid-template-columns:1fr 1fr">${metric('Test accuracy',pct(m.test.accuracy),'Official split')}${metric('Macro F1',pct(m.test.macro_f1),'Official split')}</div><div class="comparison" style="margin-top:18px"><div class="comparison-heading"><h3>Single-window inference · median</h3><span class="gain">${(b.sklearn.p50_ms/b.onnx.p50_ms).toFixed(1)}× faster ONNX</span></div>${bar('sklearn',b.sklearn.p50_ms,Math.max(...entries.map(([k])=>data.benchmark.models[k].sklearn.p50_ms)),ms(b.sklearn.p50_ms),true)}${bar('ONNX',b.onnx.p50_ms,Math.max(...entries.map(([k])=>data.benchmark.models[k].sklearn.p50_ms)),ms(b.onnx.p50_ms))}<div class="comparison-heading"><h3>Model artifact size</h3><span class="gain">${((1-b.onnx_bytes/b.joblib_bytes)*100).toFixed(0)}% smaller ONNX</span></div>${bar('joblib',b.joblib_bytes,Math.max(...entries.map(([k])=>data.benchmark.models[k].joblib_bytes)),mib(b.joblib_bytes),true)}${bar('ONNX',b.onnx_bytes,Math.max(...entries.map(([k])=>data.benchmark.models[k].joblib_bytes)),mib(b.onnx_bytes))}<div class="data-pair"><span>Internal dimensions</span><strong>${m.features}</strong></div><div class="data-pair"><span>Export label mismatches</span><strong>${b.train_mismatch+b.test_mismatch} / 10,299</strong></div></div></section>`;}).join('')}</div>
 <section class="panel full panel-pad"><div class="section-head"><div><h2>Runtime benchmark details ${help("RSS","Resident set size is process memory sampled after loading and after a batch. It is not peak memory or model-only allocation.")}</h2><p class="sub">600 measured single-window predictions per model and runtime</p></div></div><div class="table-wrap"><table><thead><tr><th>Model</th><th>Runtime</th><th class="num">Median</th><th class="num">P95</th><th class="num">Load RSS</th><th class="num">Post-batch RSS</th></tr></thead><tbody>${entries.flatMap(([key])=>['sklearn','onnx'].map(e=>{const b=data.benchmark.models[key][e];return `<tr><td>${pretty(key)}</td><td>${e}</td><td class="num">${ms(b.p50_ms)}</td><td class="num">${ms(b.p95_ms)}</td><td class="num">${mib(b.rss_loaded_bytes)}</td><td class="num">${mib(b.rss_after_bytes)}</td></tr>`;})).join('')}</tbody></table></div><p class="info-line">Measurements are single-thread CPU observations in the benchmark environment, not API response time. Memory values are process RSS snapshots, not peak model memory. Identical observed labels do not guarantee parity on new inputs.</p></section>`;
}
function evaluationPage(){
 const report=data.evaluation.selected_models[state.evalModel].test,labels=data.evaluation.labels,mat=report.confusion_matrix,norm=normalizedRows(mat);
 return title('Evaluation','Inspect class-level results and subject-level variation on the official test partition.')+
 `<section class="panel panel-pad"><div class="section-head"><div><h2>Evaluation model</h2><p class="sub">Nine test subjects · 2,947 windows</p></div><div style="min-width:min(100%,230px)">${selectModel('eval-model',state.evalModel)}</div></div><div class="metrics-strip" style="margin:0">${metric('Accuracy',pct(report.accuracy),'Official test')}${metric('Macro F1',pct(report.macro_f1),'Equal class weighting')}${metric('Balanced accuracy',pct(report.balanced_accuracy),'Mean class recall')}</div></section>
 <div class="grid2 full"><section class="panel panel-pad"><div class="section-head"><div><h2>Confusion matrix ${help("Confusion matrix","Rows are recorded activities, columns are predicted activities. Diagonal cells are correct; amber cells are misclassifications. Row % divides by actual class support.")}</h2><p class="sub">Actual rows · predicted columns</p></div><div class="seg" role="group" aria-label="Confusion matrix display"><button id="matrix-count" aria-pressed="${!state.normalized}">Count</button><button id="matrix-norm" aria-pressed="${state.normalized}">Row %</button></div></div><div class="table-wrap"><table class="heat" aria-label="Confusion matrix"><thead><tr><th>Actual ↓</th>${labels.map(l=>`<th scope="col" title="${activities[l]}">${shortNames[l]}</th>`).join('')}</tr></thead><tbody>${mat.map((row,i)=>`<tr><th scope="row">${activities[labels[i]]}</th>${row.map((n,j)=>{const intensity=i===j?norm[i][j]*39:n?Math.min(48,14+norm[i][j]*150):0;return `<td class="${i===j?'diag':n?'mistake':''}" ${n?'tabindex="0"':''} data-count="${n}" data-percent="${pct(norm[i][j],1)}" style="background:color-mix(in srgb,var(--${i===j?'accent':'amber'}) ${intensity}%,var(--surface));color:var(--text)" data-help="${activities[labels[i]]} → ${activities[labels[j]]}: ${n} (${pct(norm[i][j],1)})">${state.normalized?pct(norm[i][j],1):n}</td>`;}).join('')}</tr>`).join('')}</tbody></table></div><div class="heat-legend"><span class="heat-correct">Correct</span><span class="heat-error">Error</span><span>Intensity by row share; separate scales</span></div></section>
 <section class="panel panel-pad"><h2>F1 by activity</h2><p class="sub">Class-specific harmonic mean of precision and recall</p><div class="bar-list" style="margin-top:20px">${labels.map(l=>bar(activities[l],report.classification_report[l]['f1-score'])).join('')}</div><p class="info-line">Lower class F1 identifies harder distinctions; aggregate metrics can hide these errors.</p></section></div>
 <div class="grid2 full"><section class="panel panel-pad"><h2>Class metrics</h2><div class="table-wrap" style="margin-top:12px"><table class="compact"><thead><tr><th>Activity</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th></tr></thead><tbody>${labels.map(l=>{const r=report.classification_report[l];return `<tr><td>${activities[l]}</td><td class="num">${pct(r.precision,1)}</td><td class="num">${pct(r.recall,1)}</td><td class="num">${pct(r['f1-score'],1)}</td><td class="num">${r.support}</td></tr>`;}).join('')}</tbody></table></div></section><section class="panel panel-pad"><h2>Subject-level macro F1</h2><div class="bar-list" style="margin-top:18px">${report.per_subject.map(r=>bar('Subject '+r.subject,r.macro_f1,1,pct(r.macro_f1,1))).join('')}</div></section></div>
 <p class="info-line">The official test split was explored during earlier coursework. These are descriptive test metrics, not an independent external validation.</p>`;
}
function bindEvaluation(){$('eval-model').addEventListener('change',e=>{state.evalModel=e.target.value;render('eval-model');});for(const id of ['matrix-count','matrix-norm'])$(id).addEventListener('click',()=>{state.normalized=id==='matrix-norm';for(const key of ['matrix-count','matrix-norm'])$(key).setAttribute('aria-pressed',String(key===id));document.querySelectorAll('.heat td').forEach(cell=>{cell.textContent=state.normalized?cell.dataset.percent:cell.dataset.count;});syncIndicators();});}
function familyDescription(family){
 if(family==='angle')return 'Angles between selected sensor-derived vectors in the UCI HAR feature set; a feature-family sensitivity measurement, not causal importance.';
 const domain=family.startsWith('f')?'Frequency-domain':'Time-domain';
 const signal=family.includes('GravityAcc')?'gravity acceleration':family.includes('Gyro')?'gyroscope angular velocity':'body acceleration';
 return domain+' '+signal+(family.includes('Jerk')?' jerk (rate of change)':'')+(family.includes('Mag')?' magnitude':'')+'. UCI HAR feature family; joint permutation sensitivity is not causal importance.';
}
function featurePage(){
 const d=data.diagnostics.models[state.featureModel],p=data.pca,errors=data.diagnostics.test_errors[state.featureModel],max=Math.max(.001,...d.families.map(x=>Math.abs(x.mean_f1_drop)));
 return title('Feature analysis','Inspect held-out feature-family sensitivity and the fitted PCA compression curve.')+
 `<div class="grid2"><section class="panel panel-pad"><div class="section-head"><div><h2>Feature-family sensitivity ${help("Sensitivity","Mean drop in held-out macro F1 when a feature family is jointly permuted. This measures model sensitivity, not causal importance.")}</h2><p class="sub">Mean macro F1 drop after joint permutation</p></div><div style="min-width:min(100%,210px)">${selectModel('feature-model',state.featureModel)}</div></div><div class="bar-list">${d.families.slice(0,10).map(r=>bar(r.family,Math.abs(r.mean_f1_drop),max,(r.mean_f1_drop*100).toFixed(2)+' pp',r.mean_f1_drop<0,familyDescription(r.family))).join('')}</div><p class="info-line">Top 10 families by signed mean drop. Three development folds, two permutations per family. Not causal or individual explanations.</p></section><section class="panel panel-pad"><div class="section-head"><div><h2>PCA cumulative variance ${help("PCA","Principal component analysis learns a lower-dimensional linear representation of training features. The plotted variance is not prediction accuracy.")}</h2><p class="sub">Fitted RBF SVM + PCA pipeline</p></div><span class="tag">Training only</span></div><canvas id="pca" class="pca-canvas" role="img" aria-label="Cumulative explained variance curve for retained PCA components"></canvas><div class="metrics-strip" style="grid-template-columns:1fr 1fr;margin-top:7px">${metric('Components',String(p.components),p.input_features+' input features')}${metric('Variance retained',pct(p.cumulative_variance.at(-1)),'95% threshold')}</div><p class="info-line">The API still requires all 561 ordered features; PCA transforms them inside the pipeline.</p></section></div>
 <section class="panel full panel-pad"><div class="section-head"><div><h2>Most frequent classification errors ${help("Classification errors","These pairs count actual-to-predicted mistakes on the official test partition.")}</h2><p class="sub">${errors.errors} misclassified windows out of ${errors.windows}</p></div></div><div class="table-wrap"><table><thead><tr><th>Actual</th><th>Predicted</th><th class="num">Windows</th></tr></thead><tbody>${errors.confusions.map(r=>`<tr><td>${activities[r.actual]}</td><td>${activities[r.predicted]}</td><td class="num error-value"><span class="error-bar" style="--share:${100*r.count/Math.max(1,...errors.confusions.map(c=>c.count))}%"></span><span>${r.count}</span></td></tr>`).join('')}</tbody></table></div></section>`;
}
function bindFeatures(){$('feature-model').addEventListener('change',e=>{state.featureModel=e.target.value;render('feature-model');});const chart=pcaChart($('pca'),data.pca.cumulative_variance);charts.push(chart);}
function experimentsPage(){
 const e=data.evaluation, rank=state.phase==='development'?e.development:e.nested[Number(state.phase)].inner_ranking;
 return title('Experiments','Compare recorded model selection results without using test labels for ranking.')+
 `<div class="metrics-strip" style="margin-top:0">${metric('Nested OOF macro F1',pct(e.nested_oof.macro_f1),'3 outer subject-disjoint folds')}${metric('Candidate configurations',String(e.development.length),'Fixed search space')}${metric('Training subjects',String(e.dataset.train_subjects),'7,352 windows')}</div>
 <section class="panel panel-pad full"><div class="section-head"><div><h2>Candidate search ${help("Development search","Candidate ranking uses validation macro F1 within the training partition; the official test labels are not used to rank candidates.")}</h2><p class="sub">Ranked by mean validation macro F1</p></div><div><label class="control-label" for="phase">Search phase</label><select id="phase" class="select"><option value="development" ${state.phase==='development'?'selected':''}>Final development · 5 folds</option>${e.nested.map((r,i)=>`<option value="${i}" ${state.phase===String(i)?'selected':''}>Outer fold ${r.outer_fold} · inner search</option>`).join('')}</select></div></div>
 <div class="table-wrap"><table><thead><tr><th>Candidate</th><th class="num">Macro F1</th><th class="num">Std. dev.</th><th class="num">Accuracy</th><th class="num">Mean fit time</th></tr></thead><tbody>${rank.map((r,i)=>`<tr><td class="${i===0?'em':''}">${esc(pretty(r.candidate))}</td><td class="num">${pct(r.macro_f1)}</td><td class="num">${pct(r.f1_std,2)}</td><td class="num">${pct(r.accuracy)}</td><td class="num">${r.mean_fit_seconds.toFixed(2)} s</td></tr>`).join('')}</tbody></table></div></section>
 <section class="panel panel-pad full"><h2>Outer fold results ${help("Outer folds","Outer validation subjects are held out from every inner search and training step in that fold.")}</h2><div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Fold</th><th>Selected candidate</th><th class="num">Held-out F1</th><th>Validation subjects</th></tr></thead><tbody>${e.nested.map(r=>`<tr><td>${r.outer_fold}</td><td>${esc(pretty(r.winner))}</td><td class="num">${pct(r.outer_macro_f1)}</td><td>${r.validation_subjects.join(', ')}</td></tr>`).join('')}</tbody></table></div><p class="info-line">Every preprocessing transformation is fitted within its training fold. The same evaluation evidence can be imported into local MLflow.</p></section>`;
}
function bindExperiments(){$('phase').addEventListener('change',e=>{state.phase=e.target.value;render('phase');});}
async function boot(){
  health.dataset.state='';health.innerHTML='<i></i> Connecting';content.innerHTML='<div class="initial"><p>Connecting to the local inference service…</p></div>';
  try{
    const [h,s,e,d,b,p]=await Promise.all(['/health','/samples','/evaluation','/diagnostics','/benchmark','/pca'].map(path=>api(path)));
    data={health:h,samples:s,evaluation:e,diagnostics:d,benchmark:b,pca:p};
    if(!s.samples.length||!e.winner||!h.models.includes(e.winner))throw new Error('Incomplete model evidence.');
    state.model=e.winner;state.evalModel=e.winner;state.featureModel=e.winner;state.engine=h.onnx_models.includes(state.model)?'onnx':'sklearn';
    health.dataset.state='ready';health.innerHTML='<i></i> API ready';route();
  }catch(error){data=null;health.dataset.state='error';health.innerHTML='<i></i> API unavailable';content.innerHTML='<div class="initial"><div class="error"><h2>Unable to load the workbench</h2><p>'+esc(error.message)+'</p><button id="retry" class="primary">Retry connection</button></div></div>';$('retry').addEventListener('click',boot);}
}
boot();
