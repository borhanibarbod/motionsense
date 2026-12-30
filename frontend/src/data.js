export const activities = {LAYING:'Lying down', SITTING:'Sitting', STANDING:'Standing', WALKING:'Walking', WALKING_DOWNSTAIRS:'Downstairs', WALKING_UPSTAIRS:'Upstairs'};
export const modelNames = {poly_c01:'Polynomial SVM',rbf_pca95:'RBF SVM + PCA'};
export const pageNames={lab:'Activity lab',signals:'Signals',models:'Models',evaluation:'Evaluation',features:'Feature analysis',experiments:'Experiments'};
export const shortNames={LAYING:'Lie',SITTING:'Sit',STANDING:'Stand',WALKING:'Walk',WALKING_DOWNSTAIRS:'Down',WALKING_UPSTAIRS:'Up'};
export const pct=(n,d=2)=>(n*100).toFixed(d)+'%';
export const mib=n=>(n/1048576).toFixed(2)+' MiB';
export const ms=n=>n.toFixed(3)+' ms';
export const pretty=s=>modelNames[s]||s.replaceAll('_',' ');
export const escapeHTML=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export function normalizedRows(matrix){return matrix.map(row=>{const sum=row.reduce((a,b)=>a+b,0);return row.map(n=>sum?n/sum:0);});}
export function frameAt(time,rate,length){return Math.max(0,Math.min(length-1,Math.round(time*rate)));}
export function predictionKey(state){return [state.sample,state.model,state.engine].join('|');}
