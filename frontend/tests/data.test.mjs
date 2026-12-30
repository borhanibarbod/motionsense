import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizedRows, frameAt, predictionKey, escapeHTML} from '../src/data.js';
import {joints} from '../src/pose.js';
test('row normalization is independent of class support',()=>{
  assert.deepEqual(normalizedRows([[3,1],[0,0]]),[[.75,.25],[0,0]]);
});
test('playback is bounded to recorded frames',()=>{
  assert.equal(frameAt(-1,50,128),0);assert.equal(frameAt(1.28,50,128),64);assert.equal(frameAt(9,50,128),127);
});
test('request identity includes sample, model and runtime',()=>{
  const a={sample:0,model:'poly_c01',engine:'onnx'};
  assert.notEqual(predictionKey(a),predictionKey({...a,engine:'sklearn'}));
  assert.notEqual(predictionKey(a),predictionKey({...a,sample:1}));
});
test('escaped values cannot inject markup',()=>assert.equal(escapeHTML('<img "x">'),'&lt;img &quot;x&quot;&gt;'));
test('all activity illustrations produce finite coordinates',()=>{
 for(const activity of ['LAYING','SITTING','STANDING','WALKING','WALKING_DOWNSTAIRS','WALKING_UPSTAIRS']){
  const pos=joints(activity,1.5);
  assert.equal(Object.keys(pos).length,17);
  assert.ok(Object.values(pos).flat().every(Number.isFinite));
 }
 assert.notDeepEqual(joints('WALKING',0),joints('WALKING',.2));
 assert.deepEqual(joints('STANDING',0),joints('STANDING',.2));
});
