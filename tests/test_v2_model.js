'use strict';
const assert=require('node:assert/strict');
const {predictV2,poissonBins,outcomeProbabilities}=require('../model_v2');
const history=[];
for(let i=0;i<36;i++){
  const date=new Date(Date.UTC(2026,0,1+i*7)).toISOString().slice(0,10);
  history.push({date,home:i%2?'A':'B',away:i%2?'B':'A',home_goals:i%3===0?2:1,away_goals:i%4===0?1:0});
}
const fixture={date:'2026-12-20',home:'A',away:'B'};
const p=predictV2(history,fixture);
for(const key of ['1','0','2']) assert.ok(Number.isFinite(p.probabilities[key])&&p.probabilities[key]>=0);
assert.ok(Math.abs(Object.values(p.probabilities).reduce((a,b)=>a+b,0)-1)<1e-10);
for(const bins of [p.homeGoalProbabilities,p.awayGoalProbabilities]) {
  assert.equal(bins.length,4); assert.ok(Math.abs(bins.reduce((a,b)=>a+b,0)-1)<1e-10);
}
assert.equal(p.trainingMatches,36);
const sameDay=[...history,{date:fixture.date,home:'A',away:'B',home_goals:9,away_goals:0}];
assert.equal(predictV2(sameDay,fixture).trainingMatches,36);
const future=[...history,{date:'2027-01-01',home:'A',away:'B',home_goals:9,away_goals:0}];
assert.equal(predictV2(future,fixture).trainingMatches,36);
assert.equal(predictV2([],fixture).trainingMatches,0);
assert.ok(Math.abs(poissonBins(1.4).reduce((a,b)=>a+b,0)-1)<1e-10);
assert.ok(Math.abs(Object.values(outcomeProbabilities(1.3,1.1)).reduce((a,b)=>a+b,0)-1)<1e-10);
assert.throws(()=>predictV2(history,{home:'A',away:'B'}),/fixture requires/);
assert.throws(()=>predictV2(history,fixture,{penalty:-1}),/penalty/);
console.log('V2 model tests passed');
