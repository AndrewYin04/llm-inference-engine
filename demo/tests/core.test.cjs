'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const C = require('../dist/core.js');
const bundle = require('../dist/replay-bundle.json');

test('committed evidence remains internally consistent', () => {
  assert.equal(C.validateBundle(bundle), bundle);
  assert.equal(bundle.generation.requests.length, 2);
  assert.equal(bundle.generation.requests.reduce((n,r)=>n+r.output_tokens.length,0),72);
  assert.equal(bundle.generation.summary.output_tokens,72);
  assert.equal(bundle.attention.report.cases.length,6);
  assert.ok(bundle.attention.report.cases.every(c=>c.status==='passed' && c.cache_mismatches===0 && c.outside_tolerance===0));
});
test('replay uses recorded phase boundaries and completion-only output', () => {
  const r = bundle.generation.requests[0];
  assert.equal(C.phaseAt(r,0),'queued');
  assert.equal(C.phaseAt(r,r.queue_ms),'prefill');
  assert.equal(C.phaseAt(r,r.ttft_ms),'active');
  assert.equal(C.phaseAt(r,r.total_ms),'completed');
  assert.equal(C.replayStats(bundle.generation.requests,r.total_ms-.0001).recordedTokensCompleted,0);
  assert.equal(C.replayStats(bundle.generation.requests,r.total_ms).recordedTokensCompleted,8);
  assert.deepEqual(C.replayStats(bundle.generation.requests,bundle.generation.summary.elapsed_ms),{completed:2,active:0,queued:0,recordedTokensCompleted:72});
});
test('continuous replacement occurs at the next iteration boundary', () => {
  const budgets=[1,4,2];
  assert.deepEqual(C.simulate(budgets,2,true,1).slots,[null,1]);
  const continuous=C.simulate(budgets,2,true,2), fixed=C.simulate(budgets,2,false,2);
  assert.deepEqual(continuous.slots,[2,1]);
  assert.deepEqual(fixed.slots,[null,1]);
  assert.equal(continuous.admissions.find(a=>a.id===2).iteration,2);
  assert.equal(C.makespan(budgets,2,true),4);
  assert.equal(C.makespan(budgets,2,false),6);
});
test('equal-length requests show no artificial continuous benefit',()=>{
  for(const capacity of [2,4,8])assert.equal(C.makespan(Array(12).fill(4),capacity,true),C.makespan(Array(12).fill(4),capacity,false));
});
test('both policies conserve requests, token budgets and slot capacity',()=>{
  const budgets=[2,9,4,3,7,2,5,3,8,2,6,4];
  for(const capacity of [1,2,4,8,16])for(const continuous of [false,true]){
    const end=C.makespan(budgets,capacity,continuous);
    for(let step=0;step<=end;step++){
      const s=C.simulate(budgets,capacity,continuous,step),active=s.slots.filter(x=>x!==null);
      assert.equal(new Set(active).size,active.length);
      assert.equal(new Set([...active,...s.completed,...s.waiting]).size,budgets.length);
      assert.equal(active.length+s.completed.length+s.waiting.length,budgets.length);
      s.progress.forEach((n,i)=>assert.ok(n>=0&&n<=budgets[i]));
    }
    const final=C.simulate(budgets,capacity,continuous,end+10);
    assert.deepEqual(final.progress,budgets);
    assert.equal(final.completed.length,budgets.length);
    assert.equal(final.admissions.length,budgets.length);
  }
});
test('invalid inputs are rejected before playback',()=>{
  for(const mutate of [b=>b.schema_version=9,b=>b.generation.requests[0].total_ms=-1,b=>b.generation.requests[0].ttft_ms=NaN,b=>b.generation.requests[1].id=1,b=>b.attention.report.cases[0].context_lengths=[9999],b=>delete b.attention.report.cases[0].slots]){
    const b=structuredClone(bundle);mutate(b);assert.throws(()=>C.validateBundle(b));
  }
  assert.throws(()=>C.simulate([0,2],2,true,1));assert.throws(()=>C.simulate([1],0,true,1));
});
