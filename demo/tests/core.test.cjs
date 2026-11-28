'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const C = require('../dist/core.js');
const bundle = require('../dist/replay-bundle.json');

test('committed evidence remains internally consistent', () => {
  assert.equal(C.validateBundle(bundle), bundle);
  assert.equal(bundle.generation.requests.length, 8);
  assert.equal(bundle.generation.requests.reduce((n,r)=>n+C.outputCount(r),0),544);
  assert.equal(bundle.generation.summary.output_tokens,544);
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
  assert.deepEqual(C.replayStats(bundle.generation.requests,bundle.generation.summary.elapsed_ms),{completed:8,active:0,queued:0,recordedTokensCompleted:544});
});
test('four slots are shared by two fixed groups with a recorded idle interval', () => {
  const generation = bundle.generation;
  const capacity = C.batchCapacity(generation);
  const groups = C.fixedGroups(generation.requests, capacity);
  assert.equal(capacity, 4);
  assert.deepEqual(groups.map(g => g.members.map(r => r.id)), [[1,2,3,4],[5,6,7,8]]);
  const idle = C.idleWindow(groups, capacity);
  assert.equal(idle.start, 82.79);
  assert.equal(idle.end, 550.77);
  assert.equal(idle.minimumFree, 2);
  assert.deepEqual(C.replayStats(generation.requests, idle.snapshot),
    {completed:2,active:2,queued:4,recordedTokensCompleted:16});
  assert.equal(C.replayStats(generation.requests, groups[1].start).active, 1);
  const budgets = generation.requests.map(C.outputCount);
  assert.deepEqual(C.simulate(budgets, capacity, false, 9).slots, [null, 1, null, 3]);
  assert.deepEqual(C.simulate(budgets, capacity, true, 9).slots, [4, 1, 5, 3]);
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
test('measured bundle: four replays of the same 64-request workload', () => {
  const m = bundle.measured;
  assert.ok(m, 'bundle was built with --gh200');
  assert.equal(m.replays.length, 4);
  for (const policy of ['fixed', 'continuous']) for (const engine of ['original', 'optimized']) {
    const r = C.findReplay(m, policy, engine);
    assert.ok(r, policy + '/' + engine);
    assert.equal(r.requests.length, r.summary.requests);
    assert.equal(r.requests.reduce((n, q) => n + q.output_token_count, 0), r.summary.output_tokens);
    assert.equal(r.summary.output_tokens, m.provenance.workload.output_tokens);
    assert.equal(r.summary.batch_size, 16);
  }
  for (const engine of ['original', 'optimized']) {
    const ratios = C.policyRatios(C.findReplay(m, 'fixed', engine), C.findReplay(m, 'continuous', engine));
    assert.ok(ratios.throughput > 1 && ratios.p95_latency < 1 && ratios.decode_steps < 1, engine);
  }
});
test('reconstructed slots never overlap and respect capacity', () => {
  for (const r of bundle.measured.replays) {
    const {assignments, peak} = C.reconstructSlots(r.requests, r.summary.batch_size);
    assert.ok(peak <= r.summary.batch_size);
    assert.equal(assignments.length, r.requests.length);
    const bySlot = new Map();
    for (const a of assignments) { assert.ok(a.slot >= 0 && a.slot < r.summary.batch_size); (bySlot.get(a.slot) || bySlot.set(a.slot, []).get(a.slot)).push(a); }
    for (const list of bySlot.values()) {
      list.sort((x, y) => x.start - y.start);
      for (let i = 1; i < list.length; i++) assert.ok(list[i].start >= list[i - 1].end, r.key + ' slot overlap');
    }
    // At each admission the slot chosen is the lowest one free at that instant.
    for (const a of assignments) {
      const busy = new Set(assignments.filter(b => b !== a && b.start <= a.start && b.end > a.start && (b.start < a.start || b.id < a.id)).map(b => b.slot));
      let lowest = 0; while (busy.has(lowest)) lowest++;
      assert.equal(a.slot, lowest, r.key + ' request ' + a.id);
    }
  }
});
test('slot reconstruction: lowest free slot, finish before admit at equal times, capacity enforced', () => {
  const req = (id, admitted_ms, finished_ms) => ({id, arrival_ms: 0, admitted_ms, first_token_ms: admitted_ms, finished_ms, output_token_count: 1});
  const rs = [req(0, 0, 10), req(1, 0, 5), req(2, 5, 20), req(3, 10, 12)];
  assert.deepEqual(C.reconstructSlots(rs, 2).assignments.map(a => a.slot), [0, 1, 1, 0]);
  assert.equal(C.reconstructSlots(rs, 2).peak, 2);
  assert.throws(() => C.reconstructSlots([req(0, 0, 10), req(1, 1, 10), req(2, 2, 10)], 2));
  const st = C.measuredStats(rs, 5);
  assert.deepEqual([st.queued, st.inSlots, st.completed], [1, 2, 1]);
});
test('ladder GEMM comparison picks rows that differ only in the GEMM', () => {
  const rows = [{config: 'continuous-naive', tokens_per_second: 1}, {config: '+cublaslt', tokens_per_second: 5}, {config: '+cuda-graphs', tokens_per_second: 7}, {config: 'custom-gemm', tokens_per_second: 3}, {config: 'preset-optimized', tokens_per_second: 7}];
  const g = C.gemmComparison(rows);
  assert.equal(g.cublaslt.config, '+cuda-graphs'); assert.equal(g.winner, 'cublaslt');
  const cumulative = C.gemmComparison([{config: '+cublaslt', tokens_per_second: 5}, {config: '+custom-gemm', tokens_per_second: 9}]);
  assert.equal(cumulative.winner, 'custom');
  assert.equal(C.gemmComparison([{config: '+cublaslt', tokens_per_second: 1}]), null);
  const devices = Object.fromEntries(bundle.measured.ladders.map(l => [l.key, C.gemmComparison(l.rows)?.winner]));
  if (devices.gh200 && devices.turing) assert.notEqual(devices.gh200, devices.turing);
});
test('invalid measured data is rejected', () => {
  for (const mutate of [
    b => { b.measured.replays[0].requests[0].finished_ms = -1; },
    b => { b.measured.replays[0].requests[0].first_token_ms = b.measured.replays[0].requests[0].admitted_ms - 1; },
    b => { b.measured.replays[1].summary.batch_size = 2; },
    b => { b.measured.replays[0].policy = 'other'; },
    b => { b.measured.ladders[0].rows[0].tokens_per_second = NaN; },
    b => { b.schema_version = 1; },
  ]) { const b = structuredClone(bundle); mutate(b); assert.throws(() => C.validateBundle(b)); }
  const legacy = structuredClone(bundle); delete legacy.measured; delete legacy.fixture; legacy.schema_version = 1;
  assert.equal(C.validateBundle(legacy), legacy);
});
test('attention fixture: both kernels pass every case on the GH200', () => {
  const f = bundle.fixture;
  assert.ok(f, 'bundle includes the attention fixture');
  assert.equal(f.reports.naive.kernel, 'naive');
  assert.equal(f.reports.fast.kernel, 'fast');
  assert.deepEqual(C.fixtureSummary(f), {runs: 12, passed: 12, cacheMismatches: 0, outsideTolerance: 0});
  const rows = C.fixtureCases(f);
  assert.deepEqual(rows.map(r => r.case), bundle.attention.report.cases.map(c => c.case));
  for (const r of rows) {
    assert.equal(r.naive.case, r.fast.case);
    assert.equal(r.speedup, r.naive.attention_us / r.fast.attention_us);
    assert.ok(r.speedup > 1, r.case);
  }
  const longest = rows.find(r => r.case === 'single-2047');
  assert.ok(longest.speedup > 40 && longest.speedup < 42);
});
test('invalid fixture data is rejected', () => {
  for (const mutate of [
    b => { b.fixture.reports.fast.kernel = 'naive'; },
    b => { b.fixture.reports.fast.cases.pop(); },
    b => { b.fixture.reports.naive.cases[0].attention_us = -1; },
    b => { b.fixture.reports.fast.cases[1].case = 'other'; },
    b => { delete b.fixture.reports.fast; },
  ]) { const b = structuredClone(bundle); mutate(b); assert.throws(() => C.validateBundle(b)); }
});
