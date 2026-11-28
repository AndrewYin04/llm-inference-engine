(function (root) {
  'use strict';
  function phaseAt(request, time) {
    if (time >= request.total_ms) return 'completed';
    if (time >= request.ttft_ms) return 'active';
    if (time >= request.queue_ms) return 'prefill';
    return 'queued';
  }
  function outputCount(request) {
    return request.output_token_count ?? request.output_tokens.length;
  }
  function batchCapacity(generation) {
    return generation.summary.batch_size ?? generation.requests.length;
  }
  function fixedGroups(requests, capacity) {
    const groups = [];
    for (let i = 0; i < requests.length; i += capacity) {
      const members = requests.slice(i, i + capacity);
      groups.push({
        members,
        start: members[0].queue_ms,
        end: Math.max(...members.map(request => request.total_ms)),
      });
    }
    return groups;
  }
  function idleWindow(groups, capacity) {
    for (const group of groups.slice(0, -1)) {
      const finishes = group.members.map(request => request.total_ms).sort((a, b) => a - b);
      const minimumFree = Math.ceil(capacity / 2);
      const start = finishes[minimumFree - 1];
      if (group.members.length === capacity && start < group.end) {
        return { start, end: group.end, minimumFree, snapshot: (start + group.end) / 2 };
      }
    }
    return null;
  }
  function replayStats(requests, time) {
    const phases = requests.map(r => phaseAt(r, time));
    return {
      completed: phases.filter(p => p === 'completed').length,
      active: phases.filter(p => p === 'prefill' || p === 'active').length,
      queued: phases.filter(p => p === 'queued').length,
      recordedTokensCompleted: requests.reduce((n, r) => n + (phaseAt(r, time) === 'completed' ? outputCount(r) : 0), 0),
    };
  }
  function simulate(budgets, capacity, continuous, steps) {
    if (!Array.isArray(budgets) || !budgets.length || budgets.some(x => !Number.isInteger(x) || x < 1)) throw Error('Invalid request budgets');
    if (!Number.isInteger(capacity) || capacity < 1 || capacity > 16 || !Number.isInteger(steps) || steps < 0) throw Error('Invalid simulator parameters');
    const slots = Array(capacity).fill(null), progress = budgets.map(() => 0), completed = [], admissions = [];
    let next = 0;
    function fill(iteration) {
      for (let slot = 0; slot < capacity && next < budgets.length; slot++) {
        if (slots[slot] === null) { slots[slot] = next; admissions.push({id: next, slot, iteration}); next++; }
      }
    }
    fill(0);
    let finishStep = null;
    for (let step = 1; step <= steps; step++) {
      if (continuous || slots.every(id => id === null)) fill(step);
      for (let slot = 0; slot < capacity; slot++) {
        const id = slots[slot];
        if (id !== null && ++progress[id] === budgets[id]) { completed.push(id); slots[slot] = null; }
      }
      if (completed.length === budgets.length) { finishStep = step; break; }
    }
    return { slots, progress, completed, admissions, waiting: budgets.slice(next).map((_, i) => next + i), finishStep };
  }
  function makespan(budgets, capacity, continuous) {
    return simulate(budgets, capacity, continuous, budgets.reduce((a,b) => a+b, 0)).finishStep;
  }
  function validateBundle(bundle) {
    const fail = () => { throw Error('This file is not a compatible Observatory replay bundle.'); };
    if (!bundle || bundle.schema_version !== 1 || !bundle.generation || !bundle.attention) fail();
    const g = bundle.generation, a = bundle.attention;
    const strings = (obj, keys) => obj && keys.every(k => typeof obj[k] === 'string' && obj[k].length < 100000);
    if (!strings(g, ['operator','branch','evidence_commit','tested_source','cache_layout','model','precision','source_url']) ||
        !Array.isArray(g.notes) || g.notes.some(n=>typeof n!=='string') ||
        (g.reference && (!Number.isInteger(g.reference.greedy_matches) || !Number.isInteger(g.reference.comparisons))) ||
        !strings(a,['operator','branch','tested_commit','cache_layout','toolchain','source_url','memcheck']) ||
        !Array.isArray(a.notes) || a.notes.some(n=>typeof n!=='string')) fail();
    if (!Array.isArray(g.requests) || !g.requests.length || g.requests.length > 256 || !g.summary) fail();
    if (!Number.isFinite(g.summary.elapsed_ms) || g.summary.elapsed_ms <= 0 || !Number.isFinite(g.summary.tokens_per_second) || g.summary.tokens_per_second < 0 || typeof g.summary.device !== 'string') fail();
    const capacity = g.summary.batch_size;
    if (capacity !== undefined && (!Number.isInteger(capacity) || capacity < 1 || capacity > 16)) fail();
    const ids = new Set();
    for (const r of g.requests) {
      if (!r) fail();
      const timedOnly = r.output_tokens === undefined;
      if (!Number.isSafeInteger(r.id) || ids.has(r.id) ||
          !Number.isFinite(r.queue_ms) || !Number.isFinite(r.ttft_ms) || !Number.isFinite(r.total_ms) ||
          r.queue_ms < 0 || r.ttft_ms < r.queue_ms || r.total_ms < r.ttft_ms ||
          r.total_ms > g.summary.elapsed_ms + 1 || !Number.isFinite(r.prefill_ms) || r.prefill_ms < 0) fail();
      if (timedOnly) {
        if (!Number.isSafeInteger(r.output_token_count) || r.output_token_count < 0) fail();
      } else if (!Array.isArray(r.output_tokens) || r.output_tokens.length > 2048 ||
                 r.output_tokens.some(n => !Number.isSafeInteger(n) || n < 0) ||
                 !Number.isInteger(r.max_new_tokens) || r.max_new_tokens < 1 ||
                 r.output_tokens.length > r.max_new_tokens ||
                 (r.output_token_count !== undefined && r.output_token_count !== r.output_tokens.length) ||
                 !strings(r, ['prompt', 'text', 'finish_reason'])) fail();
      ids.add(r.id);
    }
    if (bundle.text_sample) {
      const sample = bundle.text_sample;
      if (!strings(sample, ['source_url']) || !Array.isArray(sample.requests) ||
          sample.requests.length > 256 || sample.requests.some(r =>
            !r || !Number.isSafeInteger(r.id) || !Number.isSafeInteger(r.output_token_count) ||
            r.output_token_count < 0 || !strings(r, ['prompt', 'text', 'finish_reason']))) fail();
    }
    if (!a.report || !strings(a.report,['device','status']) || !Number.isInteger(a.report.iterations) || a.report.iterations < 1 || !Number.isInteger(a.report.warmup_iterations) || a.report.warmup_iterations < 0) fail();
    const cases = a.report.cases;
    if (!Array.isArray(cases) || !cases.length || cases.length > 256) fail();
    for (const c of cases) {
      if (typeof c.case !== 'string' || !Number.isInteger(c.batch_size) || c.batch_size < 1 || c.batch_size > 16 ||
          !Array.isArray(c.slots) || c.slots.length !== c.batch_size || new Set(c.slots).size !== c.batch_size || c.slots.some(n=>!Number.isInteger(n)||n<0||n>15) ||
          !Number.isInteger(c.layer) || c.layer < 0 || c.layer > 15 || typeof c.status !== 'string' ||
          !Array.isArray(c.context_lengths) || c.context_lengths.length !== c.batch_size ||
          c.context_lengths.some(n => !Number.isInteger(n) || n < 1 || n > 2048) ||
          !Number.isFinite(c.attention_us) || c.attention_us < 0 || !Number.isFinite(c.kv_append_us) || c.kv_append_us < 0 ||
          !Number.isFinite(c.max_absolute_error) || !Number.isInteger(c.cache_mismatches) || !Number.isInteger(c.outside_tolerance)) fail();
    }
    return bundle;
  }
  const api = { phaseAt, outputCount, batchCapacity, fixedGroups, idleWindow, replayStats, simulate, makespan, validateBundle };
  root.ObservatoryCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
