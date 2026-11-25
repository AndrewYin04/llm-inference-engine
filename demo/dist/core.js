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

  // The engine logs admission and finish times, not slot numbers. Rebuild a
  // deterministic assignment: at each admission the request takes the lowest
  // free slot; a slot frees at its request's finish. At equal times, finishes
  // are processed before admissions, and admissions go in request-id order.
  function reconstructSlots(requests, capacity) {
    if (!Number.isInteger(capacity) || capacity < 1) throw Error('Invalid slot capacity');
    const events = [];
    for (const r of requests) {
      events.push({ t: r.admitted_ms, kind: 1, r });
      events.push({ t: r.finished_ms, kind: 0, r });
    }
    events.sort((a, b) => a.t - b.t || a.kind - b.kind || a.r.id - b.r.id);
    const free = Array.from({ length: capacity }, (_, i) => i), slotOf = new Map();
    let peak = 0;
    for (const e of events) {
      if (e.kind === 0) {
        if (!slotOf.has(e.r.id)) throw Error('Request finishes before admission');
        free.push(slotOf.get(e.r.id)); free.sort((a, b) => a - b);
      } else {
        if (!free.length) throw Error('More requests in flight than slots');
        slotOf.set(e.r.id, free.shift());
        peak = Math.max(peak, capacity - free.length);
      }
    }
    return { assignments: requests.map(r => ({ id: r.id, slot: slotOf.get(r.id), start: r.admitted_ms, end: r.finished_ms })), peak };
  }
  function measuredPhaseAt(r, time) {
    if (time >= r.finished_ms) return 'completed';
    if (time >= r.first_token_ms) return 'active';
    if (time >= r.admitted_ms) return 'prefill';
    return 'queued';
  }
  function measuredStats(requests, time) {
    const out = { queued: 0, prefill: 0, active: 0, completed: 0, inSlots: 0, tokensCompleted: 0 };
    for (const r of requests) {
      const p = measuredPhaseAt(r, time);
      out[p]++;
      if (p === 'completed') out.tokensCompleted += r.output_token_count;
    }
    out.inSlots = out.prefill + out.active;
    return out;
  }
  function ratio(numerator, denominator) {
    return Number.isFinite(numerator) && Number.isFinite(denominator) && denominator > 0 ? numerator / denominator : null;
  }
  // Fixed-vs-continuous ratios for one engine. Values above 1 favor continuous
  // for throughput; values below 1 favor continuous for latency and steps.
  function policyRatios(fixed, continuous) {
    const f = fixed.summary, c = continuous.summary;
    return {
      throughput: ratio(c.tokens_per_second, f.tokens_per_second),
      p95_latency: ratio(c.p95_total_ms, f.p95_total_ms),
      p95_ttft: ratio(c.p95_ttft_ms, f.p95_ttft_ms),
      decode_steps: ratio(c.decode_steps, f.decode_steps),
      occupancy: ratio(c.slot_occupancy, f.slot_occupancy),
    };
  }
  function findReplay(measured, policy, engine) {
    return measured.replays.find(r => r.policy === policy && r.engine === engine) || null;
  }
  // cuBLASLt versus the custom weight-streaming GEMM, as two ladder rows that
  // differ only in the GEMM. `+custom-gemm` replaces cuBLASLt in the row above
  // it; `custom-gemm` swaps it into the last cumulative ("+") row before it.
  function gemmComparison(rows) {
    const lt = rows.findIndex(r => r.config === '+cublaslt');
    const i = rows.findIndex(r => r.config === '+custom-gemm' || r.config === 'custom-gemm');
    if (lt < 0 || i <= lt) return null;
    let base = i - 1;
    if (!rows[i].config.startsWith('+')) while (base > lt && !rows[base].config.startsWith('+')) base--;
    const cublaslt = rows[base], custom = rows[i];
    return { cublaslt, custom, winner: custom.tokens_per_second > cublaslt.tokens_per_second ? 'custom' : 'cublaslt' };
  }
  function validateMeasured(m, fail) {
    const str = (v, max = 100000) => typeof v === 'string' && v.length < max;
    const num = v => Number.isFinite(v) && v >= 0;
    if (!m || !m.provenance || !str(m.provenance.run) || !str(m.provenance.device) || !Array.isArray(m.notes) || m.notes.some(n => !str(n))) fail();
    if (!Array.isArray(m.replays) || m.replays.length < 1 || m.replays.length > 8) fail();
    for (const policy of ['fixed', 'continuous']) for (const engine of ['original', 'optimized'])
      if (m.replays.filter(r => r.policy === policy && r.engine === engine).length > 1) fail();
    for (const rp of m.replays) {
      if (!rp || !['fixed', 'continuous'].includes(rp.policy) || !['original', 'optimized'].includes(rp.engine) || !str(rp.config, 200) || !rp.summary) fail();
      const s = rp.summary;
      if (!Number.isInteger(s.batch_size) || s.batch_size < 1 || s.batch_size > 16 || !num(s.elapsed_ms) || s.elapsed_ms <= 0 ||
          !['tokens_per_second', 'p95_total_ms', 'p95_ttft_ms', 'slot_occupancy'].every(k => num(s[k])) ||
          !Number.isInteger(s.decode_steps) || s.decode_steps < 0 || !str(s.device, 200)) fail();
      if (!Array.isArray(rp.requests) || !rp.requests.length || rp.requests.length > 256) fail();
      const ids = new Set();
      for (const r of rp.requests) {
        if (!r || !Number.isSafeInteger(r.id) || ids.has(r.id) || !Number.isSafeInteger(r.output_token_count) || r.output_token_count < 0 ||
            !['arrival_ms', 'admitted_ms', 'first_token_ms', 'finished_ms'].every(k => num(r[k])) ||
            r.admitted_ms < r.arrival_ms || r.first_token_ms < r.admitted_ms || r.finished_ms < r.first_token_ms ||
            r.finished_ms > s.elapsed_ms + 1) fail();
        ids.add(r.id);
      }
      try { reconstructSlots(rp.requests, s.batch_size); } catch { fail(); }
    }
    if (!Array.isArray(m.ladders) || m.ladders.length > 8) fail();
    for (const l of m.ladders) {
      if (!l || !str(l.key, 50) || !str(l.label, 100) || !str(l.device, 200) || !Array.isArray(l.rows) || !l.rows.length || l.rows.length > 64) fail();
      if (l.rows.some(r => !r || !str(r.config, 200) || !str(r.change, 500) || !num(r.tokens_per_second) || !Number.isInteger(r.slots))) fail();
    }
    if (m.load !== undefined && (!Array.isArray(m.load) || m.load.length > 64 || m.load.some(r => !r || !num(r.load) || !['fixed', 'continuous'].includes(r.policy) ||
        !['tokens_per_second', 'p50_latency_s', 'p95_latency_s', 'p95_ttft_s'].every(k => num(r[k]))))) fail();
    const k = m.kernel_bench;
    if (k !== undefined && (!k || !str(k.device, 200) || !str(k.timing) || !Array.isArray(k.rows) || k.rows.length > 128 ||
        k.rows.some(r => !r || !['decode', 'prefill'].includes(r.phase) || !Number.isInteger(r.rows) || !Number.isInteger(r.context) ||
          !num(r.naive_us) || !num(r.fast_us) || !num(r.speedup) || typeof r.agrees !== 'boolean'))) fail();
  }
  function validateReport(report, fail) {
    const strings = (obj, keys) => obj && keys.every(k => typeof obj[k] === 'string' && obj[k].length < 100000);
    if (!report || !strings(report,['device','status']) || !Number.isInteger(report.iterations) || report.iterations < 1 || !Number.isInteger(report.warmup_iterations) || report.warmup_iterations < 0) fail();
    const cases = report.cases;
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
  }
  function validateFixture(f, strings, fail) {
    if (!f || !strings(f, ['run', 'device', 'source_path']) || !f.reports) fail();
    const naive = f.reports.naive, fast = f.reports.fast;
    validateReport(naive, fail); validateReport(fast, fail);
    if (naive.kernel !== 'naive' || fast.kernel !== 'fast' || naive.cases.length !== fast.cases.length ||
        naive.cases.some((c, i) => c.case !== fast.cases[i].case || c.batch_size !== fast.cases[i].batch_size)) fail();
  }
  // One row per fixture case with both kernels side by side. Speedup is
  // original (naive) attention time divided by fast attention time.
  function fixtureCases(fixture) {
    const fast = fixture.reports.fast.cases;
    return fixture.reports.naive.cases.map((n, i) => ({
      case: n.case, batch_size: n.batch_size, context_lengths: n.context_lengths, slots: n.slots, layer: n.layer,
      naive: n, fast: fast[i], speedup: fast[i].attention_us > 0 ? n.attention_us / fast[i].attention_us : null,
    }));
  }
  function fixtureSummary(fixture) {
    const runs = ['naive', 'fast'].flatMap(k => fixture.reports[k].cases);
    return {
      runs: runs.length,
      passed: runs.filter(c => c.status === 'passed').length,
      cacheMismatches: runs.reduce((n, c) => n + c.cache_mismatches, 0),
      outsideTolerance: runs.reduce((n, c) => n + c.outside_tolerance, 0),
    };
  }
  function validateBundle(bundle) {
    const fail = () => { throw Error('This file is not a compatible Observatory replay bundle.'); };
    if (!bundle || ![1, 2].includes(bundle.schema_version) || !bundle.generation || !bundle.attention) fail();
    if (bundle.measured !== undefined && bundle.schema_version < 2) fail();
    if (bundle.measured !== undefined) validateMeasured(bundle.measured, fail);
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
    validateReport(a.report, fail);
    if (bundle.fixture !== undefined) {
      if (bundle.schema_version < 2) fail();
      validateFixture(bundle.fixture, strings, fail);
    }
    return bundle;
  }
  const api = { phaseAt, outputCount, batchCapacity, fixedGroups, idleWindow, replayStats, simulate, makespan,
    reconstructSlots, measuredPhaseAt, measuredStats, policyRatios, findReplay, gemmComparison, fixtureCases, fixtureSummary, validateBundle };
  root.ObservatoryCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
