(function () {
  'use strict';
  const C = window.ObservatoryCore, $ = id => document.getElementById(id);
  let data = C.validateBundle(window.OBSERVATORY_DATA), view = 'replay';
  let capacity, groups, highlight, time;

  function prepareReplay() {
    const generation = data.generation;
    capacity = C.batchCapacity(generation);
    groups = C.fixedGroups(generation.requests, capacity);
    highlight = C.idleWindow(groups, capacity);
    time = highlight?.snapshot ?? generation.summary.elapsed_ms;
    $('idle-event').hidden = !highlight;
    $('idle-legend').hidden = groups.length < 2;
    $('idle-insight').hidden = !highlight;
    $('idle-insight').textContent = highlight
      ? highlight.minimumFree + ' of ' + capacity + ' slots free for ≈' +
        fmt(highlight.end - highlight.start, 0) + ' ms while the next group waits.'
      : '';
    const lengths = generation.requests.map(C.outputCount);
    const canSimulate = capacity <= 16 && lengths.every(count => count > 0 && count <= 2048);
    $('recorded-workload').hidden = !canSimulate;
    workloads.recorded = canSimulate ? lengths : workloads.mixed;
    renderTextSample();
  }

  function atReplayStartPoint() {
    return time === 0 || time >= data.generation.summary.elapsed_ms || time === highlight?.snapshot;
  }
  let playing = false, lastFrame = null, replayFrame = null, selectedCase = data.attention.report.cases.length - 1;
  let simStep = 3, simTimer = null, toastTimer;
  const workloads = { mixed: [2,9,4,3,7,2,5,3,8,2,6,4], uniform: Array(12).fill(4), tail: [2,12,2,2,2,2,2,2,2,2,2,2] };
  const fmt = (n, digits = 2) => Number(n).toLocaleString('en-US', {minimumFractionDigits:digits, maximumFractionDigits:digits});
  function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }
  function replace(id, ...children) { $(id).replaceChildren(...children); }
  function toast(text) { $('toast').textContent = text; $('toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { $('toast').hidden = true; }, 3800); }
  const VIEWS = ['replay','ladder','attention','scheduler','evidence'];
  function showView(name) {
    if (!VIEWS.includes(name)) name = 'replay';
    view = name;
    document.querySelectorAll('.view').forEach(n => { n.hidden = n.id !== 'view-' + name; });
    document.querySelectorAll('[data-view]').forEach(n => { n.classList.toggle('selected', n.dataset.view === name); if(n.dataset.view === name) n.setAttribute('aria-current','page'); else n.removeAttribute('aria-current'); });
    if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
    if(name !== 'replay') { pauseReplay(); pauseMeasured(); }
    if(name !== 'scheduler') stopSim();
    if(name === 'attention') drawChart();
  }
  function pauseReplay() { cancelAnimationFrame(replayFrame); replayFrame = null; playing = false; lastFrame = null; $('play-replay').textContent = atReplayStartPoint() ? '▶ Replay run' : '▶ Continue replay'; }
  function toggleReplay() {
    if (playing) { pauseReplay(); return; }
    if(atReplayStartPoint()) time = 0;
    playing = true; lastFrame = null; $('play-replay').textContent = 'Ⅱ Pause replay'; replayFrame = requestAnimationFrame(frame);
  }
  function frame(stamp) {
    if (!playing) return;
    if(lastFrame !== null) time = Math.min(data.generation.summary.elapsed_ms, time + (stamp-lastFrame) * Number($('replay-speed').value));
    lastFrame = stamp; renderReplay();
    if(time >= data.generation.summary.elapsed_ms) pauseReplay(); else replayFrame = requestAnimationFrame(frame);
  }
  // Coarse recorded phases only: never synthesize token emission times.
  function renderReplay() {
    const phaseLabel = phase => phase === 'active' ? 'decode' : phase === 'prefill' ? 'prefill call' : phase;
    const g = data.generation, duration = g.summary.elapsed_ms, stats = C.replayStats(g.requests,time);
    $('throughput').textContent = fmt(g.summary.tokens_per_second,1);
    $('elapsed').textContent = fmt(duration,1);
    $('total-tokens').textContent = g.requests.reduce((n, request) => n + C.outputCount(request), 0);
    $('request-count').textContent = g.requests.length + ' requests · greedy selection';
    $('run-config').textContent = g.model + ' · fixed batch of ' + capacity;
    $('run-capacity').textContent = capacity + ' slots';
    $('timeline-title').textContent = g.requests.length + ' requests, ' + capacity + ' slots';
    $('replay-scrubber').max = duration; $('replay-scrubber').value = time;
    $('replay-time').textContent = fmt(time,1) + ' / ' + fmt(duration,1) + ' ms';
    $('replay-state').textContent = stats.completed === g.requests.length ? 'Run complete · recorded output' : stats.completed + ' of ' + g.requests.length + ' complete';
    const currentGroup = groups.findLast(group => group.start <= time) || groups[0];
    $('occupancy-count').textContent = stats.active + ' / ' + capacity;
    $('queue-count').textContent = stats.queued;
    const focus = g.requests[1] || g.requests[0], zoomed = $('timeline-zoom').value === 'handoff';
    const windowStart = zoomed ? Math.max(0,focus.queue_ms-5) : 0;
    const windowEnd = zoomed ? Math.min(duration,Math.max(focus.ttft_ms,focus.queue_ms+.1)+5) : duration;
    const span = windowEnd-windowStart, percent = value => (value-windowStart)/span*100;
    $('timeline-window').textContent = zoomed ? fmt(windowStart)+'–'+fmt(windowEnd)+' ms · cropped view' : 'Whole recorded execution';
    const timeline = [], scale = el('div','timeline-scale');
    [0,.25,.5,.75,1].forEach(f => scale.append(el('span','',fmt(windowStart+span*f,zoomed?2:0)+(f===1?' ms':'')))); timeline.push(scale);
    const responses = [], waiting = [];
    const unwarmed = g.prefill_timing && g.prefill_timing.warmup_controlled === false;
    $('prefill-timing-note').replaceChildren(el('strong','',unwarmed ? 'Unwarmed run · prefill calls are not a steady-state comparison. ' : 'Prefill bars measure whole calls, not isolated GPU compute. '),el('span','',unwarmed ? 'The first call may include first-use overhead, but its cause and size were not isolated. CUDA setup and model loading were measured before this execution window. No overhead has been subtracted.' : 'Request timings include CPU and GPU work; use a warmed-up rerun to compare compute performance.'));

    g.requests.forEach((r,index) => {
      const phase = C.phaseAt(r,time), done = phase === 'completed';
      const groupIndex = Math.floor(index / capacity);
      const group = groups[groupIndex];
      if (index % capacity === 0 && groups.length > 1) {
        timeline.push(el('p', 'timeline-group', 'GROUP ' + (groupIndex + 1)));
      }
      const row = el('div','timeline-row'), track = el('div','timeline-track');
      row.append(el('span','timeline-label','REQ '+String(r.id).padStart(2,'0')),track);
      const segments = [[0,r.queue_ms,'queued'], [r.queue_ms,r.ttft_ms,'prefill'], [r.ttft_ms,r.total_ms,'active']];
      if (groupIndex < groups.length - 1) segments.push([r.total_ms, group.end, 'held']);
      segments.forEach(([start,end,p]) => {
        const firstCall = unwarmed && index === 0 && p === 'prefill';
        const visibleStart = Math.max(start,windowStart), visibleEnd = Math.min(end,windowEnd);
        if(visibleEnd <= visibleStart) return;
        const label = zoomed && p === 'prefill' ? 'prefill · '+fmt(r.prefill_ms)+' ms' : firstCall?'prefill call · unwarmed':p === 'held' ? 'slot free' : phaseLabel(p);
        const part = el('div','timeline-segment '+p+(firstCall?' first-call':''), (visibleEnd-visibleStart)/span > .08 ? label : '');
        part.style.left = percent(visibleStart)+'%'; part.style.width = (visibleEnd-visibleStart)/span*100+'%'; part.title = phaseLabel(p)+': '+fmt(start)+'–'+fmt(end)+' ms ('+fmt(end-start)+' ms)'+(firstCall?' · first call; first-use overhead possible but unverified':''); track.append(part);
      });
      if(done && r.total_ms >= windowStart && r.total_ms <= windowEnd) { const mark = el('div','timeline-end'); mark.style.left = Math.min(99.7,percent(r.total_ms))+'%'; track.append(mark); }
      if(time < windowEnd) { const future = el('div','timeline-future'); future.style.width = Math.min(100,Math.max(0,100-percent(time)))+'%'; track.append(future); }
      timeline.push(row);
      if (phase === 'queued') {
        waiting.push(el('div', 'waiting-item', 'Request ' + r.id + ' · group ' + (groupIndex + 1)));
      }
      if (r.output_tokens === undefined) return;
      const card = el('article','response'), top = el('div','response-top'), badges = el('div','response-badges');
      top.append(el('span','request-label','REQUEST '+String(r.id).padStart(2,'0')),badges);
      badges.append(el('span','phase-tag '+phase,phaseLabel(phase)));
      if(done) badges.append(el('span','',r.finish_reason==='eos'?'EOS · '+r.output_tokens.length+' tokens':'Length limit · '+r.output_tokens.length+' tokens'));
      const body = el('div','response-body');
      body.append(el('div','prompt-label','PROMPT'),el('p','prompt-text',r.prompt),el('div','prompt-label','ENGINE OUTPUT'),el('p','response-text'+(done?'':' pending'),done?r.text:phase==='queued'?'Waiting for admission…':phase==='prefill'?'Processing the prompt…':'Decode phase in progress. Recorded text appears at completion.'));
      const foot = el('div','response-foot'); foot.append(el('span','','Prefill call '+fmt(r.prefill_ms)+' ms'),el('span','','TTFT '+fmt(r.ttft_ms)+' ms'),el('span','','Completed at '+fmt(r.total_ms)+' ms'),el('span','','Limit '+r.max_new_tokens+' tokens'));
      body.append(foot); card.append(top,body); responses.push(card);
    });
    const slots = Array.from({length: capacity}, (_, index) => {
      const request = currentGroup.members[index];
      const phase = request ? C.phaseAt(request, time) : 'empty';
      const held = phase === 'completed' && time < currentGroup.end && currentGroup !== groups.at(-1);
      const slot = el('div', 'slot');
      slot.dataset.state = held ? 'held' : phase;
      let label = 'Available';
      if (held) label = 'Free · next group waits';
      else if (phase === 'completed') label = 'Released';
      else if (phase === 'active' || phase === 'prefill') label = 'Request ' + request.id + ' · ' + phaseLabel(phase);
      const top = el('div', 'slot-top');
      top.append(el('span', 'slot-name', 'SLOT ' + (index + 1)), el('span', 'slot-state', label));
      slot.append(top);
      return slot;
    });
    replace('request-timeline', ...timeline);
    if (!data.text_sample) {
      $('responses-title').closest('section').hidden = !responses.length;
      $('responses-title').textContent = 'Generated responses';
      $('response-context').textContent = 'Text appears at recorded completion';
      replace('responses', ...responses);
    }
    replace('batch-slots', ...slots);
    replace('waiting-requests', ...(waiting.length ? waiting : [el('p', 'empty-state', 'No requests waiting.')]));
  }

  // ---- Measured GH200 replay: fixed vs continuous on a shared time axis ----
  let source = 'measured', engine = 'original', ladderKey = null;
  let mPair = null, mDuration = 1, mTime = 0, mPlaying = false, mLast = null, mFrame = null, mRefs = null;
  const fmtInt = n => Number(n).toLocaleString('en-US', {maximumFractionDigits:0});
  const fmtMs = ms => ms >= 1000 ? fmt(ms / 1000, 2) + ' s' : fmt(ms, ms < 10 ? 1 : 0) + ' ms';
  const fmtRatio = r => r === null ? '—' : fmt(r, 2) + '×';
  const short = sha => typeof sha === 'string' ? sha.slice(0, 7) : 'unrecorded';
  function engineText(e) {
    if (!e) return '';
    return 'attention ' + e.attention + ' · GEMM ' + e.gemm + ' · output ' + e.output + ' · CUDA graphs ' + (e.cuda_graphs ? 'on' : 'off');
  }
  function segmentButtons(container, items, selected, onPick) {
    container.replaceChildren(...items.map(([key, label]) => {
      const b = el('button', 'segment' + (key === selected ? ' selected' : ''), label);
      b.type = 'button'; b.setAttribute('aria-pressed', String(key === selected));
      b.addEventListener('click', () => onPick(key));
      return b;
    }));
  }
  function setPressed(selector, attr, value) {
    document.querySelectorAll(selector).forEach(b => { const on = b.dataset[attr] === value; b.classList.toggle('selected', on); b.setAttribute('aria-pressed', String(on)); });
  }
  function fasterReference(m, replay) {
    // A faster GH200 ladder row that uses cuBLASLt with every other optimization, if the run has one.
    const ladder = m.ladders.find(l => l.key === 'gh200') || m.ladders[0];
    const row = ladder && ladder.rows.find(r => r.config === 'optimized-cublaslt');
    return replay && replay.summary.engine && replay.summary.engine.gemm === 'custom' && row && row.tokens_per_second > replay.summary.tokens_per_second ? row : null;
  }
  function setSource(name) {
    if (!data.measured) name = 'midpoint';
    source = name;
    pauseMeasured(); pauseReplay();
    setPressed('[data-source]', 'source', name);
    $('measured-replay').hidden = name !== 'measured';
    $('midpoint-replay').hidden = name !== 'midpoint';
    if (name === 'midpoint') renderReplay(); else renderMeasuredTime();
  }
  function setEngine(name) {
    const m = data.measured;
    if (!C.findReplay(m, 'fixed', name) || !C.findReplay(m, 'continuous', name)) return;
    engine = name; setPressed('[data-engine]', 'engine', name);
    pauseMeasured(); prepareMeasured();
  }
  function prepareMeasured() {
    const m = data.measured;
    $('source-switch').hidden = !m;
    if (!m) { setSource('midpoint'); return; }
    const p = m.provenance;
    for (const name of ['original', 'optimized']) {
      const available = C.findReplay(m, 'fixed', name) && C.findReplay(m, 'continuous', name);
      document.querySelector('[data-engine="' + name + '"]').disabled = !available;
      if (!available && engine === name) engine = name === 'original' ? 'optimized' : 'original';
    }
    setPressed('[data-engine]', 'engine', engine);
    const fixed = C.findReplay(m, 'fixed', engine), continuous = C.findReplay(m, 'continuous', engine);
    mPair = [fixed, continuous];
    mDuration = Math.max(fixed.summary.elapsed_ms, continuous.summary.elapsed_ms);
    mTime = continuous.summary.elapsed_ms;
    const slots = fixed.summary.batch_size, requests = fixed.requests.length;
    $('measured-eyebrow').textContent = 'MEASURED ON ' + (p.device.includes('GH200') ? 'GH200' : p.device.toUpperCase()) + ' · RUN ' + p.run + (p.slurm_job ? ' · SLURM JOB ' + p.slurm_job : '');
    $('measured-lead').textContent = requests + ' requests arrive together and share ' + slots + ' KV-cache slots. Fixed batching starts the next group only after every member of the current group finishes. Continuous batching admits a waiting request as soon as any slot frees. EOS is ignored, so both policies generate the same ' + fmtInt(fixed.summary.output_tokens) + ' tokens.';
    $('measured-title').textContent = requests + ' requests, ' + slots + ' slots';
    $('engine-config').textContent = fixed.config + ' r' + fixed.repeat + ' · ' + continuous.config + ' r' + continuous.repeat + ' · ' + engineText(continuous.summary.engine);
    const ref = engine === 'optimized' ? fasterReference(m, continuous) : null;
    $('engine-note').hidden = !ref;
    $('engine-note').textContent = ref ? 'This preset uses the custom weight-streaming GEMM, which is the faster choice on the GTX 1650 Ti. On this GPU the same optimizations with cuBLASLt (' + ref.config + ') reach ' + fmtInt(ref.tokens_per_second) + ' tok/s, against ' + fmtInt(continuous.summary.tokens_per_second) + ' tok/s here. The fixed-versus-continuous comparison uses the same kernels on both sides.' : '';
    renderMeasuredMetrics(fixed, continuous);
    buildLanes(fixed, continuous);
    renderLoad(m);
    renderMeasuredTime();
  }
  function renderMeasuredMetrics(fixed, continuous) {
    const r = C.policyRatios(fixed, continuous), f = fixed.summary, c = continuous.summary;
    const metric = (label, ratio, context) => { const n = el('div', 'metric'); const v = el('div', 'metric-value'); v.append(document.createTextNode(fmtRatio(ratio)), el('small', '', 'continuous ÷ fixed')); n.append(el('span', 'metric-label', label), v, el('span', 'metric-context', context)); return n; };
    replace('measured-metrics',
      metric('THROUGHPUT', r.throughput, 'Fixed ' + fmt(f.tokens_per_second, 0) + ' · continuous ' + fmt(c.tokens_per_second, 0) + ' tok/s'),
      metric('P95 REQUEST LATENCY', r.p95_latency, 'Fixed ' + fmtMs(f.p95_total_ms) + ' · continuous ' + fmtMs(c.p95_total_ms) + ' · p95 TTFT ' + fmtMs(f.p95_ttft_ms) + ' → ' + fmtMs(c.p95_ttft_ms)),
      metric('DECODE STEPS', r.decode_steps, 'Fixed ' + fmtInt(f.decode_steps) + ' · continuous ' + fmtInt(c.decode_steps) + ' batched steps'),
      metric('SLOT OCCUPANCY', r.occupancy, 'Fixed ' + fmt(f.slot_occupancy * 100, 1) + '% · continuous ' + fmt(c.slot_occupancy * 100, 1) + '% of slots busy per decode step'));
  }
  function buildLanes(fixed, continuous) {
    const pct = v => v / mDuration * 100;
    const scale = el('div', 'timeline-scale lane-scale');
    [0, .25, .5, .75, 1].forEach(f => scale.append(el('span', '', fmtMs(mDuration * f))));
    const groups = [], refs = [];
    for (const replay of [fixed, continuous]) {
      const s = replay.summary, slots = s.batch_size, rebuilt = C.reconstructSlots(replay.requests, slots);
      const byId = new Map(replay.requests.map(r => [r.id, r]));
      const head = el('div', 'lane-head'), stats = el('span', 'mono lane-stats');
      head.append(el('h3', '', replay.policy === 'fixed' ? 'Fixed batching' : 'Continuous batching'), el('span', 'muted mono', 'finished at ' + fmtMs(s.elapsed_ms) + ' · ' + fmt(s.tokens_per_second, 0) + ' tok/s'), stats);
      const labels = el('div', 'lane-labels'), tracks = el('div', 'lane-tracks');
      const rows = Array.from({length: slots}, (_, i) => { labels.append(el('span', '', 'SLOT ' + String(i + 1).padStart(2, '0'))); const t = el('div', 'lane-track'); tracks.append(t); return t; });
      for (const a of rebuilt.assignments) {
        const r = byId.get(a.id);
        for (const [start, end, kind] of [[r.admitted_ms, r.first_token_ms, 'prefill'], [r.first_token_ms, r.finished_ms, 'active']]) {
          if (end <= start) continue;
          const seg = el('div', 'lane-seg ' + kind);
          seg.style.left = pct(start) + '%'; seg.style.width = pct(end - start) + '%';
          seg.title = 'Request ' + r.id + ' · slot ' + (a.slot + 1) + ' (reconstructed)\nAdmitted ' + fmt(r.admitted_ms) + ' ms · first token ' + fmt(r.first_token_ms) + ' ms · finished ' + fmt(r.finished_ms) + ' ms\n' + r.output_token_count + ' output tokens';
          rows[a.slot].append(seg);
        }
      }
      const end = el('div', 'run-end-line'); end.style.left = pct(s.elapsed_ms) + '%'; end.title = 'Run ends at ' + fmt(s.elapsed_ms) + ' ms';
      const future = el('div', 'timeline-future lane-future'), body = el('div', 'lane-body');
      tracks.append(end, future); body.append(labels, tracks);
      const group = el('section', 'lane-group ' + replay.policy); group.append(head, body); groups.push(group);
      refs.push({replay, stats, future});
    }
    mRefs = refs;
    replace('measured-lanes', scale, ...groups);
  }
  function renderMeasuredTime() {
    if (!mPair || source !== 'measured') return;
    $('m-scrubber').max = mDuration; $('m-scrubber').value = mTime;
    $('m-time').textContent = fmt(mTime, 1) + ' / ' + fmt(mDuration, 1) + ' ms';
    const done = [];
    for (const ref of mRefs) {
      const st = C.measuredStats(ref.replay.requests, mTime), cap = ref.replay.summary.batch_size;
      ref.stats.textContent = st.inSlots + ' / ' + cap + ' slots busy · ' + st.queued + ' waiting · ' + st.completed + ' finished';
      ref.future.style.width = Math.max(0, 100 - mTime / mDuration * 100) + '%';
      if (mTime >= ref.replay.summary.elapsed_ms) done.push(ref.replay.policy);
    }
    $('m-state').textContent = done.length === 2 ? 'Both runs complete' : done.length === 1 ? (done[0] === 'continuous' ? 'Continuous run complete · fixed batching still running' : 'Fixed run complete · continuous still running') : 'Both runs in progress';
    if (!mPlaying) $('m-play').textContent = mAtStart() ? '▶ Replay runs' : '▶ Continue replay';
  }
  function mAtStart() { return mTime === 0 || mTime >= mDuration || (mPair && mTime === mPair[1].summary.elapsed_ms); }
  function pauseMeasured() { cancelAnimationFrame(mFrame); mFrame = null; mPlaying = false; mLast = null; if (mPair) $('m-play').textContent = mAtStart() ? '▶ Replay runs' : '▶ Continue replay'; }
  function toggleMeasured() {
    if (mPlaying) { pauseMeasured(); return; }
    if (mAtStart()) mTime = 0;
    mPlaying = true; mLast = null; $('m-play').textContent = 'Ⅱ Pause replay'; mFrame = requestAnimationFrame(mStep);
  }
  function mStep(stamp) {
    if (!mPlaying) return;
    if (mLast !== null) mTime = Math.min(mDuration, mTime + (stamp - mLast) * Number($('m-speed').value));
    mLast = stamp; renderMeasuredTime();
    if (mTime >= mDuration) pauseMeasured(); else mFrame = requestAnimationFrame(mStep);
  }
  function mNextEvent() {
    const events = mPair.flatMap(rp => rp.requests.flatMap(r => [r.admitted_ms, r.first_token_ms, r.finished_ms]).concat(rp.summary.elapsed_ms)).sort((a, b) => a - b);
    mTime = events.find(t => t > mTime + .0001) ?? mDuration; pauseMeasured(); renderMeasuredTime();
  }
  function renderLoad(m) {
    const panel = $('load-rows').closest('section');
    panel.hidden = !m.load || !m.load.length;
    if (panel.hidden) return;
    $('load-description').textContent = (m.load_description ? m.load_description + ' ' : '') + 'Each row is one run; output length per request differs from the 64-request workload above.';
    const ms = s => fmtMs(s * 1000);
    replace('load-rows', ...m.load.map((r, i) => {
      const row = el('tr', r.policy === 'continuous' ? 'policy-continuous' : '');
      const first = i === 0 || m.load[i - 1].load !== r.load;
      [first ? fmt(r.load, 2) + '×' : '', first ? fmt(r.arrivals_per_s, 1) : '', r.policy, fmt(r.tokens_per_second, 0), ms(r.p50_latency_s), ms(r.p95_latency_s), ms(r.p95_ttft_s)].forEach((v, j) => row.append(el('td', j > 1 ? 'mono' : 'mono muted', v)));
      return row;
    }));
  }

  // ---- Optimization ladder ----
  function renderLadder() {
    const m = data.measured, ladders = m ? m.ladders : [];
    $('view-ladder').querySelector('.ladder-panel').hidden = !ladders.length;
    if (!ladders.length) { $('ladder-callout').textContent = 'This bundle has no ladder data. Rebuild it with --gh200.'; $('ladder-devices').replaceChildren(); $('ladder-provenance').textContent = ''; return; }
    if (!ladders.some(l => l.key === ladderKey)) ladderKey = ladders[0].key;
    const ladder = ladders.find(l => l.key === ladderKey);
    segmentButtons($('ladder-devices'), ladders.map(l => [l.key, l.label]), ladderKey, key => { ladderKey = key; renderLadder(); });
    $('ladder-provenance').textContent = ladder.device + (ladder.slurm_job ? ' · job ' + ladder.slurm_job : '') + ' · commit ' + short(ladder.commit) + (ladder.tree_clean === false ? ' + uncommitted changes' : '') + ' · ' + ladder.repeats + ' repeats';
    const callout = [];
    for (const l of ladders) {
      const g = C.gemmComparison(l.rows), best = l.rows.reduce((a, b) => b.tokens_per_second > a.tokens_per_second ? b : a);
      const p = el('p', l.key === ladderKey ? 'current' : '');
      p.append(el('strong', '', l.label + ': '));
      let text = 'fastest row ' + best.config + ', ' + fmtInt(best.tokens_per_second) + ' tok/s.';
      if (g) text += ' ' + (g.winner === 'custom' ? 'The custom weight-streaming GEMM (' + g.custom.config + ', ' + fmtInt(g.custom.tokens_per_second) + ' tok/s) beats cuBLASLt (' + g.cublaslt.config + ', ' + fmtInt(g.cublaslt.tokens_per_second) + ' tok/s).' : 'cuBLASLt (' + g.cublaslt.config + ', ' + fmtInt(g.cublaslt.tokens_per_second) + ' tok/s) beats the custom weight-streaming GEMM (' + g.custom.config + ', ' + fmtInt(g.custom.tokens_per_second) + ' tok/s).');
      p.append(document.createTextNode(text)); callout.push(p);
    }
    const winners = new Set(ladders.map(l => C.gemmComparison(l.rows)).filter(Boolean).map(g => g.winner));
    const lead = el('p', '', winners.size > 1 ? 'The best GEMM backend depends on the GPU.' : 'Fastest rows per GPU.');
    lead.className = 'callout-lead';
    replace('ladder-callout', lead, ...callout);
    const max = Math.max(...ladder.rows.map(r => r.tokens_per_second)), g = C.gemmComparison(ladder.rows);
    const gemmRows = new Set(g ? [g.cublaslt.config, g.custom.config] : []);
    $('ladder-eyebrow').textContent = 'TOKENS PER SECOND · ' + ladder.label.toUpperCase();
    $('ladder-title').textContent = ladder.rows.length + ' configurations, ' + fmtInt(ladder.workload.requests) + ' requests, ' + fmtInt(ladder.workload.output_tokens) + ' output tokens each';
    replace('ladder-bars', ...ladder.rows.map(r => {
      const row = el('div', 'ladder-row' + (gemmRows.has(r.config) ? ' gemm' : '') + (r.tokens_per_second === max ? ' fastest' : ''));
      const name = el('div', 'ladder-name'); name.append(el('strong', 'mono', r.config), el('span', '', r.change));
      const track = el('div', 'ladder-track'), fill = el('span', 'ladder-fill ' + r.policy);
      fill.style.width = Math.max(.4, r.tokens_per_second / max * 100) + '%'; track.append(fill);
      track.title = r.config + ': ' + fmt(r.tokens_per_second, 1) + ' tok/s · p95 latency ' + fmtMs(r.p95_latency_s * 1000) + ' · p95 TTFT ' + fmtMs(r.p95_ttft_s * 1000) + ' · ' + fmt(r.decode_gpu_ms_per_step, 2) + ' GPU ms per decode step · ' + fmtInt(r.decode_steps) + ' decode steps · occupancy ' + fmt(r.slot_occupancy * 100, 1) + '%';
      const value = el('div', 'ladder-value mono'); value.append(el('strong', '', fmtInt(r.tokens_per_second)), el('span', '', ' tok/s · ' + fmt(r.speedup_vs_serial_naive, 1) + '× serial'));
      const meta = el('div', 'ladder-meta mono', r.policy + ' · ' + r.slots + (r.slots === 1 ? ' slot' : ' slots') + (r.tokens_per_second === max ? ' · fastest' : ''));
      name.append(meta);
      row.append(name, track, value); return row;
    }));
    const maxes = ladders.map(l => Math.max(...l.rows.map(r => r.tokens_per_second)));
    $('ladder-note').textContent = 'Rows whose name starts with “+” add one change to the row above; other rows are reference configurations described by their own text. Bars are scaled to the fastest row on the selected GPU' + (maxes.length > 1 ? '; the two GPUs’ fastest rows differ by ' + fmt(Math.max(...maxes) / Math.min(...maxes), 0) + '×' : '') + '. “× serial” is relative to the serial-naive row on the same GPU. Hover a bar for latency and decode-step detail.';
  }

  // ---- Measured kernel benchmark in the attention lab ----
  function renderKernelBench() {
    const k = data.measured && data.measured.kernel_bench;
    $('kernel-panel').hidden = !k;
    if (!k) return;
    const contexts = [...new Set(k.rows.map(r => r.context))].sort((a, b) => a - b);
    const groups = [];
    for (const r of k.rows) { const key = r.phase + ' · ' + r.rows + (r.rows === 1 ? ' row' : ' rows'); let g = groups.find(x => x.key === key); if (!g) groups.push(g = {key, cells: new Map()}); g.cells.set(r.context, r); }
    const head = el('tr'); head.append(el('th', '', 'Phase · query rows')); contexts.forEach(c => head.append(el('th', 'mono', 'context ' + c)));
    replace('kernel-head', head);
    replace('kernel-rows', ...groups.map(g => {
      const tr = el('tr'); tr.append(el('td', 'mono', g.key));
      contexts.forEach(c => { const r = g.cells.get(c), td = el('td', 'mono kernel-cell'); if (r) { td.append(el('strong', '', fmt(r.speedup, 1) + '×'), el('span', '', fmt(r.naive_us, 1) + ' → ' + fmt(r.fast_us, 1) + ' µs')); td.title = 'naive ' + fmt(r.naive_us) + ' µs, fast ' + fmt(r.fast_us) + ' µs, outputs ' + (r.agrees ? 'agree' : 'DIFFER') + ' (' + r.outside_tolerance + ' outside tolerance)'; } else td.append(el('span', 'muted', '—')); tr.append(td); });
      return tr;
    }));
    const agree = k.rows.every(r => r.agrees && r.outside_tolerance === 0);
    $('kernel-eyebrow').textContent = 'KERNEL BENCHMARK · ' + k.device.toUpperCase() + (k.run ? ' · RUN ' + k.run : '');
    $('kernel-lead').textContent = 'One attention layer call, original (naive) kernel → grouped-query fast kernel, over more query-row and context combinations than the fixture. Speedup = naive time ÷ fast time. ' + (agree ? 'Fast and naive outputs agree within tolerance in all ' + k.rows.length + ' cells.' : 'Some cells disagree between kernels; hover for detail.');
    $('kernel-note').textContent = k.timing.charAt(0).toUpperCase() + k.timing.slice(1) + '. Compute capability ' + k.compute_capability + '. Source: ' + k.source_path + '.';
  }

  function claimLimits() {
    const m = data.measured, items = ['This page replays recorded data. It has no live connection to a GPU.'];
    if (m) {
      const cont = C.findReplay(m, 'continuous', 'optimized'), ref = fasterReference(m, cont), turing = m.ladders.find(l => l.key === 'turing');
      items.push('Slot lanes in the ' + m.provenance.run + ' replay are reconstructed from admission and finish times. The engine does not log slot numbers.');
      items.push('The fixed-versus-continuous replay uses one workload: ' + m.provenance.workload.requests + ' requests arriving together, random-token prompts, EOS ignored. Arrivals spread over time appear only in the offered-load table.');
      items.push('Each replay and ladder bar is the median of ' + m.provenance.repeats + ' repeats on one node. No confidence intervals are shown.');
      if (ref) items.push('The “optimized engine” replay uses the custom GEMM, which is not the fastest GH200 configuration: ' + ref.config + ' reaches ' + fmtInt(ref.tokens_per_second) + ' tok/s against ' + fmtInt(cont.summary.tokens_per_second) + '.');
      items.push('Kernel-benchmark and fixture speedups are isolated kernel timings. They do not carry over one-to-one to engine throughput.');
      if (turing && turing.tree_clean === false) items.push('The ' + turing.label + ' suite ran from commit ' + short(turing.commit) + ' with uncommitted changes in the working tree.');
    } else {
      items.push('Continuous batching is illustrated here but this bundle contains no measured continuous-batching run.');
    }
    if (data.fixture) items.push('The GH200 attention fixture run (' + (data.fixture.slurm_job ? 'job ' + data.fixture.slurm_job : data.fixture.run) + ') ran the ' + data.fixture.stages.map(x => x.stage).join(', ') + ' stages. Its sanitizer status is not recorded; the memcheck result shown belongs to the November 10 record.');
    items.push('The November 10 midpoint replay is a single unwarmed smoke run.');
    items.push('Component checks and sanitizer success cover exercised cases, not all possible inputs.');
    replace('claim-limits', ...items.map(t => el('li', '', t)));
  }

  function renderTextSample() {
    const sample = data.text_sample;
    if (!sample) return;
    $('responses-title').closest('section').hidden = false;
    $('responses-title').textContent = 'Responses from a separate ' + sample.requests.length + '-prompt run';
    $('response-context').textContent = 'Recorded transcript';
    const grid = el('div', 'transcript-grid');
    for (const request of sample.requests) {
      const item = el('details', 'transcript-item');
      const heading = el('summary');
      heading.append(el('strong', '', request.prompt), el('span', 'mono',
        C.outputCount(request) + ' tokens · ' + (request.finish_reason === 'eos' ? 'EOS' : 'length limit')));
      item.append(heading, el('p', 'response-text', request.text));
      grid.append(item);
    }
    replace('responses', grid, sourceLink(sample.source_url));
  }
  function detailRow(label,value) { const row = el('div','detail-row'); row.append(el('span','',label),el('strong','',value)); return row; }
  // ---- Attention lab: GH200 fixture (both kernels) or the Nov 10 record ----
  let attSource = 'fixture', chartScale = 'shared';
  // Rows in a common shape: `naive` always present, `fast` only in the fixture.
  function attentionRows() {
    if (attSource === 'fixture' && data.fixture) return C.fixtureCases(data.fixture);
    return data.attention.report.cases.map(c => ({case: c.case, batch_size: c.batch_size, context_lengths: c.context_lengths, slots: c.slots, layer: c.layer, naive: c, fast: null, speedup: null}));
  }
  const errText = (v, digits = 2) => v === 0 ? '0' : v.toExponential(digits);
  function setAttSource(name) {
    attSource = data.fixture ? name : 'midpoint';
    setPressed('[data-att-source]', 'attSource', attSource);
    selectedCase = attentionRows().length - 1;
    renderAttention();
  }
  function renderAttention() {
    $('attention-source').hidden = !data.fixture;
    if (!data.fixture) attSource = 'midpoint';
    const fixture = attSource === 'fixture', rows = attentionRows(), a = data.attention, f = data.fixture;
    selectedCase = Math.min(selectedCase, rows.length - 1);
    const c = rows[selectedCase];
    const metric = (label, value, unit, context) => { const n = el('div', 'metric'), v = el('div', 'metric-value' + (unit === null ? ' metric-word' : '')); v.append(document.createTextNode(value + (unit ? ' ' : ''))); if (unit) v.append(el('small', '', unit)); n.append(el('span', 'metric-label', label), v, el('span', 'metric-context', context)); return n; };
    if (fixture) {
      const sum = C.fixtureSummary(f), longest = rows.reduce((x, y) => Math.max(...y.context_lengths) > Math.max(...x.context_lengths) || (Math.max(...y.context_lengths) === Math.max(...x.context_lengths) && y.batch_size < x.batch_size) ? y : x);
      const report = f.reports.fast;
      $('attention-badge').textContent = sum.passed + ' / ' + sum.runs + ' kernel-case runs passed';
      $('attention-eyebrow').textContent = 'TU’S ATTENTION FIXTURE · ' + f.device.toUpperCase() + (f.slurm_job ? ' · JOB ' + f.slurm_job : '');
      replace('attention-metrics',
        metric('CACHE ISOLATION', sum.cacheMismatches, 'mismatches', 'Every cache element checked, both kernels, all ' + rows.length + ' cases'),
        metric('NUMERICAL CORRECTNESS', sum.outsideTolerance, 'outside tolerance', 'Against an independent CPU reference'),
        metric('FAST ÷ ORIGINAL AT ' + fmtInt(Math.max(...longest.context_lengths)) + ' TOKENS', fmt(longest.speedup, 1) + '×', null, fmt(longest.naive.attention_us, 1) + ' → ' + fmt(longest.fast.attention_us, 1) + ' µs (' + longest.case + ')'),
        metric('MEASUREMENT PROTOCOL', report.iterations, 'repetitions', report.warmup_iterations + ' warmups · resident device buffers'));
      $('attention-chart-eyebrow').textContent = 'SINGLE-REQUEST SCALING · BOTH KERNELS';
      $('attention-chart-title').textContent = 'The original kernel grows with history; the fast one stays small.';
      $('attention-chart-note').textContent = 'One request at each measured context length, CUDA-event means. Connected points guide the eye; one run, without uncertainty intervals. Hover a point for its value.';
      $('attention-table-title').textContent = 'Inspect the ' + rows.length + ' test cases, both kernels';
      $('attention-notice').replaceChildren(el('strong', '', 'Component study. '), document.createTextNode('These cases run the attention fixture alone: no model weights, a fixed per-slot cache, and the same inputs for both kernels. Isolated kernel speedups do not add up to an end-to-end speedup; the optimization ladder shows whole-engine throughput. The November 10 midpoint record, which timed only the original kernel, stays available above.'));
      replace('attention-head', (() => { const tr = el('tr'); ['Case', 'Requests', 'Context', 'Original', 'Fast', 'Speedup', 'Max error (orig / fast)', 'Cache mismatches'].forEach(t => tr.append(el('th', '', t))); return tr; })());
    } else {
      const cases = a.report.cases, passed = cases.filter(x => x.status === 'passed').length;
      $('attention-badge').textContent = passed + ' / ' + cases.length + ' cases passed';
      $('attention-eyebrow').textContent = 'MIDPOINT RECORD · NOVEMBER 10 · ORIGINAL KERNEL ONLY';
      replace('attention-metrics',
        metric('CACHE ISOLATION', cases.reduce((n, x) => n + x.cache_mismatches, 0), 'mismatches', 'Full 1 GiB checked in every case'),
        metric('NUMERICAL CORRECTNESS', cases.reduce((n, x) => n + x.outside_tolerance, 0), 'outside tolerance', 'Independent scalar CPU reference'),
        metric('MEMCHECK', a.memcheck === 'ERROR SUMMARY: 0 errors' ? 'Clean' : 'Unverified', null, 'Compute Sanitizer · 0 errors'),
        metric('MEASUREMENT PROTOCOL', a.report.iterations, 'repetitions', a.report.warmup_iterations + ' warmups · resident device buffers'));
      $('attention-chart-eyebrow').textContent = 'SINGLE-REQUEST SCALING';
      $('attention-chart-title').textContent = 'More history. More attention work.';
      $('attention-chart-note').textContent = 'Four measured context lengths. Connected points guide the eye; this is one run, without uncertainty intervals.';
      $('attention-table-title').textContent = 'Inspect the ' + cases.length + ' test cases';
      $('attention-notice').replaceChildren(el('strong', '', 'Midpoint record. '), document.createTextNode('These November 10 results use a fixed 1 GiB cache on feature/tu-attention-checkpoint and time the original kernel only; the fast kernel did not exist yet. ' + (data.fixture ? 'The GH200 fixture run above times both kernels on the same cases.' : '')));
      replace('attention-head', (() => { const tr = el('tr'); ['Case', 'Requests', 'Context', 'Attention', 'KV append', 'Max error'].forEach(t => tr.append(el('th', '', t))); return tr; })());
    }
    replace('attention-cases', ...rows.map((item, i) => {
      const row = el('tr', i === selectedCase ? 'selected' : '');
      const td = el('td'), button = el('button', 'case-button', item.case); button.type = 'button'; button.setAttribute('aria-pressed', String(i === selectedCase)); button.addEventListener('click', () => { selectedCase = i; renderAttention(); }); td.append(button); row.append(td);
      const lo = Math.min(...item.context_lengths), hi = Math.max(...item.context_lengths);
      const cells = fixture
        ? [item.batch_size, lo === hi ? lo : lo + '–' + hi, fmt(item.naive.attention_us) + ' µs', fmt(item.fast.attention_us) + ' µs', fmt(item.speedup, 1) + '×', errText(item.naive.max_absolute_error) + ' / ' + errText(item.fast.max_absolute_error), item.naive.cache_mismatches + ' / ' + item.fast.cache_mismatches]
        : [item.batch_size, lo === hi ? lo : lo + '–' + hi, fmt(item.naive.attention_us) + ' µs', fmt(item.naive.kv_append_us) + ' µs', errText(item.naive.max_absolute_error)];
      cells.forEach(v => row.append(el('td', 'mono', v)));
      return row;
    }));
    const heading = el('div', 'case-heading'); heading.append(el('span', 'eyebrow', 'SELECTED CASE'), el('h2', 'case-title', c.case));
    const timing = el('div', 'case-time');
    const details = [detailRow('Requests / layer', c.batch_size + ' / ' + c.layer)];
    if (fixture) {
      timing.append(document.createTextNode(fmt(c.fast.attention_us)), el('small', '', ' µs fast · ' + fmt(c.naive.attention_us) + ' µs original'));
      details.push(detailRow('Speedup', fmt(c.speedup, 1) + '×'), detailRow('KV append (orig / fast)', fmt(c.naive.kv_append_us) + ' / ' + fmt(c.fast.kv_append_us) + ' µs'), detailRow('Max abs error (orig / fast)', errText(c.naive.max_absolute_error, 3) + ' / ' + errText(c.fast.max_absolute_error, 3)), detailRow('Cache mismatches (orig / fast)', c.naive.cache_mismatches + ' / ' + c.fast.cache_mismatches));
    } else {
      timing.append(document.createTextNode(fmt(c.naive.attention_us)), el('small', '', ' µs attention'));
      details.push(detailRow('KV append', fmt(c.naive.kv_append_us) + ' µs'), detailRow('Max absolute error', errText(c.naive.max_absolute_error, 3)), detailRow('Cache mismatches', c.naive.cache_mismatches));
    }
    const mini = el('div', 'mini-slots');
    for (let i = 0; i < 16; i++) { const used = c.slots.includes(i), n = el('div', 'mini-slot' + (used ? ' used' : ''), String(i).padStart(2, '0')); n.title = 'Slot ' + i + (used ? ' · context ' + c.context_lengths[c.slots.indexOf(i)] : ' · untouched'); mini.append(n); }
    replace('case-detail', heading, timing, ...details, mini, el('p', 'fine-print', 'Highlighted cache slots contain active requests. All unused cache elements were checked for unintended writes.'));
    drawChart();
  }
  function drawChart() {
    const box = $('attention-chart'); if (box.clientWidth < 1) return;
    const rows = attentionRows().map((c, i) => ({...c, index: i})).filter(c => c.batch_size === 1).sort((a, b) => a.context_lengths[0] - b.context_lengths[0]);
    let series = [{key: 'naive', label: attSource === 'fixture' && data.fixture ? 'original' : 'attention', color: '#76c7b4'}];
    const hasFast = rows.length > 0 && !!rows[0].fast;
    if (hasFast) series.push({key: 'fast', label: 'fast', color: '#c8b3d9'});
    // "Fast kernel" scale: plot the fast kernel alone on its own axis, so its
    // growth with context is visible instead of flattened by the original's.
    $('chart-scale').hidden = !hasFast;
    const fastOnly = hasFast && chartScale === 'fast';
    if (fastOnly) series = series.filter(se => se.key === 'fast');
    if (hasFast && rows.length > 1) {
      const first = rows[0], last = rows[rows.length - 1], ctx = c => fmtInt(c.context_lengths[0]);
      $('attention-chart-eyebrow').textContent = 'SINGLE-REQUEST SCALING · ' + (fastOnly ? 'FAST KERNEL' : 'BOTH KERNELS');
      if (fastOnly) {
        $('attention-chart-title').textContent = 'The fast kernel also grows with history: ' + fmt(last.fast.attention_us / first.fast.attention_us, 1) + '× from ' + ctx(first) + ' to ' + ctx(last) + ' tokens.';
        $('attention-chart-note').textContent = 'Fast kernel only, on its own scale: ' + fmt(first.fast.attention_us, 1) + ' → ' + fmt(last.fast.attention_us, 1) + ' µs. The original kernel takes ' + fmt(last.naive.attention_us, 1) + ' µs at ' + ctx(last) + ' tokens. One request per point, CUDA-event means; hover a point for its value.';
      } else {
        $('attention-chart-title').textContent = 'The original kernel grows with history; the fast one stays small.';
        $('attention-chart-note').textContent = 'One request at each measured context length, CUDA-event means. Connected points guide the eye; one run, without uncertainty intervals. Switch to "Fast kernel" to see its own growth.';
      }
    }
    const width = box.clientWidth, height = 280, p = {l: 49, r: 60, t: 20, b: 44}, xMax = Math.max(2048, ...rows.map(c => c.context_lengths[0]));
    // Round the axis top to 4 even steps of 1, 1.5, 2, 2.5, 3, 4, 5, or 10 times a power of ten.
    const peak = Math.max(...rows.flatMap(c => series.map(s => c[s.key].attention_us)));
    const raw = peak / 4, magnitude = 10 ** Math.floor(Math.log10(raw));
    const yMax = 4 * [1, 1.5, 2, 2.5, 3, 4, 5, 10].map(m => m * magnitude).find(step => step >= raw);
    const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg'); svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height); svg.setAttribute('role', 'group'); svg.setAttribute('aria-label', 'Measured single-request attention time against context length');
    function s(tag, attrs, text) { const n = document.createElementNS(ns, tag); Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v)); if (text !== undefined) n.textContent = text; svg.append(n); return n; }
    const x = n => p.l + n / xMax * (width - p.l - p.r), y = n => height - p.b - n / yMax * (height - p.b - p.t);
    const label = {fill: '#a2afa5', 'font-size': 9, 'font-family': 'monospace'};
    for (let n = 0; n <= 4; n++) { const val = yMax * n / 4; s('line', {x1: p.l, x2: width - p.r, y1: y(val), y2: y(val), stroke: '#303a33', 'stroke-dasharray': '3 5'}); s('text', {...label, x: p.l - 10, y: y(val) + 3, 'text-anchor': 'end'}, fmt(val, 0)); }
    [0, 512, 1024, 1536, 2048].filter(n => n <= xMax).forEach(n => s('text', {...label, x: x(n), y: height - 23, 'text-anchor': 'middle'}, String(n)));
    s('text', {...label, x: p.l, y: 11}, 'ATTENTION (µs)'); s('text', {...label, x: width - p.r, y: height - 3, 'text-anchor': 'end'}, 'CONTEXT (tokens)');
    for (const se of series) {
      s('polyline', {points: rows.map(c => x(c.context_lengths[0]) + ',' + y(c[se.key].attention_us)).join(' '), fill: 'none', stroke: se.color, 'stroke-width': 2});
      const last = rows[rows.length - 1];
      if (series.length > 1 && last) s('text', {x: x(last.context_lengths[0]) + 10, y: y(last[se.key].attention_us) + 3, fill: '#edf0e9', 'font-size': 10, 'font-family': 'monospace'}, se.label);
      rows.forEach(c => {
        const selected = c.index === selectedCase, v = c[se.key].attention_us;
        const circle = s('circle', {cx: x(c.context_lengths[0]), cy: y(v), r: selected ? 7 : 5, fill: selected ? '#eda36d' : se.color, stroke: '#171d1a', 'stroke-width': 2, tabindex: 0, role: 'button', 'aria-label': c.case + ' ' + se.label + ': ' + fmt(v) + ' microseconds', class: 'chart-point'});
        const title = document.createElementNS(ns, 'title'); title.textContent = c.case + ' · ' + se.label + ' · ' + fmt(v) + ' µs'; circle.append(title);
        const choose = () => { selectedCase = c.index; renderAttention(); };
        circle.addEventListener('click', choose); circle.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(); } });
      });
    }
    box.replaceChildren(svg);
  }
  function stopSim(){clearInterval(simTimer);simTimer=null;$('sim-play').textContent='▶ Play illustration';}
  // This clock counts illustrative iterations, not measured GPU time.
  function renderSim(){
    const budgets=workloads[$('sim-workload').value],cap=Number($('sim-capacity').value),max=C.makespan(budgets,cap,false);
    simStep=Math.min(simStep,max);$('sim-iteration').textContent='Iteration '+simStep;
    [false,true].forEach(continuous=>{
      const name=continuous?'continuous':'fixed',state=C.simulate(budgets,cap,continuous,simStep),busy=state.slots.filter(id=>id!==null).length;
      replace(name+'-summary',el('span','',state.completed.length+' / '+budgets.length+' completed'),el('span','mono',busy+' / '+cap+' slots occupied'));
      const slots=state.slots.map((id,i)=>{
        const waiting=id===null&&state.waiting.length>0,slot=el('div','sim-slot'+(id!==null?' working':waiting?' idle-wait':''));
        const top=el('div','slot-top');top.append(el('span','slot-name','SLOT '+String(i+1).padStart(2,'0')),el('span','slot-state',id===null?'Idle':'Request '+(id+1)));
        const track=el('div','slot-track'),fill=el('span');fill.style.width=(id===null?0:state.progress[id]/budgets[id]*100)+'%';track.append(fill);
        slot.append(top,track,el('p','fine-print',id===null?(waiting?(continuous?'Refill at the next boundary':'Work is waiting in the queue'):'No assigned request'):state.progress[id]+' / '+budgets[id]+' output tokens'));return slot;
      });replace(name+'-sim-slots',...slots);
      replace(name+'-sim-queue',...(state.waiting.length?state.waiting.map(id=>el('span','queue-chip','R'+(id+1)+' · '+budgets[id])):[el('span','empty-state','Queue empty')]));
      $(name+'-message').textContent=state.finishStep!==null?'All requests finished at iteration '+state.finishStep+'.':continuous?'A freed slot admits the next request at the next iteration boundary.':busy<cap&&state.waiting.length?'Slots are free, but this group must finish before the next group starts.':'The current group runs until every member finishes.';
    });
    replace('workload-budgets',...budgets.map((n,i)=>el('span','queue-chip','R'+(i+1)+' · '+n+' tokens')));
    $('sim-step').disabled=simStep>=max;
    if(simStep>=max)stopSim();
  }
  function stepSim(){simStep++;renderSim();}
  function toggleSim(){if(simTimer){stopSim();return;}const budgets=workloads[$('sim-workload').value];if(simStep>=C.makespan(budgets,Number($('sim-capacity').value),false))simStep=0;$('sim-play').textContent='Ⅱ Pause illustration';renderSim();simTimer=setInterval(stepSim,$('sim-workload').value==='recorded'?90:650);}
  function sourceLink(url,text){const link=el('a','evidence-link',text||'Inspect committed source ↗');try{const parsed=new URL(url);if(parsed.protocol!=='https:'||parsed.hostname!=='github.com')throw Error();link.href=parsed.href;link.target='_blank';link.rel='noopener noreferrer';}catch{link.removeAttribute('href');link.textContent='Source URL unavailable';}return link;}
  function renderEvidence(){
    const g=data.generation,a=data.attention,m=data.measured;
    function card(eyebrow,title,rows,checks,url,path,linkText){const n=el('article','panel evidence-card');n.append(el('span','eyebrow',eyebrow),el('h2','',title));rows.forEach(([label,value])=>n.append(detailRow(label,value)));const ul=el('ul','check-list');checks.forEach(t=>ul.append(el('li','',t)));n.append(ul,url||!path?sourceLink(url,linkText):el('p','fine-print','Not in the repository. Local folder: '+path));return n;}
    const cards=[];
    if(m){
      const p=m.provenance,reps=m.replays.map(r=>r.config+' r'+r.repeat).join(', ');
      cards.push(card('GH200 SUITE RUN · '+p.run,'Fixed vs continuous, ladder, offered load',[
        ['GPU',p.device],['Model',p.model+' · '+p.precision],['Slurm job',p.slurm_job||'—'],['Host',p.host||'—'],['Tested commit',short(p.commit)+(p.tree_clean===false?' + uncommitted changes':p.tree_clean?' · clean tree':'')],['Recorded',p.date_utc||'—'],['Engine SHA-256',short(p.engine_sha256)],['Results folder',p.source_path]
      ],[p.workload.requests+' requests · '+fmtInt(p.workload.prompt_tokens)+' prompt tokens · '+fmtInt(p.workload.output_tokens)+' output tokens per configuration','Replays (median-throughput repeat of '+p.repeats+'): '+reps,'Slot lanes reconstructed from admission and finish times',m.load?m.load.length+' offered-load runs (Poisson arrivals)':'No offered-load table'],p.source_url,p.source_path,p.source_url&&!p.source_url.includes(p.run)?'Inspect committed run archive ↗':undefined));
      for(const l of m.ladders.filter(l=>l.key!=='gh200'))cards.push(card(l.label.toUpperCase()+' SUITE RUN','Optimization ladder on a second GPU',[
        ['GPU',l.device],['Tested commit',short(l.commit)+(l.tree_clean===false?' + uncommitted changes':l.tree_clean?' · clean tree':'')],['Recorded',l.date_utc||'—'],['Summary',l.source_path]
      ],[l.rows.length+' ladder configurations · median of '+l.repeats+' repeats','Same '+l.workload.requests+'-request workload as the GH200 ladder'],l.source_url,l.source_path));
      if(m.kernel_bench)cards.push(card('KERNEL BENCHMARK · '+m.kernel_bench.run,'Naive vs fast attention',[
        ['GPU',m.kernel_bench.device],['Compute capability',m.kernel_bench.compute_capability],['File',m.kernel_bench.source_path]
      ],[m.kernel_bench.rows.length+' phase / row / context cells',m.kernel_bench.rows.every(r=>r.agrees)?'Fast output agrees with naive in every cell':'Some cells disagree',m.kernel_bench.timing],m.kernel_bench.source_url,m.kernel_bench.source_path,'Inspect committed run archive ↗'));
    }
    const f=data.fixture;
    if(f){const sum=C.fixtureSummary(f),rows=C.fixtureCases(f),longest=rows.find(r=>r.case==='single-2047');
      cards.push(card('ATTENTION FIXTURE · '+f.run,'Cache + attention, both kernels',[
        ['Run owner',f.operator],['GPU',f.device],['Slurm job',f.slurm_job||'—'],['Tested commit',f.commit||'unrecorded'],['Stages',f.stages.map(x=>x.stage+' '+x.status).join(' · ')||'—'],['Folder',f.source_path]
      ],[sum.passed+' / '+sum.runs+' kernel-case runs passed ('+rows.length+' cases × 2 kernels)',sum.cacheMismatches+' cache mismatches · '+sum.outsideTolerance+' outputs outside tolerance',...(longest?['single-2047: original '+fmt(longest.naive.attention_us,1)+' µs, fast '+fmt(longest.fast.attention_us,1)+' µs ('+fmt(longest.speedup,1)+'×)']:[]),f.reports.fast.iterations+' timed repetitions · '+f.reports.fast.warmup_iterations+' warmups'],f.source_url,f.source_path));}
    replace('evidence-records',...cards,card('MIDPOINT RECORDING · NOV 10','Recorded fixed-batch schedule',[
      ['Run owner',g.operator],['Model',g.model+' · '+g.precision],['GPU',g.summary.device],['Cache layout',g.cache_layout],['Branch',g.branch],['Evidence commit',g.evidence_commit.slice(0,7)],['Tested source',g.tested_source]
    ],[...(g.reference ? [g.reference.greedy_matches+' / '+g.reference.comparisons+' greedy reference choices matched'] : []),g.requests.length+' recorded requests · '+g.summary.output_tokens+' generated tokens','Serial prefill · fixed-batch decode'],g.source_url),card('MIDPOINT RECORD · CUDA COMPONENT','Cache + attention, original kernel',[
      ['Run owner',a.operator],['GPU',a.report.device],['Cache layout',a.cache_layout],['Branch',a.branch],['Tested commit',a.tested_commit.slice(0,7)],['Toolchain',a.toolchain]
    ],[a.report.cases.filter(c=>c.status==='passed').length+' / '+a.report.cases.length+' scalar-reference cases passed',a.memcheck,a.report.iterations+' timed repetitions · '+a.report.warmup_iterations+' warmups'],a.source_url));
  }
  function dialog(title,paragraphs){document.querySelector('.dialog-heading h2').textContent=title;replace('dialog-content',...paragraphs.map(t=>el('p','',t)));$('about-dialog').showModal();}
  function loadBundle(bundle){C.validateBundle(bundle);pauseReplay();pauseMeasured();stopSim();data=bundle;prepareReplay();$('timeline-zoom').value='full';pauseReplay();selectedCase=data.attention.report.cases.length-1;renderReplay();prepareMeasured();setSource(data.measured?'measured':'midpoint');renderLadder();renderKernelBench();setAttSource(data.fixture?'fixture':'midpoint');renderEvidence();claimLimits();}
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.view)));
  document.querySelectorAll('[data-goto]').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.goto)));
  window.addEventListener('hashchange',()=>showView(location.hash.slice(1)));
  document.querySelectorAll('[data-source]').forEach(b=>b.addEventListener('click',()=>setSource(b.dataset.source)));
  document.querySelectorAll('[data-att-source]').forEach(b=>b.addEventListener('click',()=>setAttSource(b.dataset.attSource)));
  document.querySelectorAll('[data-chart-scale]').forEach(b=>b.addEventListener('click',()=>{chartScale=b.dataset.chartScale;setPressed('[data-chart-scale]','chartScale',chartScale);drawChart();}));
  document.querySelectorAll('[data-engine]').forEach(b=>b.addEventListener('click',()=>setEngine(b.dataset.engine)));
  $('m-play').addEventListener('click',toggleMeasured);
  $('m-reset').addEventListener('click',()=>{mTime=0;pauseMeasured();renderMeasuredTime();});
  $('m-next').addEventListener('click',mNextEvent);
  $('m-scrubber').addEventListener('input',()=>{pauseMeasured();mTime=Number($('m-scrubber').value);renderMeasuredTime();});
  $('about-measured').addEventListener('click',()=>{const m=data.measured;if(!m)return;const p=m.provenance;dialog('Reading the GH200 replay',[...m.notes,'Run '+p.run+(p.slurm_job?' (Slurm job '+p.slurm_job+')':'')+' on '+p.device+', commit '+short(p.commit)+'. '+(m.kernel_bench&&m.kernel_bench.run!==p.run?'The attention kernel table comes from run '+m.kernel_bench.run+'.':'')]);});
  $('play-replay').addEventListener('click',toggleReplay);
  $('reset-replay').addEventListener('click',()=>{time=0;pauseReplay();renderReplay();});
  $('replay-scrubber').addEventListener('input',()=>{pauseReplay();time=Number($('replay-scrubber').value);renderReplay();});
  function nextEvent(){const events=data.generation.requests.flatMap(r=>[r.queue_ms,r.ttft_ms,r.total_ms]).concat(data.generation.summary.elapsed_ms).sort((a,b)=>a-b);time=events.find(t=>t>time+.0001)??data.generation.summary.elapsed_ms;pauseReplay();renderReplay();}
  $('idle-event').addEventListener('click', () => {
    time = highlight.snapshot;
    pauseReplay();
    $('timeline-zoom').value = 'full';
    renderReplay();
  });
  $('next-event').addEventListener('click',nextEvent);
  $('timeline-zoom').addEventListener('change',renderReplay);
  $('compare-workload').addEventListener('click', () => {
    stopSim();
    if (highlight && !$('recorded-workload').hidden && [2, 4, 8].includes(capacity)) {
      $('sim-workload').value = 'recorded';
      $('sim-capacity').value = String(capacity);
      const firstBatch = workloads.recorded.slice(0, capacity).sort((a, b) => a - b);
      simStep = firstBatch[Math.ceil(capacity / 2) - 1] + 1;
    }
    showView('scheduler');
    renderSim();
    window.scrollTo(0, 0);
  });
  $('sim-play').addEventListener('click',toggleSim);$('sim-step').addEventListener('click',stepSim);$('sim-reset').addEventListener('click',()=>{stopSim();simStep=0;renderSim();});
  ['sim-workload','sim-capacity'].forEach(id=>$(id).addEventListener('change',()=>{stopSim();simStep=0;renderSim();}));
  $('open-architecture').addEventListener('click',()=>{pauseReplay();$('architecture-dialog').showModal();});
  $('about-replay').addEventListener('click',()=>dialog('Reading this replay',data.generation.notes.concat(data.attention.notes)));
  $('keyboard-help').addEventListener('click',()=>dialog('Presentation shortcuts',['1–5: switch views. Space: play or pause the current replay or sandbox. Right arrow: advance one event or iteration.','The GH200 replay opens when the continuous run has finished and fixed batching is still running; Replay runs starts both from zero on one clock. In the midpoint recording, Show idle slots jumps to the gap before the second batch. The sandbox uses its own illustrative iteration clock.','The expand button requests full screen when the browser supports it. All views also work offline from the downloaded repository.']));
  $('close-dialog').addEventListener('click',()=>$('about-dialog').close());
  $('about-dialog').addEventListener('click',e=>{if(e.target===$('about-dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
  $('present').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();else{document.body.classList.toggle('presentation');toast('Presentation layout toggled.');}}catch{document.body.classList.toggle('presentation');toast('Presentation layout toggled.');}});
  $('download-bundle').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));const a=el('a');a.href=url;a.download='observatory-replay.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  $('import-bundle').addEventListener('change',async e=>{const file=e.target.files[0];if(!file)return;try{if(file.size>2*1024*1024)throw Error('Choose a replay bundle smaller than 2 MiB.');loadBundle(JSON.parse(await file.text()));$('import-status').textContent='Loaded '+file.name+' locally.';toast('Replay data updated.');}catch(error){$('import-status').textContent=error.message;}finally{e.target.value='';}});
  document.addEventListener('keydown',e=>{if(e.altKey||e.ctrlKey||e.metaKey||e.target.isContentEditable||['INPUT','SELECT','TEXTAREA','BUTTON','A'].includes(e.target.tagName)||document.querySelector('dialog[open]'))return;
    if(/^[1-5]$/.test(e.key)){showView(VIEWS[Number(e.key)-1]);return;}
    const measuredReplay=view==='replay'&&source==='measured';
    if(e.key===' '&&(view==='replay'||view==='scheduler')){e.preventDefault();measuredReplay?toggleMeasured():view==='replay'?toggleReplay():toggleSim();}
    if(e.key==='ArrowRight'&&(view==='replay'||view==='scheduler')){e.preventDefault();measuredReplay?mNextEvent():view==='replay'?nextEvent():stepSim();}
  });
  new ResizeObserver(()=>{if(view==='attention')drawChart();}).observe($('attention-chart'));
  prepareReplay();renderReplay();prepareMeasured();setSource(data.measured?'measured':'midpoint');renderLadder();renderKernelBench();setAttSource(data.fixture?'fixture':'midpoint');renderEvidence();claimLimits();renderSim();showView(location.hash.slice(1));
})();
