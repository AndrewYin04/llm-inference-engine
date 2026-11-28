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
  function showView(name) {
    if (!['replay','attention','scheduler','evidence'].includes(name)) name = 'replay';
    view = name;
    document.querySelectorAll('.view').forEach(n => { n.hidden = n.id !== 'view-' + name; });
    document.querySelectorAll('[data-view]').forEach(n => { n.classList.toggle('selected', n.dataset.view === name); if(n.dataset.view === name) n.setAttribute('aria-current','page'); else n.removeAttribute('aria-current'); });
    if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
    if(name !== 'replay') pauseReplay();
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
  function renderAttention() {
    const a = data.attention, report = a.report, cases = report.cases, c = cases[selectedCase];
    const passed = cases.filter(x => x.status==='passed').length;
    document.querySelector('#view-attention .badge').textContent = passed+' / '+cases.length+' cases passed';
    const values = document.querySelectorAll('#view-attention .metric-value');
    values[0].replaceChildren(document.createTextNode(cases.reduce((n,x)=>n+x.cache_mismatches,0)+' '),el('small','','mismatches'));
    values[1].replaceChildren(document.createTextNode(cases.reduce((n,x)=>n+x.outside_tolerance,0)+' '),el('small','','outside tolerance'));
    values[2].textContent = a.memcheck === 'ERROR SUMMARY: 0 errors' ? 'Clean' : 'Unverified';
    values[3].replaceChildren(document.createTextNode(report.iterations+' '),el('small','','repetitions'));
    const rows = cases.map((item,i) => {
      const row = el('tr',i===selectedCase?'selected':'');
      const td = el('td'), button = el('button','case-button',item.case); button.type='button'; button.setAttribute('aria-pressed',String(i===selectedCase)); button.addEventListener('click',()=>{selectedCase=i;renderAttention();}); td.append(button); row.append(td);
      const lo=Math.min(...item.context_lengths),hi=Math.max(...item.context_lengths);
      [item.batch_size,lo===hi?lo:lo+'–'+hi,fmt(item.attention_us)+' µs',fmt(item.kv_append_us)+' µs',item.max_absolute_error===0?'0':item.max_absolute_error.toExponential(2)].forEach(v=>row.append(el('td','mono',v)));
      return row;
    }); replace('attention-cases',...rows);
    const heading=el('div','case-heading');heading.append(el('span','eyebrow','SELECTED CASE'),el('h2','case-title',c.case));
    const timing=el('div','case-time');timing.append(document.createTextNode(fmt(c.attention_us)),el('small','',' µs attention'));
    const mini=el('div','mini-slots');
    for(let i=0;i<16;i++){const used=c.slots.includes(i),n=el('div','mini-slot'+(used?' used':''),String(i).padStart(2,'0'));n.title='Slot '+i+(used?' · context '+c.context_lengths[c.slots.indexOf(i)]:' · untouched');mini.append(n);}
    replace('case-detail',heading,timing,detailRow('Requests / layer',c.batch_size+' / '+c.layer),detailRow('KV append',fmt(c.kv_append_us)+' µs'),detailRow('Max absolute error',c.max_absolute_error===0?'0':c.max_absolute_error.toExponential(3)),detailRow('Cache mismatches',c.cache_mismatches),mini,el('p','fine-print','Highlighted cache slots contain active requests. All unused cache elements were checked for unintended writes.'));
    drawChart();
  }
  function drawChart() {
    const box=$('attention-chart');if(box.clientWidth<1)return;
    const points=data.attention.report.cases.map((c,i)=>({...c,index:i})).filter(c=>c.batch_size===1).sort((a,b)=>a.context_lengths[0]-b.context_lengths[0]);
    const width=box.clientWidth,height=280,p={l:49,r:18,t:20,b:44},xMax=Math.max(2048,...points.map(c=>c.context_lengths[0])),yMax=Math.ceil(Math.max(...points.map(c=>c.attention_us))/500)*500;
    const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 '+width+' '+height);svg.setAttribute('role','group');svg.setAttribute('aria-label','Measured single-request attention time against context length');
    function s(tag,attrs,text){const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.append(n);return n;}
    const x=n=>p.l+n/xMax*(width-p.l-p.r),y=n=>height-p.b-n/yMax*(height-p.b-p.t);
    for(let n=0;n<=4;n++){const val=yMax*n/4;s('line',{x1:p.l,x2:width-p.r,y1:y(val),y2:y(val),stroke:'#303a33','stroke-dasharray':'3 5'});s('text',{x:p.l-10,y:y(val)+3,fill:'#a2afa5','text-anchor':'end','font-size':9,'font-family':'monospace'},fmt(val,0));}
    [0,512,1024,1536,2048].filter(n=>n<=xMax).forEach(n=>s('text',{x:x(n),y:height-23,fill:'#a2afa5','text-anchor':'middle','font-size':9,'font-family':'monospace'},String(n)));
    s('text',{x:p.l,y:11,fill:'#a2afa5','font-size':9,'font-family':'monospace'},'ATTENTION (µs)');s('text',{x:width-p.r,y:height-3,fill:'#a2afa5','text-anchor':'end','font-size':9,'font-family':'monospace'},'CONTEXT (tokens)');
    s('polyline',{points:points.map(c=>x(c.context_lengths[0])+','+y(c.attention_us)).join(' '),fill:'none',stroke:'#76c7b4','stroke-width':2});
    points.forEach(c=>{const circle=s('circle',{cx:x(c.context_lengths[0]),cy:y(c.attention_us),r:c.index===selectedCase?7:5,fill:c.index===selectedCase?'#eda36d':'#76c7b4',stroke:'#171d1a','stroke-width':2,tabindex:0,role:'button','aria-label':c.case+': '+fmt(c.attention_us)+' microseconds',class:'chart-point'});const title=document.createElementNS(ns,'title');title.textContent=c.case+' · '+fmt(c.attention_us)+' µs';circle.append(title);const choose=()=>{selectedCase=c.index;renderAttention();};circle.addEventListener('click',choose);circle.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose();}});});box.replaceChildren(svg);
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
  function sourceLink(url){const link=el('a','evidence-link','Inspect committed source ↗');try{const parsed=new URL(url);if(parsed.protocol!=='https:'||parsed.hostname!=='github.com')throw Error();link.href=parsed.href;link.target='_blank';link.rel='noopener noreferrer';}catch{link.removeAttribute('href');link.textContent='Source URL unavailable';}return link;}
  function renderEvidence(){
    const g=data.generation,a=data.attention;
    function card(eyebrow,title,rows,checks,url){const n=el('article','panel evidence-card');n.append(el('span','eyebrow',eyebrow),el('h2','',title));rows.forEach(([label,value])=>n.append(detailRow(label,value)));const ul=el('ul','check-list');checks.forEach(t=>ul.append(el('li','',t)));n.append(ul,sourceLink(url));return n;}
    replace('evidence-records',card('FULL-MODEL EXECUTION','Recorded fixed-batch schedule',[
      ['Run owner',g.operator],['Model',g.model+' · '+g.precision],['GPU',g.summary.device],['Cache layout',g.cache_layout],['Branch',g.branch],['Evidence commit',g.evidence_commit.slice(0,7)],['Tested source',g.tested_source]
    ],[...(g.reference ? [g.reference.greedy_matches+' / '+g.reference.comparisons+' greedy reference choices matched'] : []),g.requests.length+' recorded requests · '+g.summary.output_tokens+' generated tokens','Serial prefill · fixed-batch decode'],g.source_url),card('CUDA COMPONENT VALIDATION','Cache + attention',[
      ['Run owner',a.operator],['GPU',a.report.device],['Cache layout',a.cache_layout],['Branch',a.branch],['Tested commit',a.tested_commit.slice(0,7)],['Toolchain',a.toolchain]
    ],[a.report.cases.filter(c=>c.status==='passed').length+' / '+a.report.cases.length+' scalar-reference cases passed',a.memcheck,a.report.iterations+' timed repetitions · '+a.report.warmup_iterations+' warmups'],a.source_url));
  }
  function dialog(title,paragraphs){document.querySelector('.dialog-heading h2').textContent=title;replace('dialog-content',...paragraphs.map(t=>el('p','',t)));$('about-dialog').showModal();}
  function loadBundle(bundle){C.validateBundle(bundle);pauseReplay();stopSim();data=bundle;prepareReplay();$('timeline-zoom').value='full';pauseReplay();selectedCase=data.attention.report.cases.length-1;renderReplay();renderAttention();renderEvidence();}
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.view)));
  document.querySelectorAll('[data-goto]').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.goto)));
  window.addEventListener('hashchange',()=>showView(location.hash.slice(1)));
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
  $('keyboard-help').addEventListener('click',()=>dialog('Presentation shortcuts',['1–4: switch views. Space: play or pause the current replay or sandbox. Right arrow: advance one event or iteration.','Use 0.05× to slow down the recorded run. Show idle slots jumps to the gap before the second batch. The sandbox uses its own illustrative iteration clock.','The expand button requests full screen when the browser supports it. All views also work offline from the downloaded repository.']));
  $('close-dialog').addEventListener('click',()=>$('about-dialog').close());
  $('about-dialog').addEventListener('click',e=>{if(e.target===$('about-dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
  $('present').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();else{document.body.classList.toggle('presentation');toast('Presentation layout toggled.');}}catch{document.body.classList.toggle('presentation');toast('Presentation layout toggled.');}});
  $('download-bundle').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));const a=el('a');a.href=url;a.download='observatory-replay.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  $('import-bundle').addEventListener('change',async e=>{const file=e.target.files[0];if(!file)return;try{if(file.size>2*1024*1024)throw Error('Choose a replay bundle smaller than 2 MiB.');loadBundle(JSON.parse(await file.text()));$('import-status').textContent='Loaded '+file.name+' locally.';toast('Replay data updated.');}catch(error){$('import-status').textContent=error.message;}finally{e.target.value='';}});
  document.addEventListener('keydown',e=>{if(e.altKey||e.ctrlKey||e.metaKey||e.target.isContentEditable||['INPUT','SELECT','TEXTAREA','BUTTON','A'].includes(e.target.tagName)||document.querySelector('dialog[open]'))return;
    if(['1','2','3','4'].includes(e.key)){showView(['replay','attention','scheduler','evidence'][Number(e.key)-1]);return;}
    if(e.key===' '&&(view==='replay'||view==='scheduler')){e.preventDefault();view==='replay'?toggleReplay():toggleSim();}
    if(e.key==='ArrowRight'&&(view==='replay'||view==='scheduler')){e.preventDefault();view==='replay'?nextEvent():stepSim();}
  });
  new ResizeObserver(()=>{if(view==='attention')drawChart();}).observe($('attention-chart'));
  prepareReplay();renderReplay();renderAttention();renderEvidence();renderSim();showView(location.hash.slice(1));
})();
