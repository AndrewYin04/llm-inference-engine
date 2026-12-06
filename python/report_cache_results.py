"""Regenerate report figures from committed GH200 archives and cache evidence."""
from pathlib import Path
import csv
import io
import json
import statistics
import tarfile
import tempfile
import sqlite3
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / '379k-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report' / 'figures'
GEN = ROOT / 'report' / 'generated'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', metadata={'CreationDate': None})
    fig.savefig(OUT / (name + '.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

archive = ROOT / 'docs/validation-results/vista-gh200-20261128/archive'
parts = sorted(archive.glob('vista-1177672.tar.gz.part-*'))
with tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in parts)), mode='r:gz') as tar:
    suite = json.load(tar.extractfile('vista-1177672/bench/summary.json'))
    database = tar.extractfile('vista-1177672/nsys-optimized.sqlite').read()
    trace_summary = json.load(tar.extractfile('vista-1177672/nsys-optimized.jsonl.summary.json'))

rows = suite['tables']['batch']
fig, ax = plt.subplots(figsize=(5.7, 2.65))
for policy, marker, color, style in [('fixed','s','0.45','--'),('continuous','o','0.05','-')]:
    group = [r for r in rows if r['policy'] == policy]
    base = float(group[0]['tokens_per_second'])
    ax.plot([int(r['slots']) for r in group], [float(r['tokens_per_second']) / base for r in group],
            marker=marker, color=color, linestyle=style, label=policy)
ax.plot([1,16],[1,16], ':', color='0.65', label='ideal linear')
ax.set(xlabel='Maximum active requests (slots)', ylabel='Speedup over one slot', xticks=[1,2,4,8,16])
ax.legend(frameon=False, fontsize=11); ax.grid(alpha=.18)
save(fig,'batch-scaling')

fig, ax = plt.subplots(figsize=(5.7, 2.6))
for label, variant, marker, color in [('original attention','naive','s','0.45'),
                                     ('fast attention','fast','o','0.05')]:
    group = [r for r in suite['tables']['context'] if r['attention'] == variant]
    ax.plot([r['final_context'] for r in group], [r['decode_gpu_ms_per_step'] for r in group],
            marker=marker,color=color,label=label)
ax.set(xlabel='Prompt + output budget (tokens)',ylabel='Decode GPU time (ms/step)',xticks=[576,768,1024])
ax.legend(frameon=False);ax.grid(alpha=.18)
save(fig,'context-scaling')

# CPU/GPU time accounting: exact components from the median-elapsed run.
fig, ax = plt.subplots(figsize=(5.7, 2.4))
for y, config in enumerate(['continuous-naive','preset-optimized']):
    runs=[r for r in suite['runs'] if r['label'].startswith('ladder-'+config+'-')]
    run=sorted(runs,key=lambda r:r['summary']['elapsed_ms'])[1]
    s=run['summary'];left=0
    pieces=[('GPU forward span',s['gpu_busy_ms'],'0.25',''),
            ('Host executor overhead',s['host_overhead_ms'],'0.65','//'),
            ('Outside executor',s['executor_idle_ms'],'white','xx')]
    assert abs(sum(v for _,v,_,_ in pieces)-s['elapsed_ms'])<1e-5
    for label, value, color, hatch in pieces:
        ax.barh(y,value/1000,left=left,color=color,hatch=hatch,edgecolor='black',height=.5,
                label=label if y==0 else None)
        left += value/1000
    ax.text(left+.05,y,f'{left:.3f} s',va='center',fontsize=11)
ax.set(yticks=[0,1],yticklabels=['Original continuous','Optimized preset'],xlabel='Request-processing wall time (s)')
ax.set_xlim(0,5.6);ax.invert_yaxis();ax.legend(loc='lower right',frameon=False,fontsize=10)
save(fig,'phase-accounting')

# Real Nsight trace: scheduler call, CPU synchronization waits, GPU work/copies.
with tempfile.TemporaryDirectory() as directory:
    database_path = Path(directory) / 'trace.sqlite'
    database_path.write_bytes(database)
    con=sqlite3.connect(database_path)
    nvtx=con.execute('select n.start,n.end,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null order by start').fetchall()
    last_prefill=max(i for i,r in enumerate(nvtx) if r[2] and r[2].startswith('prefill'))
    windows=nvtx[last_prefill:last_prefill+3]
    start,end=windows[0][0],windows[-1][1]
    kernels=con.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL where end>? and start<?',(start,end)).fetchall()
    graphs=con.execute('select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where end>? and start<?',(start,end)).fetchall()
    copies=con.execute('select start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where end>? and start<?',(start,end)).fetchall()
    waits=con.execute("select r.start,r.end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where s.value like '%Synchronize%' and r.end>? and r.start<?",(start,end)).fetchall()
    fig, ax=plt.subplots(figsize=(5.7,2.55))
    def lane(intervals,y,color):
        for a,b in intervals:
            a=max(a,start);b=min(b,end)
            ax.broken_barh([((a-start)/1e6,(b-a)/1e6)],(y-.27,.54),facecolors=color,edgecolors=color,linewidth=.3)
    lane([(a,b) for a,b,_ in windows],5,'0.75')
    lane(waits,4,'0.35');lane(kernels,3,'0.1');lane(graphs,2,'0.5')
    lane([(a,b) for a,b,k in copies if k==1],1,'0.2')
    lane([(a,b) for a,b,k in copies if k==2],0,'0.2')
    ax.set(yticks=range(6),yticklabels=['Direct D2H','Direct H2D','GPU graph span','Direct kernels','CPU sync wait','Scheduler call'],
           xlabel='Time from selected window start (ms)',xlim=(0,(end-start)/1e6),ylim=(-.6,5.7))
    ax.grid(axis='x',alpha=.18)
    save(fig,'nsight-phases')
    con.close()

path=ROOT / 'docs/validation-results/vista-cache-fusion-20261130'
runs=[json.loads((path/name).read_text()) for name in ['fusion.json','fusion-repeat-2.json','fusion-repeat-3.json','fusion-repeat-4.json']]
records=[]
for i,c in enumerate(runs[0]['cases']):
    values=[r['cases'][i]['speedup'] for r in runs]
    records.append({'case':f"{'D' if c['phase']=='decode' else 'P'}{c['rows']}-f{int(c['rope_factor'])}",
                    'median':statistics.median(values),'min':min(values),'max':max(values)})
with (GEN/'cache-fusion.csv').open('w', newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]), lineterminator='\n');w.writeheader();w.writerows(records)
fig,ax=plt.subplots(figsize=(5.7,2.65))
y=[r['median'] for r in records]
ax.bar(range(6),y,color='0.65',edgecolor='black',width=.65,
       yerr=[[r['median']-r['min'] for r in records],[r['max']-r['median'] for r in records]],capsize=3)
ax.axhline(1,color='black',linestyle=':',linewidth=1)
ax.set(xticks=range(6),xticklabels=[r['case'] for r in records],ylabel='Separate / fused latency',ylim=(0,1.52))
for i,v in enumerate(y):ax.text(i,v+.075,f'{v:.2f}x',ha='center',fontsize=11)
ax.set_xlabel('D = decode rows, P = packed prompt tokens\nf = RoPE factor')
save(fig,'cache-fusion')

print('Generated five evidence figures from committed GH200 records.')
