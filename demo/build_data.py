"""Build the static replay bundle from small, committed evidence files."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git_file(ref, path):
    return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT).decode()


MIDPOINT_COMMIT = 'a96927744dec2061fd0cad63bd080092b3ad4047'
TIMING_DIR = 'docs/validation-results/vista-fixed-batch-demo-20261110'
TEXT_DIR = 'docs/validation-results/vista-midpoint-text-demo-20261110'
GITHUB_TREE = 'https://github.com/AndrewYin04/llm-inference-engine/tree'


SCHEMA_VERSION = 2
# Ladder configs replayed in the Execution view, by (policy, engine). The first
# name present in the run wins: newer suites call the optimized continuous run
# `preset-optimized`; run 1176854 only has `+cuda-graphs`.
REPLAY_CONFIGS = [
    ('fixed', 'original', ['fixed-naive']),
    ('continuous', 'original', ['continuous-naive']),
    ('fixed', 'optimized', ['fixed-optimized']),
    ('continuous', 'optimized', ['preset-optimized', '+cuda-graphs']),
]


def r2(value):
    return round(float(value), 2)


GITHUB_MAIN = GITHUB_TREE + '/main'
VALIDATION_DIR = ROOT / 'docs/validation-results'
DEFAULT_FIXTURE = VALIDATION_DIR / 'vista-gh200-20261128/attention-fixture-1177696'


def archived_run(job):
    """Committed folder whose README lists Slurm `job` in its run table, with that row's commit.

    Run archives under docs/validation-results/<folder>/ carry a README table
    `| Job | Commit | ... |`; results/ itself is not committed.
    """
    if not job:
        return None
    for readme in sorted(VALIDATION_DIR.glob('*/README.md')):
        match = re.search(r'^\| ' + re.escape(str(job)) + r' \| ([0-9a-f]{7,40}) \|', readme.read_text(encoding='utf-8'), re.M)
        if match:
            rel = readme.parent.relative_to(ROOT).as_posix()
            return {'path': rel, 'url': f'{GITHUB_MAIN}/{rel}', 'commit': match[1]}
    return None


def run_job(name):
    match = re.search(r'(\d{6,})$', name)
    return match[1] if match else None


def fixture_record(directory):
    """Tu's model-free attention fixture, one report per kernel, as committed."""
    directory = Path(directory).resolve()
    reports, digests = {}, {}
    for kernel in ('naive', 'fast'):
        raw = (directory / f'attention-fixture-{kernel}.json').read_bytes()
        report = json.loads(raw)
        if report.get('kernel') != kernel or any(c.get('kernel') != kernel for c in report['cases']):
            raise ValueError(f'attention-fixture-{kernel}.json does not report kernel {kernel}')
        reports[kernel], digests[kernel] = report, hashlib.sha256(raw).hexdigest()
    if [c['case'] for c in reports['naive']['cases']] != [c['case'] for c in reports['fast']['cases']]:
        raise ValueError('The two fixture reports cover different cases')
    stages = []
    stages_file = directory / 'stages.tsv'
    if stages_file.is_file():
        for line in stages_file.read_text(encoding='utf-8').splitlines()[1:]:
            parts = line.split('\t')
            if len(parts) >= 2:
                stages.append({'stage': parts[0], 'status': parts[1]})
    job = run_job(directory.name) or next((run_job(f.stem) for f in directory.glob('vista-*.out')), None)
    archive = archived_run(job)
    rel = repo_path(directory)
    return {
        'run': directory.name,
        'slurm_job': job,
        'commit': archive['commit'] if archive else None,
        'device': reports['fast']['device'],
        'operator': 'Tu Duong',
        'source_path': rel,
        'source_url': f'{GITHUB_MAIN}/{rel}' if tracked_url(directory) else None,
        'stages': stages,
        'reports': reports,
        'report_sha256': digests,
    }


def tracked_url(path):
    """GitHub tree URL for a repo path if its last commit is on a pushed branch, else None."""
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    try:
        commit = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', rel], cwd=ROOT, text=True).strip()
        if not commit or not subprocess.check_output(['git', 'branch', '-r', '--contains', commit], cwd=ROOT, text=True).strip():
            return None
    except (subprocess.CalledProcessError, OSError):
        return None
    return f'{GITHUB_TREE}/{commit}/{rel}'


def repo_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def env_provenance(env_log):
    """Commit, tree state and date recorded by the suite's env stage."""
    if not env_log.is_file():
        return {'commit': None, 'tree_clean': None, 'date_utc': None}
    text = env_log.read_text(encoding='utf-8', errors='replace')
    commit = re.search(r'rev-parse HEAD\n([0-9a-f]{40})\n', text)
    status = re.search(r'status --porcelain\n(.*?)(?=^\+ )', text, re.M | re.S)
    date = re.search(r'^\+ date -u\n(.+)$', text, re.M)
    return {
        'commit': commit[1] if commit else None,
        'tree_clean': (status[1].strip() == '') if status else None,
        'date_utc': date[1].strip() if date else None,
    }


def ladder_rows(summary):
    keys = ['config', 'change', 'policy', 'slots']
    numbers = {'tokens_per_second': 2, 'p95_latency_s': 4, 'p95_ttft_s': 4, 'decode_gpu_ms_per_step': 3,
               'slot_occupancy': 4, 'speedup_vs_serial_naive': 3}
    rows = []
    for row in summary['tables']['ladder']:
        out = {k: row[k] for k in keys}
        out.update({k: round(float(row[k]), d) for k, d in numbers.items()})
        out['decode_steps'] = int(row['decode_steps'])
        out['runs'] = int(row['runs'])
        rows.append(out)
    return rows


def suite_device(summary):
    devices = {run['summary']['device'] for run in summary.get('runs', []) if 'summary' in run}
    if len(devices) != 1:
        raise ValueError(f'Expected one device in the suite summary, found {sorted(devices)}')
    return devices.pop()


def ladder_record(key, label, summary_path):
    summary_path = Path(summary_path)
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    meta = summary['metadata']
    env = env_provenance(summary_path.parent.parent / 'env.log')
    return {
        'key': key,
        'label': label,
        'device': suite_device(summary),
        'source_path': repo_path(summary_path),
        'source_url': tracked_url(summary_path.parent),
        'slurm_job': meta.get('slurm_job'),
        'commit': env['commit'],
        'tree_clean': env['tree_clean'],
        'date_utc': env['date_utc'],
        'repeats': meta['repeats'],
        'workload': meta['mixed_workload'],
        'rows': ladder_rows(summary),
    }


def median_repeat(runs_dir, config):
    pattern = re.compile(r'ladder-' + re.escape(config) + r'-r(\d+)\.jsonl\.summary\.json')
    repeats = []
    for path in runs_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            summary = json.loads(path.read_text(encoding='utf-8'))
            repeats.append((summary['tokens_per_second'], int(match[1]), path, summary))
    if not repeats:
        return None
    repeats.sort()
    tps, repeat, path, summary = repeats[(len(repeats) - 1) // 2]
    return repeat, len(repeats), path, summary


def measured_replay(runs_dir, policy, engine, names):
    for config in names:
        found = median_repeat(runs_dir, config)
        if found:
            break
    else:
        raise ValueError(f'No ladder run for any of {names} in {runs_dir}')
    repeat, count, summary_path, s = found
    jsonl = summary_path.with_name(summary_path.name.removesuffix('.summary.json'))
    requests = []
    for line in jsonl.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        requests.append({
            'id': int(r['id']),
            'arrival_ms': r2(r['arrival_ms']),
            'admitted_ms': r2(r['admitted_at_ms']),
            'first_token_ms': r2(r['arrival_ms'] + r['ttft_ms']),
            'finished_ms': r2(r['finished_at_ms']),
            'prefill_ms': r2(r['prefill_ms']),
            'output_token_count': len(r['output_tokens']),
            'finish_reason': r['finish_reason'],
        })
    requests.sort(key=lambda r: r['id'])
    if len(requests) != s['requests'] or sum(r['output_token_count'] for r in requests) != s['output_tokens']:
        raise ValueError(f'{jsonl.name} disagrees with its summary')
    expected = 'continuous_batch' if policy == 'continuous' else 'fixed_batch'
    if s['scheduler'] != expected:
        raise ValueError(f'{jsonl.name}: scheduler {s["scheduler"]}, expected {expected}')
    return {
        'key': policy + '-' + engine,
        'policy': policy,
        'engine': engine,
        'config': config,
        'repeat': repeat,
        'repeats': count,
        'file': jsonl.name,
        'summary': {
            'device': s['device'],
            'scheduler': s['scheduler'],
            'batch_size': s['batch_size'],
            'requests': s['requests'],
            'output_tokens': s['output_tokens'],
            'tokens_per_second': r2(s['tokens_per_second']),
            'elapsed_ms': r2(s['elapsed_ms']),
            'p50_total_ms': r2(s['total_ms']['p50']),
            'p95_total_ms': r2(s['p95_total_ms']),
            'p95_ttft_ms': r2(s['ttft_ms']['p95']),
            'decode_steps': s['decode_steps'],
            'slot_occupancy': round(s['slot_occupancy'], 4),
            'mean_decode_batch': round(s['mean_decode_batch'], 3),
            'prefill': s.get('prefill'),
            'prefill_calls': s.get('prefill_calls'),
            'engine': s['engine'],
        },
        'requests': requests,
    }


def kernel_bench(path):
    k = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = [{
        'phase': a['phase'], 'rows': a['rows'], 'context': a['context'],
        'naive_us': r2(a['naive_us']), 'fast_us': r2(a['fast_us']), 'speedup': round(a['speedup'], 2),
        'agrees': bool(a['fast_vs_naive']['agrees']), 'outside_tolerance': int(a['fast_vs_naive']['outside_tolerance']),
    } for a in k['attention']]
    return {'device': k['device'], 'compute_capability': str(k['compute_capability']),
            'timing': k['timing'], 'run': Path(path).resolve().parent.name,
            'source_path': repo_path(path),
            'source_url': (archived_run(run_job(Path(path).resolve().parent.name)) or {}).get('url'),
            'rows': rows}


def report_paragraph(report, heading):
    """First paragraph under a '## heading' in the suite's report.md, or None."""
    if not report.is_file():
        return None
    match = re.search(r'^## ' + re.escape(heading) + r'\n\n(.+?)\n\n', report.read_text(encoding='utf-8'), re.M | re.S)
    return ' '.join(match[1].split()) if match else None


def build_measured(gh200_dir, turing_summary=None, kernel_bench_path=None):
    gh200_dir = Path(gh200_dir).resolve()
    summary = json.loads((gh200_dir / 'bench/summary.json').read_text(encoding='utf-8'))
    meta = summary['metadata']
    env = env_provenance(gh200_dir / 'env.log')
    runs_dir = gh200_dir / 'bench/runs'
    replays = [measured_replay(runs_dir, *spec) for spec in REPLAY_CONFIGS]
    ladders = [ladder_record('gh200', 'GH200', gh200_dir / 'bench/summary.json')]
    if turing_summary:
        ladders.append(ladder_record('turing', 'GTX 1650 Ti', turing_summary))
    kernel_bench_path = Path(kernel_bench_path) if kernel_bench_path else gh200_dir / 'kernel-bench.json'
    kernels = kernel_bench(kernel_bench_path) if kernel_bench_path.is_file() else None
    load = [{
        'load': row['load'], 'arrivals_per_s': r2(row['arrivals_per_s']), 'policy': row['policy'],
        'tokens_per_second': r2(row['tokens_per_second']), 'p50_latency_s': round(row['p50_latency_s'], 4),
        'p95_latency_s': round(row['p95_latency_s'], 4), 'p95_ttft_s': round(row['p95_ttft_s'], 4),
        'output_tokens': row['output_tokens'], 'runs': row['runs'],
    } for row in summary['tables']['load']]
    return {
        'provenance': {
            'run': gh200_dir.name,
            'kernel_bench_run': kernels['run'] if kernels else None,
            'source_path': repo_path(gh200_dir),
            'source_url': (archived_run(meta.get('slurm_job')) or {}).get('url') or tracked_url(gh200_dir),
            'slurm_job': meta.get('slurm_job'),
            'device': replays[0]['summary']['device'],
            'host': meta.get('host'),
            'commit': env['commit'],
            'tree_clean': env['tree_clean'],
            'date_utc': env['date_utc'],
            'engine_sha256': meta.get('engine_sha256'),
            'model': 'Llama 3.2 1B Instruct',
            'precision': 'BF16',
            'workload': meta['mixed_workload'],
            'ignore_eos': meta.get('ignore_eos'),
            'repeats': meta['repeats'],
            'seed': meta.get('seed'),
        },
        'replays': replays,
        'ladders': ladders,
        'load': load,
        'load_description': report_paragraph(gh200_dir / 'bench/report.md', 'Offered load'),
        **({'kernel_bench': kernels} if kernels else {}),
        'notes': [
            'All 64 requests arrive at t = 0 and compete for 16 KV-cache slots. EOS is ignored, so every configuration generates the same tokens.',
            'Prompts are random token IDs, so the generated text is meaningless and is not shown.',
            'Each replay is the median-throughput repeat of its configuration. Times are milliseconds from the start of the run, rounded to 0.01 ms.',
            'The engine logs admission, first-token and finish times per request, but not slot numbers. Slot lanes are reconstructed: a request takes the lowest free slot when it is admitted, and its slot frees when it finishes.',
        ],
    }


def build(generation_ref=MIDPOINT_COMMIT, gh200=None, turing=None, kernel_bench_path=None, fixture=None):
    commit = subprocess.check_output(['git', 'rev-parse', generation_ref], cwd=ROOT, text=True).strip()
    timings = list(csv.DictReader(git_file(commit, TIMING_DIR + '/timings-from-transcript.csv').splitlines()))
    terminal = git_file(commit, TEXT_DIR + '/terminal-output.txt')
    token_count = sum(int(row['output_tokens']) for row in timings)
    summary, = [
        obj for match in re.finditer(r'^\{\n  "batch_size": .*?^\}', terminal, re.M | re.S)
        if (obj := json.loads(match[0]))['output_tokens'] == token_count
        and obj['requests'] == len(timings)
    ]
    summary.pop('model_dir', None)

    requests = []
    for row in timings:
        request_id = int(row['id'])
        group = int(row['group'])
        if group != len(requests) // summary['batch_size'] + 1:
            raise ValueError('Unexpected fixed-batch group order')
        start, first, finish = (float(row[key]) for key in ('prefill_start_ms', 'first_token_ms', 'finish_ms'))
        requests.append({
            'id': request_id,
            'queue_ms': start,
            'ttft_ms': first,
            'prefill_ms': round(first - start, 2),
            'total_ms': finish,
            'output_token_count': int(row['output_tokens']),
        })

    transcript = git_file(commit, TEXT_DIR + '/demo-transcript.txt')
    text_summary = json.loads(git_file(commit, TEXT_DIR + '/summary-from-transcript.json'))
    text_prompts = {p['id']: p['prompt'] for p in json.loads(git_file(commit, TEXT_DIR + '/prompts-from-transcript.json'))}
    answers = []
    for match in re.finditer(r'^REQUEST (\d+)\nPrompt: ([^\n]*)\nAnswer: (.*?)\nTokens: (\d+) \| Stop: (eos|length)$', transcript, re.M | re.S):
        request_id, prompt, answer, count, reason = match.groups()
        if text_prompts[int(request_id)] != prompt:
            raise ValueError('Prompt differs from the transcript')
        answers.append({'id': int(request_id), 'prompt': prompt, 'text': answer,
                        'output_token_count': int(count), 'finish_reason': reason})
    if len(answers) != text_summary['requests'] or sum(r['output_token_count'] for r in answers) != text_summary['output_tokens']:
        raise ValueError('Transcript answers disagree with the summary')
    directory = ROOT / 'docs/checkpoint-evidence/attention-20261110-142939'
    attention_raw = (directory / 'attention.json').read_bytes()
    attention = json.loads(attention_raw)
    memcheck = (directory / 'memcheck.log').read_text()
    if 'ERROR SUMMARY: 0 errors' not in memcheck:
        raise ValueError('Missing clean memcheck summary')
    measured = build_measured(gh200, turing, kernel_bench_path) if gh200 else None
    if fixture:
        attention_scope = ('This November 10 run timed the original attention kernel only; the fast kernel did not exist yet. '
                           'The later GH200 fixture run times both kernels on the same six cases.')
    elif measured:
        attention_scope = 'This November 10 run timed the original attention kernel only. The naive-versus-fast timings come from the later GH200 kernel benchmark.'
    else:
        attention_scope = 'No optimization speedup or continuous-scheduling result has been measured.'
    bundle = {
        'schema_version': SCHEMA_VERSION,
        'generation': {
            'title': 'Eight requests, four slots',
            'recorded_date': '2026-11-10',
            'operator': 'Rayaan Hasan',
            'branch': 'feature/basic-gpu-inference',
            'evidence_commit': commit,
            'tested_source': 'Terminal transcript · build hash unavailable',
            'cache_layout': 'Unverified for this run',
            'model': 'Llama 3.2 1B Instruct',
            'precision': 'BF16',
            'summary': summary,
            'prefill_timing': {'clock': 'host_wall', 'warmup_controlled': False},
            'requests': requests,
            'source_url': f'{GITHUB_TREE}/{commit}/{TIMING_DIR}',
            'notes': [
                'Eight requests used the same short prompt, with alternating 8- and 128-token output limits.',
                'The timeline uses the terminal timing table rounded to 0.01 ms. Slot assignments are reconstructed from the fixed groups and are logical request slots.',
                'Decode spans include waits between steps. Prefill durations cover host wall-clock calls. The run did not isolate startup overhead.',
                'One scheduling smoke run. A separate eight-prompt transcript provides text output without request timings.',
            ],
        },
        'text_sample': {
            'requests': answers,
            'source_url': f'{GITHUB_TREE}/{commit}/{TEXT_DIR}',
        },
        'attention': {
            'report': attention,
            'operator': 'Tu Duong',
            'branch': 'feature/tu-attention-checkpoint',
            'tested_commit': (directory / 'git-head.txt').read_text().strip(),
            'evidence_commit': 'f32b6be5a52eb6294ad0609b36679093a4f2ecb8',
            'cache_layout': 'Fixed 1 GiB KV cache',
            'report_sha256': hashlib.sha256(attention_raw).hexdigest(),
            'memcheck': 'ERROR SUMMARY: 0 errors',
            'toolchain': 'GCC 13.2.0 · CUDA 12.5',
            'source_url': 'https://github.com/AndrewYin04/llm-inference-engine/tree/f32b6be5a52eb6294ad0609b36679093a4f2ecb8/docs/checkpoint-evidence/attention-20261110-142939',
            'notes': [
                'Synthetic component validation, separate from Rayaan’s full-model run and paged-cache branch.',
                'CUDA-event averages over 20 repetitions after 3 warmups; transfers, allocation and CPU reference are excluded.',
                attention_scope,
                'Memcheck success applies to the exercised cases; it is not a racecheck or exhaustive proof.',
            ],
        },
    }
    if measured:
        bundle['measured'] = measured
    if fixture:
        bundle['fixture'] = fixture_record(fixture)
    return bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generation-ref', default=MIDPOINT_COMMIT)
    parser.add_argument('--gh200', metavar='RESULTS_DIR',
                        help='suite run directory (e.g. results/vista-1176854) for the measured replays, ladder, load and kernel tables')
    parser.add_argument('--turing', metavar='SUMMARY_JSON',
                        help='bench/summary.json of the GTX 1650 Ti suite, for the ladder device toggle')
    parser.add_argument('--fixture', metavar='DIR', default=str(DEFAULT_FIXTURE) if DEFAULT_FIXTURE.is_dir() else None,
                        help='attention-fixture run folder with attention-fixture-{naive,fast}.json '
                             f'(default: {DEFAULT_FIXTURE.relative_to(ROOT).as_posix()} if present; pass "" to omit)')
    parser.add_argument('--kernel-bench', metavar='KERNEL_BENCH_JSON',
                        help='attention kernel timings (default: RESULTS_DIR/kernel-bench.json, if present)')
    args = parser.parse_args()
    if (args.turing or args.kernel_bench) and not args.gh200:
        parser.error('--turing and --kernel-bench need --gh200')
    bundle = build(args.generation_ref, args.gh200, args.turing, args.kernel_bench, args.fixture or None)
    output = Path(__file__).resolve().parent / 'dist'
    output.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(bundle, ensure_ascii=False, indent=2)
    (output / 'data.js').write_text('window.OBSERVATORY_DATA = ' + serialized + ';\n', encoding='utf-8')
    (output / 'replay-bundle.json').write_text(serialized + '\n', encoding='utf-8')
    message = f'Wrote {len(bundle["generation"]["requests"])} midpoint requests and {len(bundle["attention"]["report"]["cases"])} attention cases'
    if 'measured' in bundle:
        m = bundle['measured']
        message += (f'; {len(m["replays"])} measured replays from {m["provenance"]["run"]} '
                    f'({", ".join(r["config"] + " r" + str(r["repeat"]) for r in m["replays"])}), '
                    f'{len(m["ladders"])} ladder(s), {len(m["load"])} load rows, '
                    f'{len(m["kernel_bench"]["rows"]) if "kernel_bench" in m else 0} attention kernel rows'
                    + (f' from {m["kernel_bench"]["run"]}' if 'kernel_bench' in m else ''))
    if 'fixture' in bundle:
        f = bundle['fixture']
        message += f'; attention fixture {f["run"]} ({len(f["reports"]["naive"]["cases"])} cases x 2 kernels)'
    print(message + f'. Bundle: {len(serialized.encode()) / 1024:.0f} KiB.')


if __name__ == '__main__':
    main()
