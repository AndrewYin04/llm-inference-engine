"""Build the static replay bundle from small, committed evidence files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git_file(ref, path):
    return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT).decode()


def build(generation_ref='origin/feature/inference-baseline'):
    base = 'docs/validation-results/vista-model-20261110/'
    generation_commit = subprocess.check_output(['git', 'rev-parse', generation_ref], cwd=ROOT, text=True).strip()
    prompts = json.loads(git_file(generation_ref, base + 'prompts.json'))
    answers = [json.loads(line) for line in git_file(generation_ref, base + 'answers.jsonl').splitlines() if line.strip()]
    summary = json.loads(git_file(generation_ref, base + 'results.jsonl.summary.json'))
    summary.pop('model_dir', None)
    full = json.loads(git_file(generation_ref, 'docs/validation-results/vista-validation-20261110/model-reference.json'))
    prompt_by_id = {row['id']: row for row in prompts}
    requests = []
    for row in answers:
        p = prompt_by_id[row['id']]
        requests.append({**row, 'prompt': p['prompt'], 'max_new_tokens': p['max_new_tokens']})
    directory = ROOT / 'docs/checkpoint-evidence/attention-20261110-142939'
    attention_raw = (directory / 'attention.json').read_bytes()
    attention = json.loads(attention_raw)
    memcheck = (directory / 'memcheck.log').read_text()
    if 'ERROR SUMMARY: 0 errors' not in memcheck:
        raise ValueError('Missing clean memcheck summary')
    return {
        'schema_version': 1,
        'generation': {
            'title': 'Two requests. One GH200.',
            'recorded_date': '2026-11-10',
            'operator': 'Rayaan Hasan',
            'branch': 'feature/basic-gpu-inference',
            'evidence_commit': generation_commit,
            'tested_source': '084200f + RoPE correction c411fce',
            'cache_layout': 'Paged KV cache',
            'model': 'Llama 3.2 1B Instruct',
            'precision': 'BF16',
            'summary': summary,
            'prefill_timing': {'clock': 'host_wall', 'warmup_controlled': False, 'startup_overhead_separated': False},
            'requests': requests,
            'reference': {
                'status': full['status'],
                'comparisons': len(full['comparisons']),
                'greedy_matches': sum(bool(c['token_matches']) for c in full['comparisons']),
                'max_absolute_error': max(c['max_absolute_error'] for c in full['comparisons']),
                'rtol': 0.02, 'atol': 0.25,
            },
            'source_url': f'https://github.com/AndrewYin04/llm-inference-engine/tree/{generation_commit}/{base}',
            'notes': [
                'Recorded execution replay, not a live connection to Vista.',
                'Request phases are reconstructed from queue, prefill and completion timings. Decode includes waiting between decode steps.',
                'Per-token timestamps were not recorded. Text is revealed at completion, not streamed at invented token times.',
                'Prefill durations are host wall-clock calls, not isolated GPU compute. Initial CUDA setup, cuBLAS handle creation and model loading precede the run. Later first-use overhead is possible but unverified and was not separated.',
                'One two-request smoke run. No controlled warmup or repeated throughput measurement; p95 is the slower request.',
                'The tested build used three directly transferred RoPE-correction files; the original Git HEAD alone did not identify it.',
            ],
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
                'No optimization speedup or continuous-scheduling result has been measured.',
                'Memcheck success applies to the exercised cases; it is not a racecheck or exhaustive proof.',
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generation-ref', default='origin/feature/inference-baseline')
    args = parser.parse_args()
    bundle = build(args.generation_ref)
    output = Path(__file__).resolve().parent / 'dist'
    output.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(bundle, ensure_ascii=False, indent=2)
    (output / 'data.js').write_text('window.OBSERVATORY_DATA = ' + serialized + ';\n')
    (output / 'replay-bundle.json').write_text(serialized + '\n')
    print(f'Wrote {len(bundle["generation"]["requests"])} recorded requests and {len(bundle["attention"]["report"]["cases"])} attention cases.')


if __name__ == '__main__':
    main()
