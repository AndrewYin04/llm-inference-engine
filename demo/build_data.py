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


def build(generation_ref=MIDPOINT_COMMIT):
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
    return {
        'schema_version': 1,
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
                'No optimization speedup or continuous-scheduling result has been measured.',
                'Memcheck success applies to the exercised cases; it is not a racecheck or exhaustive proof.',
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generation-ref', default=MIDPOINT_COMMIT)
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
