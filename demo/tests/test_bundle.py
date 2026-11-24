"""Check that the offline browser dataset exactly matches its downloadable evidence."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]

class BundleTests(unittest.TestCase):
    def test_js_and_json_agree(self):
        directory = ROOT / 'demo/dist'
        js = (directory / 'data.js').read_text(encoding='utf-8')
        self.assertTrue(js.startswith('window.OBSERVATORY_DATA = '))
        actual = json.loads(js.removeprefix('window.OBSERVATORY_DATA = ').strip().removesuffix(';'))
        self.assertEqual(actual, json.loads((directory / 'replay-bundle.json').read_text(encoding='utf-8')))

    def test_generation_evidence_is_exact(self):
        import subprocess
        bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text(encoding='utf-8'))
        g = bundle['generation']
        import csv
        base = 'docs/validation-results/vista-fixed-batch-demo-20261110/'
        raw = subprocess.check_output(
            ['git', 'show', g['evidence_commit'] + ':' + base + 'timings-from-transcript.csv'],
            cwd=ROOT, text=True,
        )
        for recorded, displayed in zip(csv.DictReader(raw.splitlines()), g['requests'], strict=True):
            self.assertEqual(displayed['id'], int(recorded['id']))
            self.assertEqual(displayed['queue_ms'], float(recorded['prefill_start_ms']))
            self.assertEqual(displayed['ttft_ms'], float(recorded['first_token_ms']))
            self.assertEqual(displayed['total_ms'], float(recorded['finish_ms']))
            self.assertEqual(displayed['output_token_count'], int(recorded['output_tokens']))
            self.assertNotIn('text', displayed)
        transcript = bundle['text_sample']['requests']
        self.assertEqual(len(transcript), 8)
        self.assertEqual(sum(row['output_token_count'] for row in transcript), 466)
        self.assertTrue(all('ttft_ms' not in row for row in transcript))

    def test_attention_evidence_is_exact(self):
        bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text(encoding='utf-8'))
        raw = (ROOT / 'docs/checkpoint-evidence/attention-20261110-142939/attention.json').read_bytes()
        self.assertEqual(bundle['attention']['report'], json.loads(raw))
        self.assertEqual(bundle['attention']['report_sha256'], hashlib.sha256(raw).hexdigest())

    def test_assets_exist_and_no_remote_dependencies(self):
        import re
        directory = ROOT / 'demo/dist'
        html = (directory / 'index.html').read_text(encoding='utf-8')
        assets = re.findall(r'(?:src|href)="([^"#]+\.(?:js|css))"', html)
        self.assertEqual(len(assets),4)
        for asset in assets:
            self.assertNotIn('://',asset)
            self.assertTrue((directory / asset).is_file(),asset)

    def test_bundle_size(self):
        self.assertLess((ROOT / 'demo/dist/replay-bundle.json').stat().st_size, 2 * 1024 * 1024)


class MeasuredTests(unittest.TestCase):
    """The measured replays, ladders, load and kernel rows match their suite files."""

    @classmethod
    def setUpClass(cls):
        cls.bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text(encoding='utf-8'))
        cls.m = cls.bundle.get('measured')
        if cls.m is None:
            raise unittest.SkipTest('bundle built without --gh200')

    def run_dir(self, name):
        directory = ROOT / 'results' / name
        if not directory.is_dir():
            self.skipTest(f'results/{name} is not present locally')
        return directory

    def test_schema_version(self):
        self.assertEqual(self.bundle['schema_version'], 2)

    def test_replays_match_jsonl(self):
        runs = self.run_dir(self.m['provenance']['run']) / 'bench/runs'
        self.assertEqual({(r['policy'], r['engine']) for r in self.m['replays']},
                         {(p, e) for p in ('fixed', 'continuous') for e in ('original', 'optimized')})
        for replay in self.m['replays']:
            source = {}
            for line in (runs / replay['file']).read_text(encoding='utf-8').splitlines():
                if line.strip():
                    row = json.loads(line)
                    source[row['id']] = row
            self.assertEqual(sorted(source), [r['id'] for r in replay['requests']])
            for r in replay['requests']:
                s = source[r['id']]
                self.assertEqual(r['admitted_ms'], round(s['admitted_at_ms'], 2))
                self.assertEqual(r['first_token_ms'], round(s['arrival_ms'] + s['ttft_ms'], 2))
                self.assertEqual(r['finished_ms'], round(s['finished_at_ms'], 2))
                self.assertEqual(r['output_token_count'], len(s['output_tokens']))
                self.assertNotIn('output_tokens', r)
            summary = json.loads((runs / (replay['file'] + '.summary.json')).read_text(encoding='utf-8'))
            self.assertEqual(replay['summary']['tokens_per_second'], round(summary['tokens_per_second'], 2))
            self.assertEqual(replay['summary']['decode_steps'], summary['decode_steps'])
            # The replay is the median-throughput repeat of its config.
            repeats = sorted(json.loads(p.read_text(encoding='utf-8'))['tokens_per_second']
                             for p in runs.glob('ladder-*.summary.json')
                             if p.name.startswith('ladder-' + replay['config'] + '-r')
                             and p.name[len('ladder-' + replay['config'] + '-r'):].split('.')[0].isdigit())
            self.assertEqual(summary['tokens_per_second'], repeats[(len(repeats) - 1) // 2])

    def test_ladders_and_load_match_summaries(self):
        for ladder in self.m['ladders']:
            path = ROOT / ladder['source_path']
            if not path.is_file():
                continue
            table = json.loads(path.read_text(encoding='utf-8'))['tables']
            self.assertEqual([r['config'] for r in ladder['rows']], [r['config'] for r in table['ladder']])
            for shown, row in zip(ladder['rows'], table['ladder']):
                self.assertEqual(shown['tokens_per_second'], round(row['tokens_per_second'], 2))
                self.assertEqual(shown['change'], row['change'])
            if ladder['key'] == 'gh200':
                self.assertEqual(len(self.m['load']), len(table['load']))
                for shown, row in zip(self.m['load'], table['load']):
                    self.assertEqual((shown['load'], shown['policy']), (row['load'], row['policy']))
                    self.assertEqual(shown['p95_latency_s'], round(row['p95_latency_s'], 4))

    def test_kernel_rows_match(self):
        k = self.m.get('kernel_bench')
        if k is None:
            self.skipTest('no kernel benchmark in bundle')
        path = ROOT / k['source_path']
        if not path.is_file():
            self.skipTest(f'{k["source_path"]} is not present locally')
        source = json.loads(path.read_text(encoding='utf-8'))['attention']
        self.assertEqual(len(k['rows']), len(source))
        for shown, row in zip(k['rows'], source):
            self.assertEqual((shown['phase'], shown['rows'], shown['context']), (row['phase'], row['rows'], row['context']))
            self.assertEqual(shown['fast_us'], round(row['fast_us'], 2))
            self.assertEqual(shown['agrees'], row['fast_vs_naive']['agrees'])


class FixtureTests(unittest.TestCase):
    """Both attention-fixture reports are in the bundle byte-for-byte as committed."""

    def test_fixture_reports_are_exact(self):
        bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text(encoding='utf-8'))
        f = bundle.get('fixture')
        if f is None:
            self.skipTest('bundle built without the attention fixture')
        directory = ROOT / f['source_path']
        for kernel in ('naive', 'fast'):
            raw = (directory / f'attention-fixture-{kernel}.json').read_bytes()
            self.assertEqual(f['reports'][kernel], json.loads(raw))
            self.assertEqual(f['report_sha256'][kernel], hashlib.sha256(raw).hexdigest())
            self.assertEqual(f['reports'][kernel]['kernel'], kernel)
            self.assertTrue(all(c['status'] == 'passed' and c['cache_mismatches'] == 0 for c in f['reports'][kernel]['cases']))
        self.assertEqual([c['case'] for c in f['reports']['naive']['cases']],
                         [c['case'] for c in f['reports']['fast']['cases']])
        self.assertEqual((f['slurm_job'], f['commit']), ('1177696', 'dea3e73'))
        self.assertEqual(f['source_url'], 'https://github.com/AndrewYin04/llm-inference-engine/tree/main/' + f['source_path'])

    def test_suite_runs_link_to_committed_archive(self):
        bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text(encoding='utf-8'))
        m = bundle.get('measured')
        if m is None:
            self.skipTest('bundle built without --gh200')
        archive = 'https://github.com/AndrewYin04/llm-inference-engine/tree/main/docs/validation-results/vista-gh200-20261128'
        self.assertEqual(m['provenance']['source_url'], archive)
        if 'kernel_bench' in m:
            self.assertEqual(m['kernel_bench']['source_url'], archive)


if __name__ == '__main__':
    unittest.main()
