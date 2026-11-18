"""Check that the offline browser dataset exactly matches its downloadable evidence."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]

class BundleTests(unittest.TestCase):
    def test_js_and_json_agree(self):
        directory = ROOT / 'demo/dist'
        js = (directory / 'data.js').read_text()
        self.assertTrue(js.startswith('window.OBSERVATORY_DATA = '))
        actual = json.loads(js.removeprefix('window.OBSERVATORY_DATA = ').strip().removesuffix(';'))
        self.assertEqual(actual, json.loads((directory / 'replay-bundle.json').read_text()))

    def test_generation_evidence_is_exact(self):
        import subprocess
        bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text())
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
        bundle = json.loads((ROOT / 'demo/dist/replay-bundle.json').read_text())
        raw = (ROOT / 'docs/checkpoint-evidence/attention-20261110-142939/attention.json').read_bytes()
        self.assertEqual(bundle['attention']['report'], json.loads(raw))
        self.assertEqual(bundle['attention']['report_sha256'], hashlib.sha256(raw).hexdigest())

    def test_assets_exist_and_no_remote_dependencies(self):
        import re
        directory = ROOT / 'demo/dist'
        html = (directory / 'index.html').read_text()
        assets = re.findall(r'(?:src|href)="([^"#]+\.(?:js|css))"', html)
        self.assertEqual(len(assets),4)
        for asset in assets:
            self.assertNotIn('://',asset)
            self.assertTrue((directory / asset).is_file(),asset)

if __name__ == '__main__':
    unittest.main()
