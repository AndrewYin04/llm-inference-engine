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
        base = 'docs/validation-results/vista-model-20261110/'
        def committed(name):
            return subprocess.check_output(['git', 'show', g['evidence_commit'] + ':' + base + name], cwd=ROOT, text=True)
        expected = json.loads(committed('results.jsonl.summary.json'))
        expected.pop('model_dir', None)
        self.assertEqual(g['summary'], expected)
        answers = [json.loads(line) for line in committed('answers.jsonl').splitlines() if line.strip()]
        for original, displayed in zip(answers, g['requests'], strict=True):
            for key, value in original.items():
                self.assertEqual(displayed[key], value)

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
