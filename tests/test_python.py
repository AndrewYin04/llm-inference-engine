from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import compare_schedulers
import cache_budget
import cache_experiment
import reference
import tokenizer


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        tokens = [128000] if add_special_tokens else []
        for character in text:
            tokens.append(ord(character))
        return tokens

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [128006] + self.encode(messages[0]["content"]) + [128007]

    def decode(self, tokens, skip_special_tokens=True):
        characters = []
        for token in tokens:
            if not skip_special_tokens or token < 128000:
                characters.append(chr(token))
        return "".join(characters)


class ToolTests(unittest.TestCase):
    def test_cache_experiment_cli_with_fake_engine(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "fake-engine"
            engine.write_text(f"#!{sys.executable}\n" + '''import json, sys
from pathlib import Path
args = sys.argv[1:]
def value(key): return args[args.index(key) + 1]
requests = json.loads(Path(value('--input')).read_text())
fused = '--fused-rope-cache' in args
output = Path(value('--output'))
rows = [{'id': r['id'], 'output_tokens': [10 + int(fused and Path(__file__).with_name('mismatch').exists())] * r['max_new_tokens']} for r in requests]
output.write_text(''.join(json.dumps(r) + '\\n' for r in rows))
Path(str(output) + '.summary.json').write_text(json.dumps({'status': 'completed', 'tokens_per_second': 120 if fused else 100, 'p95_total_ms': 10, 'elapsed_ms': 20}))
''')
            engine.chmod(0o755)
            model = root / "model"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"fake model; no inference")
            command = [sys.executable, str(ROOT / "python" / "cache_experiment.py"),
                       "--engine", str(engine), "--model", str(model), "--repeats", "1"]
            output = root / "success"
            result = subprocess.run(command + ["--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(set(report["by_slots"]), {"1", "4", "16"})
            self.assertEqual(report["by_slots"]["4"]["summary"]["throughput_ratio_fused_over_separate"], 1.2)
            control = root / "control"
            result = subprocess.run(command + ["--output", str(control), "--gemm", "fused", "--slots", "1", "--policy", "fixed"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((control / "report.json").read_text())
            self.assertEqual(report["projection_override"], "fused")
            self.assertEqual(report["policy"], "fixed")
            self.assertEqual(set(report["by_slots"]), {"1"})
            for log in control.glob("*.log"):
                actual_command = json.loads(log.read_text().splitlines()[0])
                self.assertEqual(actual_command[actual_command.index("--gemm") + 1], "fused")
                self.assertEqual(actual_command[actual_command.index("--policy") + 1], "fixed")
            (root / "mismatch").touch()
            failed = root / "failure"
            result = subprocess.run(command + ["--output", str(failed)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads((failed / "report.json").read_text())["status"], "failed")
            mismatch = json.loads((failed / "report.json").read_text())["token_mismatch"]
            self.assertEqual(mismatch["requests"][0]["first_token_index"], 0)
            result = subprocess.run(command + ["--output", str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads((output / "report.json").read_text())["status"], "passed")

    def test_cache_experiment_summary(self):
        pairs = []
        for separate, fused in ((100, 120), (100, 120), (10000, 1)):
            pairs.append({"separate": {"tokens_per_second": separate, "p95_total_ms": 20, "elapsed_ms": 30},
                          "fused": {"tokens_per_second": fused, "p95_total_ms": 10, "elapsed_ms": 15}})
        result = cache_experiment.summarize(pairs)
        self.assertEqual(result["throughput_ratio_fused_over_separate"], 1.2)
        self.assertEqual(result["p95_ratio_fused_over_separate"], 0.5)
        self.assertEqual(result["tokens_per_second"]["separate"]["max"], 10000)
        for invalid in ([], [{"separate": {"tokens_per_second": float("nan")}, "fused": {}}]):
            with self.assertRaises(ValueError):
                cache_experiment.summarize(invalid)

    def test_cache_experiment_rejects_incomplete_tokens(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.jsonl"
            requests = [{"id": 7, "max_new_tokens": 2}]
            output.write_text(json.dumps({"id": 7, "output_tokens": [1, 2]}) + "\n")
            self.assertEqual(cache_experiment.tokens_by_id(output, requests), {7: [1, 2]})
            for rows in ([], [{"id": 7, "output_tokens": [1]}],
                         [{"id": 8, "output_tokens": [1, 2]}],
                         [{"id": 7, "output_tokens": [1, 2]}] * 2):
                output.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    cache_experiment.tokens_by_id(output, requests)

    def test_cache_capacity_accounting(self):
        one = cache_budget.budget([1])
        self.assertEqual(one["logical_live_bytes"], 32768)
        self.assertEqual(one["fixed_reserved_bytes"], 1073741824)
        self.assertEqual(one["hypothetical_assigned_page_bytes"], 16 * 32768)
        full = cache_budget.budget([2048] * 16)
        self.assertEqual(full["live_fraction_of_fixed"], 1)
        self.assertEqual(full["hypothetical_page_tail_bytes"], 0)
        ragged = cache_budget.budget([1, 16, 17])
        self.assertEqual(ragged["hypothetical_assigned_page_bytes"], 64 * 32768)
        for result in (one, full, ragged):
            self.assertEqual(result["fixed_reserved_bytes"], result["logical_live_bytes"] +
                             result["unused_active_slot_bytes"] + result["inactive_slot_bytes"])
        for lengths in ([], [1] * 17, [0], [2049], [True], [1.5]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                cache_budget.budget(lengths)
        with self.assertRaises(ValueError):
            cache_budget.budget([1], 0)

    def test_cache_budget_cli(self):
        import json
        command = [sys.executable, str(ROOT / "python" / "cache_budget.py")]
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "fixture.json"
            fixture.write_text(json.dumps({"status": "passed", "cases": [
                {"case": "example", "status": "passed", "context_lengths": [16, 17]}]}))
            result = subprocess.run(command + ["--fixture", str(fixture)], capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report["cases"][0]["logical_live_bytes"], 33 * 32768)
            self.assertEqual(len(report["source"]["sha256"]), 64)
            fixture.write_text('{"status":"failed"}')
            result = subprocess.run(command + ["--fixture", str(fixture)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_text_roundtrip(self):
        request = {"id": 7, "prompt": "hi", "max_new_tokens": 3}
        for plain in (False, True):
            encoded = tokenizer.prepare_requests([request], FakeTokenizer(), plain=plain)[0]
            result = {"id": 7, "output_tokens": encoded["prompt_tokens"], "finish_reason": "eos"}
            decoded = tokenizer.decode_results([result], FakeTokenizer())[0]
            self.assertEqual(decoded, {**result, "text": "hi"})
            self.assertEqual(encoded["max_new_tokens"], 3)

    def test_request_limits(self):
        valid = {"id": 0, "prompt": "x" * 511, "max_new_tokens": 1536}
        encoded = tokenizer.prepare_requests([valid], FakeTokenizer(), plain=True)[0]
        self.assertEqual(len(encoded["prompt_tokens"]), 512)
        invalid = [
            [valid, valid],
            [{**valid, "id": True}],
            [{**valid, "prompt": " "}],
            [{**valid, "max_new_tokens": 1537}],
        ]
        for records in invalid:
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    tokenizer.prepare_requests(records, FakeTokenizer(), plain=True)

    def test_logit_comparison(self):
        self.assertTrue(reference.compare_logits([0.2, 101.5], [0.0, 100.0])["passed"])
        self.assertFalse(reference.compare_logits([0.3, 103.0], [0.0, 100.0])["passed"])
        for actual, expected in [([], []), ([1], [1, 2]), ([float("nan")], [1])]:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaises(ValueError):
                    reference.compare_logits(actual, expected)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.json"
            output.write_text("keep this", encoding="utf-8")
            for command in ("encode", "decode"):
                result = subprocess.run(
                    [
                        sys.executable, str(ROOT / "python" / "tokenizer.py"), command,
                        "--model", directory,
                        "--input", str(output),
                        "--output", str(output),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(output.read_text(encoding="utf-8"), "keep this")

    def test_scheduler_workload(self):
        burst = compare_schedulers.make_workload(40, 5, 0.0, 384, 256)
        self.assertEqual(burst, compare_schedulers.make_workload(40, 5, 0.0, 384, 256))
        self.assertEqual({r["arrival_ms"] for r in burst}, {0.0})
        self.assertEqual([r["id"] for r in burst], list(range(40)))
        for r in burst:
            self.assertTrue(16 <= len(r["prompt_tokens"]) <= 384 and r["prompt_tokens"][0] == 128000)
            self.assertTrue(8 <= r["max_new_tokens"] <= 256)
            self.assertTrue(all(0 <= t < 128256 for t in r["prompt_tokens"]))
        self.assertGreater(len({r["max_new_tokens"] for r in burst}), 10)
        timed = [r["arrival_ms"] for r in compare_schedulers.make_workload(40, 5, 4.0, 384, 256)]
        self.assertEqual(timed, sorted(timed))
        self.assertTrue(timed[-1] > 0)


if __name__ == "__main__":
    unittest.main()
