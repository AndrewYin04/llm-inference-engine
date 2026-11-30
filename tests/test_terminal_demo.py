import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "linux" and shutil.which("tmux"), "requires Linux and tmux")
class TerminalDemoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="terminal demo ")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.calls = self.root / "calls.jsonl"
        self.env = dict(os.environ, PYTHONPATH=str(self.root), DEMO_TEST_CALLS=str(self.calls))
        (self.root / "transformers.py").write_text(
            "class AutoTokenizer:\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, *args, **kwargs): return cls()\n"
            "    def apply_chat_template(self, *args, **kwargs): return [1, 2, 3]\n"
            "    def decode(self, tokens, **kwargs): return ''.join(map(chr, tokens))\n"
        )
        self.engine = self.root / "fake engine"
        self.engine.write_text("""#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
def value(name): return args[args.index(name) + 1]
with open(os.environ['DEMO_TEST_CALLS'], 'a') as calls:
    calls.write(json.dumps(args) + '\\n')
requests = json.loads(Path(value('--input')).read_text())
output = Path(value('--output'))
with output.open('w') as stream:
    for index, request in enumerate(requests):
        request_id = request['id']
        row = dict(id=request_id, output_tokens=list(map(ord, 'answer ' + str(request_id))),
                   finish_reason='eos', arrival_ms=0, admitted_at_ms=request_id,
                   finished_at_ms=100 + request_id, queue_ms=request_id,
                   prefill_ms=5, decode_ms=95, ttft_ms=request_id + 5, total_ms=100 + request_id)
        line = json.dumps(row) + '\\n'
        stream.write(line[:len(line)//2]); stream.flush(); time.sleep(0.02)
        stream.write(line[len(line)//2:]); stream.flush()
        time.sleep(0.6 if index == 0 else 0.05)
        if os.environ.get('DEMO_TEST_FAIL'): sys.exit(3)
Path(str(output) + '.summary.json').write_text(json.dumps({'status': 'completed', 'requests': 4}))
""")
        self.engine.chmod(0o755)
        self.prompts = self.root / "prompts.json"
        self.prompts.write_text(json.dumps([
            {"id": n, "prompt": f"Prompt {n}", "max_new_tokens": 32}
            for n in (11, 22, 33, 44)
        ]))

    def command(self, policy, output):
        return [sys.executable, str(ROOT / "python/terminal_demo.py"),
                "--model", str(self.model), "--engine", str(self.engine),
                "--prompts", str(self.prompts), "--policy", policy,
                "--out", str(output), "--no-attach"]

    def wait_for(self, condition):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(0.03)
        self.fail("demo did not reach the expected state within 15 seconds")

    def start(self, policy, output):
        process = subprocess.Popen(self.command(policy, output), env=self.env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.stop, process)
        self.wait_for(lambda: (output / "config.json").exists() or process.poll() is not None)
        self.assertIsNone(process.poll(), process.stdout.read() if process.poll() is not None else "")
        socket = json.loads((output / "config.json").read_text())["socket"]
        self.addCleanup(subprocess.run, ["tmux", "-L", socket, "kill-server"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def panes():
            result = subprocess.run(["tmux", "-L", socket, "list-panes", "-a", "-F", "#{pane_id}"],
                                    capture_output=True, text=True)
            return result.stdout.splitlines()

        self.wait_for(lambda: len(panes()) == 4)
        self.assertFalse(self.calls.exists())
        subprocess.run(["tmux", "-L", socket, "send-keys", "-t", panes()[0], "Enter"], check=True)
        return process

    @staticmethod
    def stop(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()

    def test_both_policies_deliver_live_completed_answers_from_one_engine(self):
        for policy in ("fixed", "continuous"):
            with self.subTest(policy=policy):
                self.calls.unlink(missing_ok=True)
                output = self.root / policy
                process = self.start(policy, output)
                self.wait_for(lambda: (output / "answer-11.json").exists())
                self.assertIsNone(process.poll())
                self.assertFalse((output / "answer-44.json").exists())
                transcript, _ = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, transcript)
                calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
                self.assertEqual(len(calls), 1)
                for option, expected in (("--policy", policy), ("--batch-size", "2"), ("--preset", "baseline")):
                    self.assertEqual(calls[0][calls[0].index(option) + 1], expected)
                self.assertIn("--warmup", calls[0])
                for request_id in (11, 22, 33, 44):
                    answer = json.loads((output / f"answer-{request_id}.json").read_text())
                    self.assertEqual(answer["text"], f"answer {request_id}")
                    self.assertEqual(answer["finished_at_ms"], 100 + request_id)
                    self.assertEqual(answer["queue_ms"], request_id)
                    self.assertEqual(answer["ttft_ms"], request_id + 5)
                self.assertEqual(json.loads((output / "status.json").read_text())["status"], "completed")
                socket = json.loads((output / "config.json").read_text())["socket"]
                panes = subprocess.check_output(
                    ["tmux", "-L", socket, "list-panes", "-F", "#{pane_id}"], text=True).splitlines()
                for pane, request_id in zip(panes, (11, 22, 33, 44)):
                    def rendered():
                        return subprocess.check_output(
                            ["tmux", "-L", socket, "capture-pane", "-p", "-t", pane], text=True)
                    self.wait_for(lambda: f"answer {request_id}" in rendered())
                    self.assertIn(f"Finished {100 + request_id:.1f} ms", rendered())

    def test_failed_engine_preserves_completed_answer_and_reports_failure(self):
        self.env["DEMO_TEST_FAIL"] = "1"
        output = self.root / "failed"
        process = self.start("continuous", output)
        process.communicate(timeout=15)
        self.assertNotEqual(process.returncode, 0)
        self.assertTrue((output / "answer-11.json").exists())
        self.assertFalse((output / "answer-44.json").exists())
        status = json.loads((output / "status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertTrue(status["error"])

    def test_existing_run_is_not_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        record = output / "answer-11.json"
        record.write_text("previous result")
        result = subprocess.run(self.command("fixed", output), env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(record.read_text(), "previous result")
        self.assertEqual(list(output.iterdir()), [record])
        self.assertFalse(self.calls.exists())


if __name__ == "__main__":
    unittest.main()
