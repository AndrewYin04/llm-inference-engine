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
        self.release = self.root / "continue"
        self.env = dict(os.environ, PYTHONPATH=str(self.root), DEMO_TEST_CALLS=str(self.calls),
                        DEMO_TEST_RELEASE=str(self.release))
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
with output.open('w') as stream, Path(value('--stream')).open('w') as tokens:
    for index, request in enumerate(requests):
        request_id = request['id']
        tokens.write(json.dumps(dict(id=request_id, event='admitted', at_ms=request_id)) + '\\n')
        tokens.flush()
        if index == 0 and os.environ.get('DEMO_TEST_HOLD') == 'admission':
            deadline = time.monotonic() + 10
            while not Path(os.environ['DEMO_TEST_RELEASE']).exists():
                if time.monotonic() > deadline: sys.exit(4)
                time.sleep(0.02)
        answer = 'answer ' + str(request_id)
        if os.environ.get('DEMO_TEST_LONG'):
            answer = ''.join('Line %02d\\n' % n for n in range(40)) + 'End of answer'
        output_tokens = list(map(ord, answer))
        for position, token in enumerate(output_tokens):
            event = json.dumps(dict(id=request_id, token=token, at_ms=request_id + position + 5)) + '\\n'
            tokens.write(event[:len(event)//2]); tokens.flush()
            if position == 0: time.sleep(0.02)
            tokens.write(event[len(event)//2:]); tokens.flush()
            if index == 1 and position == 3 and os.environ.get('DEMO_TEST_FAIL'): sys.exit(3)
            hold = os.environ.get('DEMO_TEST_HOLD')
            hold_at = len(output_tokens) if hold == 'tail' else 6
            if index == 0 and hold in ('prefix', 'tail') and (position + 1 == hold_at or hold == 'tail' and position == 5):
                release = Path(os.environ['DEMO_TEST_RELEASE'])
                if hold == 'tail' and position == 5: release = release.with_name('continue-prefix')
                deadline = time.monotonic() + 10
                while not release.exists():
                    if time.monotonic() > deadline: sys.exit(4)
                    time.sleep(0.02)
        row = dict(id=request_id, output_tokens=output_tokens,
                   finish_reason='eos', arrival_ms=0, admitted_at_ms=request_id,
                   finished_at_ms=100 + request_id, queue_ms=request_id,
                   prefill_ms=5, decode_ms=95, ttft_ms=request_id + 5, total_ms=100 + request_id)
        line = json.dumps(row) + '\\n'
        stream.write(line[:len(line)//2]); stream.flush(); time.sleep(0.02)
        stream.write(line[len(line)//2:]); stream.flush()
        time.sleep(0.6 if index == 0 else 0.05)
Path(str(output) + '.summary.json').write_text(json.dumps({'status': 'completed', 'requests': len(requests)}))
""")
        self.engine.chmod(0o755)
        self.prompts = self.root / "prompts.json"
        self.prompts.write_text(json.dumps([
            {"id": n, "prompt": f"Prompt {n}", "max_new_tokens": 32}
            for n in (11, 22, 33, 44, 55, 66, 77, 88, 12, 23, 34, 45, 56, 67, 78, 89)
        ]))

    def command(self, policy, output):
        return [sys.executable, str(ROOT / "python/terminal_demo.py"),
                "--model", str(self.model), "--engine", str(self.engine),
                "--policy", policy, "--out", str(output), "--no-attach"] + (
                    ["--prompts", str(self.prompts)] if self.prompts else [])

    def wait_for(self, condition):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(0.03)
        self.fail("demo did not reach the expected state within 15 seconds")

    def start(self, policy, output, extra=()):
        process = subprocess.Popen(self.command(policy, output) + list(extra), env=self.env,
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

        self.wait_for(lambda: len(panes()) == 5)
        self.assertFalse(self.calls.exists())
        subprocess.run(["tmux", "-L", socket, "send-keys", "-t", panes()[0], "Enter"], check=True)
        return process

    def rendered(self, output, index=0, colored=False):
        socket = json.loads((output / "config.json").read_text())["socket"]
        panes = subprocess.check_output(
            ["tmux", "-L", socket, "list-panes", "-F", "#{pane_id}"], text=True).splitlines()
        return subprocess.check_output(
            ["tmux", "-L", socket, "capture-pane", "-p", "-t", panes[index]] + (["-e"] if colored else []), text=True)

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

    def test_both_policies_stream_before_completion_with_a_common_limit(self):
        self.env["DEMO_TEST_HOLD"] = "prefix"
        for policy, limit, extra in (("fixed", 512, ()), ("continuous", 64, ("--max-new-tokens", "64"))):
            with self.subTest(policy=policy):
                self.calls.unlink(missing_ok=True)
                self.release.unlink(missing_ok=True)
                output = self.root / policy
                process = self.start(policy, output, extra)
                partial_path = output / "answer-11.json"
                self.wait_for(lambda: partial_path.exists() and json.loads(partial_path.read_text())["text"] == "answer")
                self.assertIsNone(process.poll())
                partial = json.loads(partial_path.read_text())
                self.assertIsNone(partial["finish_reason"])
                self.assertEqual(partial["text"], "answer")
                self.assertEqual((output / "engine.jsonl").read_text(), "")
                self.wait_for(lambda: "answer" in self.rendered(output))
                rows = self.rendered(output).splitlines()
                self.assertIn("Generating", rows)
                self.assertEqual([row for row in rows if row.startswith("answer")], ["answer"])
                self.assertFalse((output / "answer-88.json").exists())
                requests = json.loads((output / "requests.json").read_text())
                self.assertEqual([row["max_new_tokens"] for row in requests], [limit] * 16)
                self.wait_for(lambda: f"6/{limit} tokens" in self.rendered(output, 4))
                progress = self.rendered(output, 4)
                self.assertIn("SERVICING", progress)
                self.assertEqual(progress.count(f"0/{limit} tokens"), 15)
                self.assertIn("█", progress)
                self.assertIn("░", progress)
                self.release.touch()
                transcript, _ = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, transcript)
                calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
                self.assertEqual(len(calls), 1)
                for option, expected in (("--policy", policy), ("--batch-size", "4"), ("--preset", "baseline")):
                    self.assertEqual(calls[0][calls[0].index(option) + 1], expected)
                self.assertIn("--warmup", calls[0])
                events = [json.loads(line) for line in (output / "tokens.jsonl").read_text().splitlines()]
                for request_id in (11, 22, 33, 44, 55, 66, 77, 88, 12, 23, 34, 45, 56, 67, 78, 89):
                    answer = json.loads((output / f"answer-{request_id}.json").read_text())
                    self.assertEqual(answer["text"], f"answer {request_id}")
                    self.assertEqual(answer["output_tokens"],
                                     [event["token"] for event in events if event["id"] == request_id and "token" in event])
                    self.assertEqual(answer["finished_at_ms"], 100 + request_id)
                    self.assertEqual(answer["queue_ms"], request_id)
                    self.assertEqual(answer["ttft_ms"], request_id + 5)
                status = json.loads((output / "status.json").read_text())
                self.assertEqual(status["status"], "completed")
                self.assertEqual(len(set(status["panes"])), 4)
                for index, request_id in enumerate(status["panes"]):
                    self.wait_for(lambda: f"answer {request_id}" in self.rendered(output, index))
                    rows = self.rendered(output, index).splitlines()
                    self.assertIn("Answer complete", rows)
                    self.assertIn(f"Finished {100 + request_id:.1f} ms after run start", rows)
                    self.assertEqual([row for row in rows if row.startswith("answer")], [f"answer {request_id}"])
                    self.assertEqual(rows.count(f"Full text: answer-{request_id}.json"), 1)
                self.wait_for(lambda: self.rendered(output, 4).count("DONE") == 16)
                progress = self.rendered(output, 4)
                self.assertEqual(progress.count(f"9/{limit} tokens"), 16)
                self.assertNotIn(f"{limit}/{limit}", progress)
                self.assertIn("░", progress)

    def test_scheduler_strip_shows_admission_before_tokens_and_completion(self):
        self.env["DEMO_TEST_HOLD"] = "admission"
        output = self.root / "scheduler"
        process = self.start("continuous", output)
        self.wait_for(lambda: "SERVICING" in self.rendered(output, 4))
        self.assertFalse((output / "answer-11.json").exists())
        self.assertEqual((output / "engine.jsonl").read_text(), "")
        socket = json.loads((output / "config.json").read_text())["socket"]
        for width, height in ((160, 50), (100, 48)):
            subprocess.run(["tmux", "-L", socket, "resize-window", "-t", "demo:0",
                            "-x", str(width), "-y", str(height)], check=True)
            self.wait_for(lambda: "SERVICING" in self.rendered(output, 4) and "Prompt 11" in self.rendered(output, 4))
            layout = subprocess.check_output(
                ["tmux", "-L", socket, "list-panes", "-F",
                 "#{pane_left} #{pane_top} #{pane_width} #{pane_height}"], text=True)
            panes = [list(map(int, row.split())) for row in layout.splitlines()]
            self.assertEqual((panes[4][0], panes[4][2]), (0, width))
            self.assertEqual(len({pane[0] for pane in panes[:4]}), 2)
            self.assertEqual(len({pane[1] for pane in panes[:4]}), 2)
            self.assertTrue(all(pane[1] + pane[3] <= panes[4][1] for pane in panes[:4]))
            screen = self.rendered(output, 4)
            self.assertIn("continuous | 1/4 servicing", screen)
            for request_id in (11, 22, 33, 44, 55, 66, 77, 88, 12, 23, 34, 45, 56, 67, 78, 89):
                self.assertIn(f"Prompt {request_id}", screen)
            self.assertEqual(screen.count("SERVICING"), 1)
            self.assertEqual(screen.count("QUEUED"), 15)
            self.assertEqual(screen.count("0/512 tokens"), 16)
            self.assertNotIn("█", screen)
            self.assertIn("░", screen)
            colors = self.rendered(output, 4, colored=True)
            self.assertRegex(colors, r"\x1b\[(?:\d+;)*36m")
            self.assertRegex(colors, r"\x1b\[(?:\d+;)*33m")
        self.release.touch()
        transcript, _ = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 0, transcript)
        self.wait_for(lambda: self.rendered(output, 4).count("DONE") == 16)
        self.assertNotIn("SERVICING", self.rendered(output, 4))
        self.assertRegex(self.rendered(output, 4, colored=True), r"\x1b\[(?:\d+;)*32m")

    def test_default_requests_reuse_the_first_finished_pane(self):
        self.prompts = None
        self.engine.write_text("""#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
def value(name): return args[args.index(name) + 1]
with open(os.environ['DEMO_TEST_CALLS'], 'a') as calls:
    calls.write(json.dumps(args) + '\\n')
requests = json.loads(Path(value('--input')).read_text())
with open(value('--output'), 'w') as results, open(value('--stream'), 'w') as events:
    def admit(request):
        request_id = request['id']
        events.write(json.dumps(dict(id=request_id, event='admitted', at_ms=request_id)) + '\\n')
        events.write(json.dumps(dict(id=request_id, token=65, at_ms=request_id + 1)) + '\\n')
        events.flush()
    def finish(request):
        row = dict(id=request['id'], output_tokens=[65], finish_reason='eos',
                   queue_ms=0, ttft_ms=1, finished_at_ms=2)
        results.write(json.dumps(row) + '\\n'); results.flush()
    for request in requests[:4]: admit(request)
    finish(requests[1])
    admit(requests[4])
    deadline = time.monotonic() + 10
    while not Path(os.environ['DEMO_TEST_RELEASE']).exists():
        if time.monotonic() > deadline: sys.exit(4)
        time.sleep(0.02)
    for index in (0, 2, 3, 4): finish(requests[index])
    for request in requests[5:]:
        admit(request)
        finish(request)
""")
        output = self.root / "refill"
        process = self.start("continuous", output)
        requests = json.loads((output / "requests.json").read_text())
        self.assertEqual(len(requests), 16)
        self.assertEqual(len({row["id"] for row in requests}), 16)
        first, second, fifth = (requests[index]["id"] for index in (0, 1, 4))
        self.wait_for(lambda: f"Request {fifth} |" in self.rendered(output, 1))
        self.assertIn(f"Request {first} |", self.rendered(output, 0))
        self.wait_for(lambda: "Generating" in self.rendered(output, 0).splitlines())
        self.assertIsNone(json.loads((output / f"answer-{first}.json").read_text())["finish_reason"])
        self.assertEqual(json.loads((output / f"answer-{second}.json").read_text())["finish_reason"], "eos")
        self.wait_for(lambda: self.rendered(output, 4).count("SERVICING") == 4)
        screen = self.rendered(output, 4)
        self.assertIn("continuous | 4/4 servicing", screen)
        self.assertEqual(screen.count("DONE"), 1)
        self.assertEqual(screen.count("QUEUED"), 11)
        self.release.touch()
        transcript, _ = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 0, transcript)
        self.wait_for(lambda: self.rendered(output, 4).count("DONE") == 16)
        for request in requests:
            answer = json.loads((output / f"answer-{request['id']}.json").read_text())
            self.assertEqual((answer["text"], answer["finish_reason"]), ("A", "eos"))

    def test_long_answer_scrolls_while_generating_and_is_saved_in_full(self):
        self.env.update(DEMO_TEST_LONG="1", DEMO_TEST_HOLD="tail")
        output = self.root / "scroll"
        process = self.start("continuous", output)
        self.wait_for(lambda: "6/512 tokens" in self.rendered(output, 4))
        early = self.rendered(output, 4)
        self.assertIn("SERVICING", early)
        self.release.with_name("continue-prefix").touch()
        self.wait_for(lambda: "End of answer" in self.rendered(output))
        screen = self.rendered(output)
        self.assertIn("Prompt 11", screen)
        self.assertIn("Request 11", screen)
        self.assertNotIn("Line 00", screen)
        self.assertIn("Generating", screen.splitlines())
        partial = json.loads((output / "answer-11.json").read_text())
        self.assertIsNone(partial["finish_reason"])
        self.assertIn("Line 00", partial["text"])
        self.assertIn("Line 39", partial["text"])
        self.assertEqual((output / "engine.jsonl").read_text(), "")
        self.wait_for(lambda: f"{len(partial['output_tokens'])}/512 tokens" in self.rendered(output, 4))
        progress = self.rendered(output, 4)
        self.assertIn("SERVICING", progress)
        self.assertGreater(progress.count("█"), early.count("█"))
        self.assertIn("░", progress)
        self.release.touch()
        transcript, _ = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 0, transcript)
        answer = json.loads((output / "answer-11.json").read_text())
        self.assertEqual(answer["text"], partial["text"])
        self.assertEqual(answer["finish_reason"], "eos")
        self.wait_for(lambda: "Answer complete" in self.rendered(output))
        rows = self.rendered(output).splitlines()
        self.assertIn("Answer complete", rows)
        self.assertIn("Answer", rows)
        self.assertEqual(rows.count("End of answer"), 1)
        displayed = json.loads((output / "status.json").read_text())["panes"][0]
        self.assertEqual(rows.count(f"Full text: answer-{displayed}.json"), 1)

    def test_failed_engine_preserves_completed_answer_and_reports_failure(self):
        self.env["DEMO_TEST_FAIL"] = "1"
        output = self.root / "failed"
        process = self.start("continuous", output)
        process.communicate(timeout=15)
        self.assertNotEqual(process.returncode, 0)
        self.assertTrue((output / "answer-11.json").exists())
        partial = json.loads((output / "answer-22.json").read_text())
        self.assertIsNone(partial["finish_reason"])
        self.assertEqual(partial["text"], "answ")
        self.assertFalse((output / "answer-44.json").exists())
        status = json.loads((output / "status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertTrue(status["error"])
        self.wait_for(lambda: "FAILED" in self.rendered(output, 4))
        screen = self.rendered(output, 4)
        self.assertEqual(screen.count("DONE"), 1)
        self.assertEqual(screen.count("FAILED"), 15)
        self.assertNotIn("SERVICING", screen)
        self.assertIn("9/512 tokens", screen)
        self.assertIn("4/512 tokens", screen)
        self.assertEqual(screen.count("0/512 tokens"), 14)
        self.assertRegex(self.rendered(output, 4, colored=True), r"\x1b\[(?:\d+;)*31m")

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
