from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import compare_schedulers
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
