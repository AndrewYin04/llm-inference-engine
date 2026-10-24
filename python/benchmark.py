"""Repeat fresh-process fixed-batch measurements; keep all original artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_seconds < 1:
        parser.error("repeats and max-seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    engine = args.engine.resolve()
    model = args.model.resolve()
    prompts = [
        {"id": i, "prompt": "Context: " +
         "Threads coordinate access to shared data using synchronization. " * (1, 4, 12, 20)[i % 4] +
         "Explain the benefits and limitations of mutexes.",
         "max_new_tokens": (16, 32, 48, 64)[i % 4]}
        for i in range(16)
    ]
    prompt_path = args.output / "prompts.json"
    request_path = args.output / "requests.json"
    prompt_path.write_text(json.dumps(prompts, indent=2) + "\n")
    subprocess.run([sys.executable, str(Path(__file__).with_name("tokenizer.py")),
                    "encode", "--model", str(model), "--input", str(prompt_path),
                    "--output", str(request_path)], check=True)
    metadata = {
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "requests_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "seed": 37, "requested_repeats": args.repeats,
        "measurement": "fresh process per run; startup excluded by engine elapsed_ms; first-use work inside inference included",
        "warmup": "one discarded process per batch size; does not warm CUDA state in measured processes",
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("engine").glob("*")) if p.is_file()
        },
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    runs = []
    fingerprints = set()
    deadline = time.monotonic() + args.max_seconds
    rng = random.Random(37)

    def save():
        table = []
        for batch in (1, 4, 8, 16):
            selected = [r for r in runs if r["batch_size"] == batch]
            if not selected:
                continue
            row = {"batch_size": batch, "runs": len(selected)}
            for metric in ("tokens_per_second", "elapsed_ms", "p95_total_ms", "load_ms"):
                values = [r[metric] for r in selected]
                row[metric] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
            row["output_token_counts"] = sorted({r["output_tokens"] for r in selected})
            table.append(row)
        (args.output / "summary.json").write_text(json.dumps({
            "measurements": runs, "by_batch_size": table,
            "distinct_output_fingerprints": len(fingerprints),
            "note": "Different outputs across runs/batch sizes require investigation before paired performance claims. No continuous scheduler is tested."
        }, indent=2) + "\n")

    for repeat in range(args.repeats + 1):
        batches = [1, 4, 8, 16]
        rng.shuffle(batches)
        for batch in batches:
            if time.monotonic() >= deadline:
                save()
                print("Time budget reached; retained completed runs.", flush=True)
                return
            label = f"warmup-b{batch}" if repeat == 0 else f"r{repeat}-b{batch}"
            output = args.output / f"{label}.jsonl"
            print(f"Running {label}", flush=True)
            with (args.output / f"{label}.log").open("w") as log:
                subprocess.run([str(engine), "--model", str(model), "--input", str(request_path),
                                "--output", str(output), "--batch-size", str(batch)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            summary = json.loads(Path(str(output) + ".summary.json").read_text())
            if summary["status"] != "completed" or summary["requests"] != 16:
                raise RuntimeError(f"Incomplete run: {label}")
            rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
            fingerprint = hashlib.sha256(json.dumps(
                sorted((r["id"], r["output_tokens"]) for r in rows)).encode()).hexdigest()
            if repeat:
                fingerprints.add(fingerprint)
                runs.append({**summary, "run": label, "output_sha256": fingerprint})
                save()
            print(f"{label}: {summary['tokens_per_second']:.2f} tokens/s; "
                  f"p95={summary['p95_total_ms']:.2f} ms; {summary['output_tokens']} tokens", flush=True)
    save()
    print(f"Saved {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
