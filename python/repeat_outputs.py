"""Run the same workload many times and count how often the output tokens change.

    python python/repeat_outputs.py --engine build/inference --model DIR \
        --output results/repeat --runs 10

Covers the optimized preset (cuBLASLt on the GH200) and the same settings with
cuBLAS projections, each with one slot and with 16 continuous slots. Every run
is a new process. A change here happens without the cache-fusion kernel.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_schedulers import make_workload

PRESET = ["--preset", "optimized"]
CUBLAS = ["--attention", "fast", "--fused-norm", "--gemm", "fused", "--output-mode", "gpu",
          "--prefill", "batched", "--cuda-graphs"]
ONE = ["--policy", "fixed", "--batch-size", "1"]
CONTINUOUS = ["--policy", "continuous", "--batch-size", "16"]
CONFIGS = {"preset-1-slot": PRESET + ONE, "preset-16-slots": PRESET + CONTINUOUS,
           "cublas-1-slot": CUBLAS + ONE, "cublas-16-slots": CUBLAS + CONTINUOUS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    requests = args.output / "requests.json"
    requests.write_text(json.dumps(make_workload(64, 37, 0.0, 384, 256)))

    report = {}
    for name, flags in CONFIGS.items():
        runs, reference = [], None
        for i in range(1, args.runs + 1):
            result = args.output / f"{name}-{i}.jsonl"
            with result.with_suffix(".log").open("w") as log:
                subprocess.run([str(args.engine.resolve()), "--model", str(args.model), "--input", str(requests),
                                "--output", str(result), "--warmup", "--ignore-eos", *flags],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            rows = [json.loads(line) for line in result.read_text().splitlines() if line.strip()]
            tokens = {r["id"]: r["output_tokens"] for r in rows}
            summary = json.loads(Path(str(result) + ".summary.json").read_text())
            reference = reference or tokens
            runs.append({
                "run": i, "tokens_per_second": summary["tokens_per_second"],
                "prefill_calls": summary["prefill_calls"], "engine": summary["engine"],
                "requests_different_from_run_1": sorted(k for k in reference if tokens[k] != reference[k]),
                "output_sha256": hashlib.sha256(json.dumps(sorted(tokens.items())).encode()).hexdigest()})
        report[name] = {"distinct_outputs": len({r["output_sha256"] for r in runs}), "runs": runs}
        print(f"{name}: {report[name]['distinct_outputs']} distinct outputs in {len(runs)} runs", flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
