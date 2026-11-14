"""End-to-end performance suite: every engine variant from the serialized naive
baseline to the fully optimized continuous-batching engine.

Each run is a fresh `inference` process with `--warmup`; model loading and
warm-up are excluded from the measurements. Experiments:

  ladder     one mixed-length workload (EOS ignored, so every configuration
             generates the same tokens), adding one optimization per step
  ops        per-operation GPU time (--op-timing) for the naive and optimized engines
  batch      throughput and latency against the slot count, both policies
  context    decode cost against context length, naive and fast attention
  load       Poisson arrivals at fractions of the measured capacity, both
             policies: latency against offered load

Everything lands in --output: per-run results and logs, summary.json,
one CSV per experiment, and report.md.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_schedulers import make_workload, timeline_svg  # noqa: E402

NAIVE = []
STEPS = [
    # (name, description, policy, batch size, engine flags)
    ("serial-naive", "one request at a time, original engine", "fixed", 1, NAIVE),
    ("fixed-naive", "fixed batching, 16 slots", "fixed", 16, NAIVE),
    ("continuous-naive", "continuous batching", "continuous", 16, NAIVE),
    ("+gpu-select", "greedy token chosen on the GPU", "continuous", 16, ["--output-mode", "gpu"]),
    ("+fast-attention", "grouped-query attention kernel", "continuous", 16,
     ["--output-mode", "gpu", "--attention", "fast"]),
    ("+fused-norm", "fused residual+norm, RoPE, activation", "continuous", 16,
     ["--output-mode", "gpu", "--attention", "fast", "--fused-norm"]),
    ("+fused-gemm", "QKV and gate/up projections merged", "continuous", 16,
     ["--output-mode", "gpu", "--attention", "fast", "--fused-norm", "--gemm", "fused"]),
    ("+cublaslt", "cuBLASLt with tuned algorithms", "continuous", 16,
     ["--output-mode", "gpu", "--attention", "fast", "--fused-norm", "--gemm", "lt"]),
    ("+batched-prefill", "admitted prompts prefilled together", "continuous", 16,
     ["--output-mode", "gpu", "--attention", "fast", "--fused-norm", "--gemm", "lt", "--prefill", "batched"]),
    ("+cuda-graphs", "decode steps replayed from CUDA graphs", "continuous", 16,
     ["--output-mode", "gpu", "--attention", "fast", "--fused-norm", "--gemm", "lt", "--prefill", "batched",
      "--cuda-graphs"]),
]
LADDER_TOP = STEPS[-1][4]
# --preset optimized: the ladder's top row on compute capability 8.0 and newer;
# the custom GEMM and fused output kernel below that (engine/engine.h).
OPTIMIZED = ["--preset", "optimized"]
CONTROLS = [
    ("custom-gemm", "top row with the weight-streaming decode GEMM", "continuous", 16,
     [f if f != "lt" else "custom" for f in LADDER_TOP]),
    ("custom-fused-output", "custom GEMM plus logits and argmax in one kernel", "continuous", 16,
     [{"lt": "custom", "gpu": "fused"}.get(f, f) for f in LADDER_TOP]),
    ("preset-optimized", "--preset optimized, kernels chosen for this GPU", "continuous", 16, OPTIMIZED),
    ("fixed-optimized", "fixed batching with --preset optimized", "fixed", 16, OPTIMIZED),
    ("serial-optimized", "one request at a time with --preset optimized", "fixed", 1, OPTIMIZED),
]
PROFILES = {
    # requests, max prompt, max output, repeats
    "full": {"requests": 64, "max_prompt": 384, "max_output": 256, "repeats": 3},
    "quick": {"requests": 24, "max_prompt": 256, "max_output": 64, "repeats": 1},
}


class Runner:
    def __init__(self, args):
        self.args = args
        self.engine = args.engine.resolve()
        self.model = args.model.resolve()
        self.out = args.output
        self.records = []
        self.rows = {}  # label -> per-request results, kept out of summary.json

    def run(self, label, requests_path, policy, batch, flags, extra=()):
        directory = self.out / "runs"
        directory.mkdir(parents=True, exist_ok=True)
        result = directory / f"{label}.jsonl"
        command = [str(self.engine), "--model", str(self.model), "--input", str(requests_path),
                   "--output", str(result), "--policy", policy, "--batch-size", str(batch), "--warmup",
                   *flags, *extra]
        if self.args.stop_at_eos is False and "--ignore-eos" not in command:
            command.append("--ignore-eos")
        started = time.monotonic()
        with (directory / f"{label}.log").open("w") as log:
            log.write(" ".join(command) + "\n")
            log.flush()
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=self.args.run_timeout)
        if completed.returncode:
            raise RuntimeError(f"{label} failed; see {directory / (label + '.log')}")
        summary = json.loads(Path(str(result) + ".summary.json").read_text())
        rows = [json.loads(line) for line in result.read_text().splitlines() if line.strip()]
        summary["output_sha256"] = hashlib.sha256(
            json.dumps(sorted((r["id"], r["output_tokens"]) for r in rows)).encode()).hexdigest()
        summary["wall_seconds"] = time.monotonic() - started
        record = {"label": label, "policy": policy, "batch_size": batch, "flags": flags, "summary": summary,
                  "rows": rows}
        self.records.append({k: v for k, v in record.items() if k != "rows"})
        self.rows[label] = rows
        decode = summary["gpu_decode"]
        print(f"{label:>32}: {summary['tokens_per_second']:8.1f} tok/s  p95 {summary['p95_total_ms'] / 1000:7.2f} s"
              f"  p95 TTFT {summary['ttft_ms']['p95'] / 1000:6.2f} s  decode GPU "
              f"{decode['gpu_ms'] / max(decode['calls'], 1):6.2f} ms/step  occupancy {summary['slot_occupancy']:.2f}",
              flush=True)
        return record


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def median(values):
    return statistics.median(values) if values else float("nan")


def metrics(records):
    """Medians over repeats of one configuration."""
    s = [r["summary"] for r in records]
    decode_steps = [x["gpu_decode"]["calls"] for x in s]
    return {
        "tokens_per_second": median([x["tokens_per_second"] for x in s]),
        "p50_latency_s": median([x["total_ms"]["p50"] / 1000 for x in s]),
        "p95_latency_s": median([x["p95_total_ms"] / 1000 for x in s]),
        "p95_ttft_s": median([x["ttft_ms"]["p95"] / 1000 for x in s]),
        "elapsed_s": median([x["elapsed_ms"] / 1000 for x in s]),
        "decode_steps": median(decode_steps),
        "decode_gpu_ms_per_step": median([x["gpu_decode"]["gpu_ms"] / max(x["gpu_decode"]["calls"], 1) for x in s]),
        "prefill_gpu_ms_total": median([x["gpu_prefill"]["gpu_ms"] for x in s]),
        "host_overhead_ms": median([x["host_overhead_ms"] for x in s]),
        "slot_occupancy": median([x["slot_occupancy"] for x in s]),
        "gpu_busy_fraction": median([x["gpu_busy_ms"] / x["elapsed_ms"] for x in s]),
        "output_tokens": s[0]["output_tokens"],
        "runs": len(s),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--repeats", type=int, help="override the profile's repeats for the ladder")
    parser.add_argument("--experiments", default="ladder,ops,batch,context,load",
                        help="comma-separated subset of ladder,ops,batch,context,load")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--run-timeout", type=int, default=3600, help="seconds allowed per engine run")
    parser.add_argument("--stop-at-eos", action="store_true")
    args = parser.parse_args()
    experiments = [e.strip() for e in args.experiments.split(",") if e.strip()]
    unknown = set(experiments) - {"ladder", "ops", "batch", "context", "load"}
    if unknown:
        parser.error(f"unknown experiments: {sorted(unknown)}")
    profile = dict(PROFILES[args.profile])
    if args.repeats:
        profile["repeats"] = args.repeats
    args.output.mkdir(parents=True, exist_ok=False)
    runner = Runner(args)
    workloads = args.output / "workloads"
    workloads.mkdir()

    def workload(name, requests):
        path = workloads / f"{name}.json"
        path.write_text(json.dumps(requests) + "\n")
        return path

    mixed = make_workload(profile["requests"], args.seed, 0.0, profile["max_prompt"], profile["max_output"])
    mixed_path = workload("mixed", mixed)
    mean_output = statistics.mean(r["max_new_tokens"] for r in mixed)
    metadata = {
        "profile": args.profile, **profile, "seed": args.seed, "experiments": experiments,
        "engine_sha256": hashlib.sha256(runner.engine.read_bytes()).hexdigest(),
        "host": platform.node(), "python": platform.python_version(),
        "mixed_workload": {"requests": len(mixed), "prompt_tokens": sum(len(r["prompt_tokens"]) for r in mixed),
                           "output_tokens": sum(r["max_new_tokens"] for r in mixed)},
        "ignore_eos": not args.stop_at_eos,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tables, report = {}, [f"# Benchmark suite ({args.profile} profile)", ""]

    def finish():
        (args.output / "summary.json").write_text(json.dumps(
            {"metadata": metadata, "tables": tables, "runs": runner.records}, indent=2) + "\n")
        (args.output / "report.md").write_text("\n".join(report) + "\n")

    def table(name, rows, columns, title, note=""):
        tables[name] = rows
        write_csv(args.output / f"{name}.csv", rows)
        report.extend([f"## {title}", ""])
        if note:
            report.extend([note, ""])
        report.append("| " + " | ".join(c[1] for c in columns) + " |")
        report.append("| " + " | ".join("---" if i == 0 else "---:" for i in range(len(columns))) + " |")
        for row in rows:
            cells = []
            for key, _, fmt in columns:
                value = row[key]
                cells.append(format(value, fmt) if isinstance(value, (int, float)) and fmt else str(value))
            report.append("| " + " | ".join(cells) + " |")
        report.append("")
        finish()

    capacity_tps = None
    if "ladder" in experiments:
        rows, last = [], {}
        baseline_tps = None
        for repeat in range(profile["repeats"]):
            for name, _, policy, batch, flags in STEPS + CONTROLS:
                runner.run(f"ladder-{name}-r{repeat + 1}", mixed_path, policy, batch, flags)
        for name, description, policy, batch, flags in STEPS + CONTROLS:
            selected = [r for r in runner.records if r["label"].startswith(f"ladder-{name}-r")]
            m = metrics(selected)
            baseline_tps = baseline_tps or m["tokens_per_second"]
            fingerprints = {r["summary"]["output_sha256"] for r in selected}
            rows.append({"config": name, "change": description, "policy": policy, "slots": batch,
                         **m, "speedup_vs_serial_naive": m["tokens_per_second"] / baseline_tps,
                         "distinct_outputs": len(fingerprints)})
            last[name] = runner.rows[selected[-1]["label"]]
        capacity_tps = next(r["tokens_per_second"] for r in rows if r["config"] == "preset-optimized")
        table("ladder", rows, [
            ("config", "Configuration", ""), ("change", "Change", ""),
            ("tokens_per_second", "Tokens/s", ".1f"), ("speedup_vs_serial_naive", "vs serial", ".2f"),
            ("p95_latency_s", "p95 latency (s)", ".2f"), ("p95_ttft_s", "p95 TTFT (s)", ".2f"),
            ("decode_gpu_ms_per_step", "Decode GPU ms/step", ".2f"), ("decode_steps", "Steps", ".0f"),
            ("slot_occupancy", "Occupancy", ".2f"), ("host_overhead_ms", "Host overhead (ms)", ".0f"),
        ], "Optimization ladder",
            f"{metadata['mixed_workload']['requests']} requests submitted at once, "
            f"{metadata['mixed_workload']['output_tokens']} output tokens, median of {profile['repeats']} runs. "
            f"Each step adds one change to the previous row; the last {len(CONTROLS)} rows are controls.")
        for name, pair in {"naive": ("fixed-naive", "continuous-naive"),
                           "optimized": ("fixed-optimized", "preset-optimized")}.items():
            f = next(r for r in rows if r["config"] == pair[0])
            c = next(r for r in rows if r["config"] == pair[1])
            report.append(f"- Scheduler effect, {name} engine: continuous/fixed throughput "
                          f"{c['tokens_per_second'] / f['tokens_per_second']:.2f}x, p95 latency "
                          f"{c['p95_latency_s'] / f['p95_latency_s']:.2f}x "
                          "(proposal: at least 1.25x and at most 1.25x).")
        report.append("")
        timeline_svg([("fixed (naive engine)", last["fixed-naive"]),
                      ("continuous (naive engine)", last["continuous-naive"]),
                      ("continuous (optimized engine)", last["preset-optimized"])],
                     args.output / "ladder-timeline.svg")
        report.extend(["![Request timelines](ladder-timeline.svg)", ""])
        finish()

    if "ops" in experiments:
        rows = []
        for name, flags in [("naive", NAIVE), ("optimized", OPTIMIZED)]:
            record = runner.run(f"ops-{name}", mixed_path, "continuous", 16, flags, ["--op-timing"])
            for phase in ("gpu_prefill", "gpu_decode"):
                data = record["summary"][phase]
                total = sum(data["op_ms"].values()) or 1.0
                for op, ms in sorted(data["op_ms"].items(), key=lambda item: -item[1]):
                    rows.append({"engine": name, "phase": phase.removeprefix("gpu_"), "op": op, "ms": ms,
                                 "share": ms / total, "per_call_ms": ms / max(data["calls"], 1)})
        table("ops", rows, [("engine", "Engine", ""), ("phase", "Phase", ""), ("op", "Operation", ""),
                            ("ms", "GPU ms", ".1f"), ("share", "Share", ".3f"), ("per_call_ms", "ms per call", ".3f")],
              "GPU time per operation",
              "Continuous batching on the ladder workload with CUDA events around every operation "
              "(--op-timing, which disables graph replay).")

    if "batch" in experiments:
        rows = []
        for policy in ("fixed", "continuous"):
            for slots in (1, 2, 4, 8, 16):
                m = metrics([runner.run(f"batch-{policy}-{slots}", mixed_path, policy, slots, OPTIMIZED)])
                rows.append({"policy": policy, "slots": slots, **m})
        table("batch", rows, [("policy", "Policy", ""), ("slots", "Slots", ""),
                              ("tokens_per_second", "Tokens/s", ".1f"), ("p95_latency_s", "p95 latency (s)", ".2f"),
                              ("decode_gpu_ms_per_step", "Decode GPU ms/step", ".2f"),
                              ("slot_occupancy", "Occupancy", ".2f")],
              "Slot count", "Optimized engine, ladder workload.")

    if "context" in experiments:
        rows = []
        for length in (64, 256, 512):
            requests = [{"id": i, "prompt_tokens": [128000] + [1000 + (i * 31 + j) % 90000 for j in range(length - 1)],
                         "max_new_tokens": profile["max_output"] * 2, "arrival_ms": 0} for i in range(16)]
            path = workload(f"context-{length}", requests)
            for attention in ("naive", "fast"):
                flags = OPTIMIZED + ["--attention", attention]
                m = metrics([runner.run(f"context-{length}-{attention}", path, "continuous", 16, flags)])
                rows.append({"prompt_tokens": length, "final_context": length + profile["max_output"] * 2,
                             "attention": attention, **m})
        table("context", rows, [("prompt_tokens", "Prompt", ""), ("final_context", "Final context", ""),
                                ("attention", "Attention", ""), ("tokens_per_second", "Tokens/s", ".1f"),
                                ("decode_gpu_ms_per_step", "Decode GPU ms/step", ".2f"),
                                ("prefill_gpu_ms_total", "Prefill GPU ms", ".1f")],
              "Context length", "16 requests of equal length, otherwise the optimized engine.")

    if "load" in experiments:
        if capacity_tps is None:
            m = metrics([runner.run("load-capacity", mixed_path, "continuous", 16, OPTIMIZED)])
            capacity_tps = m["tokens_per_second"]
        capacity_rps = capacity_tps / mean_output
        rows = []
        for fraction in (0.25, 0.5, 0.75, 1.0, 1.5):
            rate = capacity_rps * fraction
            requests = make_workload(profile["requests"], args.seed + 1, rate, profile["max_prompt"],
                                     profile["max_output"])
            path = workload(f"load-{fraction:g}", requests)
            for policy in ("fixed", "continuous"):
                extra = ["--batch-timeout-ms", "0"] if policy == "fixed" else []
                m = metrics([runner.run(f"load-{fraction:g}-{policy}", path, policy, 16, OPTIMIZED, extra)])
                rows.append({"load": fraction, "arrivals_per_s": rate, "policy": policy, **m})
        table("load", rows, [("load", "Offered load", ".2f"), ("arrivals_per_s", "Arrivals/s", ".2f"),
                             ("policy", "Policy", ""), ("tokens_per_second", "Tokens/s", ".1f"),
                             ("p50_latency_s", "p50 latency (s)", ".2f"), ("p95_latency_s", "p95 latency (s)", ".2f"),
                             ("p95_ttft_s", "p95 TTFT (s)", ".2f")],
              "Offered load",
              f"Poisson arrivals at fractions of the optimized engine's measured capacity "
              f"({capacity_tps:.0f} tokens/s, {capacity_rps:.2f} requests/s); fixed batching uses a zero group timeout.")
    finish()
    print(f"wrote {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
