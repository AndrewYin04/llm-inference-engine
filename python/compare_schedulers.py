"""Compare fixed and continuous batching on one seeded mixed-length workload.

Each run is a fresh engine process with in-process warm-up. Policies alternate
in a seeded order. EOS is ignored by default so that both policies generate
exactly the same number of tokens; prompt content then does not affect timing,
and prompts are synthetic token IDs. The report checks the proposal targets:
at least 25% more output tokens per second than fixed batching, with p95
request latency at most 25% above fixed batching.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys

POLICIES = ("fixed", "continuous")
THROUGHPUT_TARGET = 1.25
LATENCY_LIMIT = 1.25


def make_workload(count, seed, arrival_rate, max_prompt, max_output):
    """Mixed prompt and output lengths; arrivals are Poisson when rate > 0."""
    rng = random.Random(seed)
    requests = []
    clock = 0.0
    for request_id in range(count):
        prompt_length = rng.choice((rng.randint(16, 64), rng.randint(16, 64), rng.randint(128, max_prompt)))
        kind = rng.random()
        # Bands scale with the limit; for 256 they are 8-64, 64-128, and 128-256.
        if kind < 0.5:
            output_length = rng.randint(min(8, max_output // 4), max_output // 4)
        elif kind < 0.85:
            output_length = rng.randint(max_output // 4, max_output // 2)
        else:
            output_length = rng.randint(max_output // 2, max_output)
        if arrival_rate > 0:
            clock += rng.expovariate(arrival_rate) * 1000.0
        prompt = [128000] + [rng.randrange(1000, 100000) for _ in range(prompt_length - 1)]
        requests.append({
            "id": request_id,
            "prompt_tokens": prompt,
            "max_new_tokens": output_length,
            "arrival_ms": round(clock, 3),
        })
    return requests


def median_range(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def timeline_svg(runs, path):
    """One row per request: queued interval light, active interval dark."""
    width, row, left, gap = 900, 6, 90, 40
    end = max(r["finished_at_ms"] for _, rows in runs for r in rows)
    scale = (width - left - 20) / end
    height = sum(len(rows) * row + gap for _, rows in runs) + 30
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'font-family="sans-serif" font-size="12">',
             '<rect width="100%" height="100%" fill="white"/>']
    y = 20
    for label, rows in runs:
        parts.append(f'<text x="4" y="{y + 12}">{label}</text>')
        for index, r in enumerate(sorted(rows, key=lambda r: r["id"])):
            top = y + index * row
            a, s, f = (left + r[k] * scale for k in ("arrival_ms", "admitted_at_ms", "finished_at_ms"))
            parts.append(f'<rect x="{a:.1f}" y="{top}" width="{max(s - a, 0):.1f}" height="{row - 1}" fill="#c9d6e8"/>')
            parts.append(f'<rect x="{s:.1f}" y="{top}" width="{max(f - s, 0.5):.1f}" height="{row - 1}" fill="#2f5d9c"/>')
        y += len(rows) * row + gap
    seconds = end / 1000
    parts.append(f'<text x="{left}" y="{height - 6}">0 s</text>')
    parts.append(f'<text x="{width - 60}" y="{height - 6}">{seconds:.1f} s</text>')
    parts.append(f'<text x="{left + 120}" y="{height - 6}">light: waiting for a slot, dark: admitted until finished</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for all artifacts")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--arrival-rate", type=float, default=0.0,
                        help="Poisson arrivals per second; 0 submits every request at the start")
    parser.add_argument("--batch-timeout-ms", type=float, default=None,
                        help="fixed policy only; defaults to 0 when arrival-rate > 0")
    parser.add_argument("--max-prompt", type=int, default=384)
    parser.add_argument("--max-output", type=int, default=256)
    parser.add_argument("--cuda-graphs", action="store_true", help="replay decode steps from CUDA graphs")
    parser.add_argument("--stop-at-eos", action="store_true",
                        help="stop at EOS; output counts may then differ between policies")
    args = parser.parse_args()
    if args.requests < 1 or args.repeats < 1 or not 1 <= args.batch_size <= 16:
        parser.error("requests and repeats must be positive; batch size 1..16")
    if not 16 <= args.max_prompt <= 512 or args.max_output < 2 or args.max_prompt + args.max_output > 2048:
        parser.error("max-prompt must be 16..512 and max-prompt + max-output at most 2048")
    timeout = args.batch_timeout_ms
    if timeout is None and args.arrival_rate > 0:
        timeout = 0.0

    args.output.mkdir(parents=True, exist_ok=False)
    engine = args.engine.resolve()
    workload = make_workload(args.requests, args.seed, args.arrival_rate, args.max_prompt, args.max_output)
    request_path = args.output / "requests.json"
    request_path.write_text(json.dumps(workload) + "\n")
    metadata = {
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "requests_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "requests": args.requests, "batch_size": args.batch_size, "repeats": args.repeats,
        "seed": args.seed, "arrival_rate_per_s": args.arrival_rate, "fixed_batch_timeout_ms": timeout,
        "ignore_eos": not args.stop_at_eos,
        "cuda_graphs": args.cuda_graphs,
        "prompt_tokens": sum(len(r["prompt_tokens"]) for r in workload),
        "requested_output_tokens": sum(r["max_new_tokens"] for r in workload),
        "measurement": "fresh process per run with in-process --warmup; model loading and warm-up excluded",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    rng = random.Random(args.seed)
    runs = {policy: [] for policy in POLICIES}
    outputs = {policy: None for policy in POLICIES}
    last_rows = {}
    for repeat in range(1, args.repeats + 1):
        order = list(POLICIES)
        rng.shuffle(order)
        for policy in order:
            label = f"r{repeat}-{policy}"
            result_path = args.output / f"{label}.jsonl"
            command = [str(engine), "--model", str(args.model), "--input", str(request_path),
                       "--output", str(result_path), "--policy", policy,
                       "--batch-size", str(args.batch_size), "--warmup"]
            if not args.stop_at_eos:
                command.append("--ignore-eos")
            # Graphs need GPU token selection; both settings apply to both policies.
            command += ["--output-mode", "gpu"] + (["--cuda-graphs"] if args.cuda_graphs else [])
            if policy == "fixed" and timeout is not None:
                command += ["--batch-timeout-ms", str(timeout)]
            print(f"Running {label}", flush=True)
            with (args.output / f"{label}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            summary = json.loads(Path(str(result_path) + ".summary.json").read_text())
            if summary["status"] != "completed" or summary["requests"] != args.requests:
                raise RuntimeError(f"Incomplete run: {label}")
            rows = [json.loads(line) for line in result_path.read_text().splitlines() if line.strip()]
            tokens = {r["id"]: r["output_tokens"] for r in rows}
            if outputs[policy] is None:
                outputs[policy] = tokens
            elif outputs[policy] != tokens:
                print(f"warning: {label} generated different tokens than an earlier {policy} run", flush=True)
            last_rows[policy] = rows
            runs[policy].append({"run": label, **{k: summary[k] for k in (
                "tokens_per_second", "elapsed_ms", "output_tokens", "p95_total_ms", "total_ms", "ttft_ms",
                "queue_ms", "decode_steps", "mean_decode_batch", "slot_occupancy", "executor_busy_fraction",
                "device")}})
            print(f"{label}: {summary['tokens_per_second']:.1f} tokens/s, p95 {summary['p95_total_ms']:.0f} ms, "
                  f"{summary['decode_steps']} decode steps, occupancy {summary['slot_occupancy']:.2f}", flush=True)

    table = {}
    for policy in POLICIES:
        selected = runs[policy]
        table[policy] = {
            "runs": len(selected),
            "tokens_per_second": median_range([r["tokens_per_second"] for r in selected]),
            "p95_total_ms": median_range([r["p95_total_ms"] for r in selected]),
            "p50_total_ms": median_range([r["total_ms"]["p50"] for r in selected]),
            "p95_ttft_ms": median_range([r["ttft_ms"]["p95"] for r in selected]),
            "elapsed_ms": median_range([r["elapsed_ms"] for r in selected]),
            "decode_steps": median_range([r["decode_steps"] for r in selected]),
            "slot_occupancy": median_range([r["slot_occupancy"] for r in selected]),
            "executor_busy_fraction": median_range([r["executor_busy_fraction"] for r in selected]),
            "output_tokens": sorted({r["output_tokens"] for r in selected}),
        }
    fixed, continuous = table["fixed"], table["continuous"]
    speedup = continuous["tokens_per_second"]["median"] / fixed["tokens_per_second"]["median"]
    latency_ratio = continuous["p95_total_ms"]["median"] / fixed["p95_total_ms"]["median"]
    differing = sorted(i for i in outputs["fixed"] if outputs["fixed"][i] != outputs["continuous"].get(i))
    verdict = {
        "throughput_ratio": speedup,
        "p95_latency_ratio": latency_ratio,
        "throughput_target_met": speedup >= THROUGHPUT_TARGET,
        "latency_target_met": latency_ratio <= LATENCY_LIMIT,
        "simultaneous_requests": args.batch_size,
        "requests_with_different_tokens": differing,
    }
    report = {"metadata": metadata, "by_policy": table, "verdict": verdict, "measurements": runs}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    timeline_svg([(p, last_rows[p]) for p in POLICIES], args.output / "timeline.svg")

    def row(name, key, scale=1.0, digits=1):
        f, c = fixed[key]["median"] * scale, continuous[key]["median"] * scale
        return f"| {name} | {f:.{digits}f} | {c:.{digits}f} | {c / f:.2f} |"

    lines = [
        f"# Scheduler comparison on {runs['fixed'][0]['device']}",
        "",
        f"{args.requests} requests, {args.batch_size} slots, {args.repeats} runs per policy, seed {args.seed}, "
        + ("all submitted at the start" if args.arrival_rate <= 0 else f"Poisson arrivals at {args.arrival_rate:g}/s")
        + f". {metadata['requested_output_tokens']} requested output tokens"
        + (", EOS ignored." if not args.stop_at_eos else ", stopping at EOS."),
        "",
        "| Median over runs | Fixed | Continuous | Continuous / fixed |",
        "| --- | ---: | ---: | ---: |",
        row("Output tokens per second", "tokens_per_second"),
        row("p50 request latency (s)", "p50_total_ms", 0.001, 2),
        row("p95 request latency (s)", "p95_total_ms", 0.001, 2),
        row("p95 time to first token (s)", "p95_ttft_ms", 0.001, 2),
        row("Decode steps", "decode_steps", 1, 0),
        row("Slot occupancy", "slot_occupancy", 1, 2),
        row("Executor busy fraction", "executor_busy_fraction", 1, 2),
        "",
        f"- Throughput target (at least 1.25x): {'met' if verdict['throughput_target_met'] else 'not met'} "
        f"({speedup:.2f}x).",
        f"- p95 latency limit (at most 1.25x): {'met' if verdict['latency_target_met'] else 'not met'} "
        f"({latency_ratio:.2f}x).",
        f"- Requests whose tokens differ between policies: {len(differing)} of {args.requests}.",
        "",
        "![Request timeline of the last run of each policy](timeline.svg)",
    ]
    (args.output / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    sys.exit(main())
