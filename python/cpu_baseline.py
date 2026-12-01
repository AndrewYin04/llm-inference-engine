"""CPU baselines for the report: Llama on 1..N CPU threads, and our GPU engine on
the same requests.

    python python/cpu_baseline.py --model DIR --output results/cpu \
        --engine build/inference

The CPU versions are Hugging Face Transformers (PyTorch, SDPA attention, KV
cache, greedy, EOS ignored) and serve one request at a time. Our engine needs
CUDA, so it cannot run on the CPU.

Phases, run in the order given to --phases:
  size     one request per prompt length, 32 output tokens: 1 thread, --multi
           threads, and the GPU engine
  scaling  first 8 requests of the 64-request workload, every thread count
  full     the whole 64-request workload: --multi threads and the GPU engine
  full1    the whole 64-request workload on 1 thread, one run (the slowest)

--choose-dtype FILE instead times BF16 and FP32 on 1 and --multi threads, then
writes the timings and the faster type to FILE, so the CPU baseline is not
slowed down by a number format this CPU handles badly.

Each run is a new process. The timer covers prompt processing, decoding, and
token selection, not model loading or a short warm-up. Every finished run is
saved, so rerunning the same command continues where it stopped. With
--time-limit, the script stops at the limit, saves, and exits with status 3.
"""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_schedulers import make_workload


class OutOfTime(Exception):
    pass


def generate(model, prompt, count):
    import torch

    ids = torch.tensor([prompt])
    cache = None
    tokens = []
    for _ in range(count):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(int(ids))
    return tokens


def read_bandwidth(threads):
    """Best of 5 reads of a 1 GiB array: how fast this many threads reach memory."""
    import torch

    data = torch.ones(2**28, dtype=torch.float32)
    best = 0.0
    for _ in range(5):
        start = time.perf_counter()
        data.sum()
        best = max(best, data.numel() * 4 / (time.perf_counter() - start) / 1e9)
    return best


def child(args):
    import torch
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    threads = args.child
    torch.set_num_threads(threads)
    bandwidth = read_bandwidth(threads)
    requests = json.loads(args.requests.read_text())
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True,
        dtype=getattr(torch, args.dtype), attn_implementation="sdpa").eval()
    latencies, outputs = [], {}
    with torch.inference_mode():
        generate(model, requests[0]["prompt_tokens"][:16], 2)
        start = time.perf_counter()
        for request in requests:
            began = time.perf_counter()
            outputs[request["id"]] = generate(model, request["prompt_tokens"], request["max_new_tokens"])
            latencies.append(time.perf_counter() - began)
        elapsed = time.perf_counter() - start
    count = sum(len(t) for t in outputs.values())
    args.result.write_text(json.dumps({
        "threads": torch.get_num_threads(), "elapsed_s": elapsed, "output_tokens": count,
        "tokens_per_second": count / elapsed, "service_s": latencies, "read_gb_per_s": bandwidth,
        "host": platform.node(), "dtype": args.dtype, "torch": torch.__version__, "transformers": transformers_version,
        "outputs": outputs}))


def child_command(args, threads, dtype, requests, result):
    command = [sys.executable, str(Path(__file__).resolve()), "--model", str(args.model), "--dtype", dtype,
               "--child", str(threads), "--requests", str(requests), "--result", str(result)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OMP_PLACES="cores", OMP_PROC_BIND="close", CUDA_VISIBLE_DEVICES="")
    return command, env


def choose_dtype(args, multi):
    """The faster type has the smaller product of its 1-thread and multi-thread times."""
    out = args.choose_dtype
    out.parent.mkdir(parents=True, exist_ok=True)
    requests, result = out.with_suffix(".requests.json"), out.with_suffix(".run.json")
    requests.write_text(json.dumps([{"id": 0, "prompt_tokens": [128000] + [1000 + i for i in range(63)],
                                     "max_new_tokens": 32}]))
    times = {}
    for dtype in args.dtypes.split(","):
        for threads in sorted({1, multi}):
            runs = []
            for _ in range(2):
                command, env = child_command(args, threads, dtype, requests, result)
                subprocess.run(command, env=env, check=True)
                record = json.loads(result.read_text())
                if record["threads"] != threads:
                    raise RuntimeError(f"asked for {threads} threads, PyTorch used {record['threads']}")
                runs.append(record["elapsed_s"])
            times.setdefault(dtype, {})[str(threads)] = runs
            print(f"{dtype:>9} threads={threads:<3} {min(runs):8.3f} s (best of 2)", flush=True)
    result.unlink()
    score = {dtype: math.prod(min(runs) for runs in by.values()) for dtype, by in times.items()}
    chosen = min(score, key=score.get)
    out.write_text(json.dumps({"chosen": chosen, "elapsed_s": times, "host": platform.node(),
                               "input": "64 prompt tokens, 32 output tokens"}, indent=2))
    print(f"chosen: {chosen}")
    return 0


def affinity():
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count()))


def cpu_name():
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        return next(line.split(":", 1)[1].strip() for line in out.splitlines() if line.startswith("Model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path, help="our inference binary; omit to skip the GPU runs")
    parser.add_argument("--threads", help="comma-separated counts (default: powers of two up to the CPUs allowed)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--phases", default="size,scaling,full,full1")
    parser.add_argument("--multi", type=int, help="thread count for the multithreaded size and full runs (default: all)")
    parser.add_argument("--choose-dtype", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dtypes", default="bfloat16,float32", help=argparse.SUPPRESS)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--quick", action="store_true", help="tiny inputs, one run: checks the script only")
    parser.add_argument("--time-limit", type=float, help="seconds before stopping and saving")
    parser.add_argument("--child", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--requests", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return child(args)
    phases = args.phases.split(",")
    if not set(phases) <= {"size", "scaling", "full", "full1"}:
        parser.error("--phases takes size, scaling, full, and full1")
    multi = args.multi or len(affinity())
    if not 1 <= multi <= len(affinity()):
        parser.error(f"--multi must be between 1 and the {len(affinity())} CPUs allowed")
    if args.choose_dtype:
        return choose_dtype(args, multi)
    if not args.output:
        parser.error("--output is required")

    deadline = time.monotonic() + args.time_limit if args.time_limit else None

    def run(command, **kwargs):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise OutOfTime
        try:
            subprocess.run(command, check=True, timeout=remaining, **kwargs)
        except subprocess.TimeoutExpired:
            raise OutOfTime from None

    allowed = affinity()
    if args.threads:
        counts = sorted({int(t) for t in args.threads.split(",")})
    else:
        counts = sorted({2**i for i in range(12) if 2**i < len(allowed)} | {len(allowed)})
    if counts[0] != 1 or counts[-1] > len(allowed):
        parser.error(f"thread counts must start at 1 and stay within the {len(allowed)} CPUs allowed; got {counts}")
    repeats = 1 if args.quick else args.repeats
    runs_dir, inputs = args.output / "runs", args.output / "inputs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(exist_ok=True)

    full = make_workload(64, 37, 0.0, 384, 256)
    if args.quick:
        full = [dict(r, prompt_tokens=r["prompt_tokens"][:16], max_new_tokens=3) for r in full[:2]]
    workloads = {"scaling": full[:8], "full": full}
    for length in (16, 32) if args.quick else (16, 64, 128, 256, 512):
        prompt = [128000] + [1000 + i for i in range(length - 1)]
        workloads[f"size-{length}"] = [{"id": 0, "prompt_tokens": prompt,
                                        "max_new_tokens": 3 if args.quick else 32, "arrival_ms": 0}]
    for name, requests in workloads.items():
        (inputs / f"{name}.json").write_text(json.dumps(requests))

    # The saved runs are only reusable with the same settings.
    settings = {"model": str(args.model.resolve()), "dtype": args.dtype, "quick": args.quick,
                "cpus_allowed": len(allowed), "cpu": cpu_name(),
                "multi": multi, "omp": "OMP_PLACES=cores OMP_PROC_BIND=close",
                "engine": str(args.engine.resolve()) if args.engine else None}
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        parser.error(f"{args.output} holds runs with different settings; choose a new --output")
    settings_path.write_text(json.dumps(settings, indent=2))

    records = []

    def keep(version, workload, repeat, threads, record):
        records.append({"version": version, "workload": workload, "repeat": repeat, "threads": threads, **record})
        print(f"{workload:>10} {version:>15} threads={threads or '-':<3} run {repeat}: "
              f"{record['elapsed_s']:9.3f} s  {record['tokens_per_second']:8.2f} tok/s", flush=True)

    def cpu(workload, threads, repeat):
        result = runs_dir / f"{workload}-cpu{threads}-r{repeat}.json"
        if not result.exists():
            partial = result.with_suffix(".partial")
            command, env = child_command(args, threads, args.dtype, inputs / f"{workload}.json", partial)
            run(command, env=env)
            partial.rename(result)
        record = json.loads(result.read_text())
        if record["threads"] != threads:
            raise RuntimeError(f"asked for {threads} threads, PyTorch used {record['threads']}")
        record.pop("outputs")
        keep("cpu", workload, repeat, threads, record)

    def gpu(workload, version, flags, repeat):
        if not args.engine:
            return
        result = runs_dir / f"{workload}-{version}-r{repeat}.json"
        if not result.exists():
            output = runs_dir / f"{workload}-{version}-r{repeat}.jsonl"
            summary_path = Path(str(output) + ".summary.json")
            output.unlink(missing_ok=True)
            summary_path.unlink(missing_ok=True)
            with result.with_suffix(".log").open("w") as log:
                run([str(args.engine.resolve()), "--model", str(args.model), "--input",
                                str(inputs / f"{workload}.json"), "--output", str(output), "--warmup",
                                "--ignore-eos", "--preset", "optimized", *flags],
                               stdout=log, stderr=subprocess.STDOUT)
            summary = json.loads(summary_path.read_text())
            result.write_text(json.dumps({
                "elapsed_s": summary["elapsed_ms"] / 1000, "output_tokens": summary["output_tokens"],
                "tokens_per_second": summary["tokens_per_second"], "device": summary["device"],
                "host": platform.node()}))
        keep(version, workload, repeat, None, json.loads(result.read_text()))

    serial = ("gpu-serial", ["--policy", "fixed", "--batch-size", "1"])
    continuous = ("gpu-continuous", ["--policy", "continuous", "--batch-size", "16"])

    def save():
        groups = {}
        for r in records:
            groups.setdefault((r["workload"], r["version"], r["threads"]), []).append(r)
        table = []
        for (workload, version, threads), rows in groups.items():
            times = [r["elapsed_s"] for r in rows]
            row = {"workload": workload, "version": version, "threads": threads, "runs": len(rows),
                   "median_s": statistics.median(times), "min_s": min(times), "max_s": max(times),
                   "output_tokens": rows[0]["output_tokens"], "hosts": sorted({r["host"] for r in rows}),
                   "median_tokens_per_second": statistics.median(r["tokens_per_second"] for r in rows)}
            if version == "cpu":
                row["median_read_gb_per_s"] = statistics.median(r["read_gb_per_s"] for r in rows)
            table.append(row)
        one = next((r["median_s"] for r in table if (r["workload"], r["version"], r["threads"]) == ("scaling", "cpu", 1)), None)
        for row in table:
            if one and row["workload"] == "scaling" and row["version"] == "cpu":
                s, n = one / row["median_s"], row["threads"]
                row["speedup"] = s
                if n > 1:
                    # Karp-Flatt: the serial fraction that Amdahl's law implies for this speedup.
                    row["serial_fraction"] = (1 / s - 1 / n) / (1 - 1 / n)
        (args.output / "summary.json").write_text(json.dumps({"settings": settings, "table": table}, indent=2))

    def measure():
        # Within a phase, every configuration runs once before any repeats, so
        # a phase that is cut short still covers as much as possible.
        for phase in phases:
            for repeat in range(1, (1 if phase == "full1" else repeats) + 1):
                if phase == "size":
                    for workload in (w for w in workloads if w.startswith("size-")):
                        for threads in sorted({1, multi}):
                            cpu(workload, threads, repeat)
                        gpu(workload, *serial, repeat)
                elif phase == "scaling":
                    for threads in reversed(counts):
                        cpu("scaling", threads, repeat)
                    for version, flags in (serial, continuous):
                        gpu("scaling", version, flags, repeat)
                elif phase == "full":
                    cpu("full", multi, repeat)
                    for version, flags in (serial, continuous):
                        gpu("full", version, flags, repeat)
                else:
                    cpu("full", 1, repeat)

    status = 0
    try:
        measure()
    except OutOfTime:
        print("time limit reached; finished runs are saved")
        status = 3
    finally:
        if records:
            save()
    print(f"wrote {args.output / 'summary.json'}")
    return status


if __name__ == "__main__":
    sys.exit(main())
