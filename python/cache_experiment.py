"""Paired end-to-end measurements of experimental RoPE/KV-store fusion.

Uses the same seeded, EOS-ignored requests for each variant. Models load in
fresh processes; in-process warmup is excluded from request elapsed time.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from compare_schedulers import make_workload


def summarize(pairs):
    if not pairs:
        raise ValueError("no paired runs")
    result = {}
    for key in ("tokens_per_second", "p95_total_ms", "elapsed_ms"):
        result[key] = {}
        for variant in ("separate", "fused"):
            values = [pair[variant][key] for pair in pairs]
            if any(not isinstance(x, (int, float)) or not 0 < x < float("inf") for x in values):
                raise ValueError("invalid measurement: " + key)
            result[key][variant] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    result["throughput_ratio_fused_over_separate"] = (
        result["tokens_per_second"]["fused"]["median"] / result["tokens_per_second"]["separate"]["median"])
    result["p95_ratio_fused_over_separate"] = (
        result["p95_total_ms"]["fused"]["median"] / result["p95_total_ms"]["separate"]["median"])
    return result


def tokens_by_id(path, requests):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = {r["id"]: r["max_new_tokens"] for r in requests}
    actual = {}
    for r in records:
        ident = r["id"]
        if ident in actual or ident not in expected:
            raise ValueError("duplicate or unexpected result ID")
        tokens = r["output_tokens"]
        if len(tokens) != expected[ident]:
            raise ValueError("result has wrong output length")
        actual[ident] = tokens
    if actual.keys() != expected.keys():
        raise ValueError("missing result IDs")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--gemm", choices=("separate", "fused", "lt", "custom"),
                        help="override both variants' projection backend; fused avoids Lt autotuning")
    parser.add_argument("--slots", type=int, nargs="+", default=[1, 4, 16],
                        help="slot counts to test (default: 1 4 16)")
    parser.add_argument("--policy", choices=("fixed", "continuous"), default="continuous",
                        help="fixed waits for full admission groups; useful for repeatable-shape controls")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("repeats must be 1..100")
    if len(set(args.slots)) != len(args.slots) or any(not 1 <= n <= 16 for n in args.slots):
        parser.error("slots must be distinct integers in 1..16")
    if not args.engine.is_file() or not (args.model / "model.safetensors").is_file():
        parser.error("engine or model.safetensors missing")
    args.output.mkdir(parents=True, exist_ok=False)
    requests = make_workload(64, 37, 0, 384, 256)
    workload = args.output / "requests.json"
    workload.write_text(json.dumps(requests, indent=2) + "\n")
    report = {
        "status": "running", "scope": "same GPU/model/workload and selected policy/backend; fusion toggle only",
        "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "workload_sha256": hashlib.sha256(workload.read_bytes()).hexdigest(),
        "model_path": str(args.model.resolve()), "repeats": args.repeats, "by_slots": {},
        "projection_override": args.gemm, "slot_counts": args.slots,
        "policy": args.policy,
        "interpretation": "Ratios and ranges describe these runs; do not infer statistical significance or enable a default from a microbenchmark alone.",
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        for slots in args.slots:
            pairs = []
            reference_tokens = None
            for repeat in range(args.repeats):
                pair = {}
                order = ("separate", "fused") if repeat % 2 == 0 else ("fused", "separate")
                for variant in order:
                    stem = args.output / f"slots-{slots}-{variant}-{repeat}"
                    output = stem.with_suffix(".jsonl")
                    command = [str(args.engine.resolve()), "--model", str(args.model.resolve()),
                               "--input", str(workload.resolve()), "--output", str(output.resolve()),
                               "--policy", args.policy, "--batch-size", str(slots),
                               "--ignore-eos", "--warmup", "--preset", "optimized"]
                    if variant == "fused":
                        command.append("--fused-rope-cache")
                    if args.gemm:
                        command.extend(["--gemm", args.gemm])
                    with stem.with_suffix(".log").open("w") as log:
                        log.write(json.dumps(command) + "\n"); log.flush()
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                    tokens = tokens_by_id(output, requests)
                    if reference_tokens is None:
                        reference_tokens = tokens
                    if tokens != reference_tokens:
                        differing = []
                        for ident in sorted(tokens):
                            actual, expected = tokens[ident], reference_tokens[ident]
                            if actual != expected:
                                index = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
                                differing.append({"id": ident, "first_token_index": index,
                                                  "reference_token": expected[index], "actual_token": actual[index]})
                        report["token_mismatch"] = {"slots": slots, "repeat": repeat, "variant": variant,
                                                    "file": output.name, "requests": differing}
                        raise ValueError("generated tokens differ between paired runs; inspect numerical evidence before reporting performance")
                    summary = json.loads(Path(str(output) + ".summary.json").read_text())
                    if summary.get("status") != "completed":
                        raise ValueError("incomplete engine summary")
                    pair[variant] = summary
                pairs.append(pair)
            report["by_slots"][str(slots)] = {"summary": summarize(pairs), "pairs": pairs, "all_tokens_identical": True}
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    for slots, data in report["by_slots"].items():
        summary = data["summary"]
        print(f"slots={slots}: throughput {summary['throughput_ratio_fused_over_separate']:.3f}x, "
              f"p95 latency {summary['p95_ratio_fused_over_separate']:.3f}x; identical tokens")


if __name__ == "__main__":
    main()
