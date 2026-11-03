import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def compare_logits(actual, expected, rtol=0.02, atol=0.25):
    if not actual or len(actual) != len(expected):
        raise ValueError("Logit vectors must have the same nonzero length")

    for value in actual + expected:
        if not math.isfinite(value):
            raise ValueError("Logits must be finite")

    errors = []
    failures = 0
    for actual_value, expected_value in zip(actual, expected):
        error = abs(actual_value - expected_value)
        tolerance = atol + rtol * abs(expected_value)
        errors.append(error)
        if error > tolerance:
            failures += 1

    return {
        "passed": failures == 0,
        "outside_tolerance": failures,
        "values": len(errors),
        "max_absolute_error": max(errors),
        "mean_absolute_error": sum(errors) / len(errors),
        "rtol": rtol,
        "atol": atol,
    }


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            value.update(block)

    return value.hexdigest()


def source_record():
    root = Path(__file__).resolve().parents[1]
    record = {"git_head": None, "git_dirty": None}
    git_path = shutil.which("git")
    if not git_path:
        return record

    revision = subprocess.run(
        [git_path, "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    )
    status = subprocess.run(
        [git_path, "status", "--porcelain"], cwd=root, capture_output=True, text=True
    )
    if revision.returncode == 0:
        record["git_head"] = revision.stdout.strip()
    if status.returncode == 0:
        record["git_dirty"] = bool(status.stdout.strip())

    return record


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['status']}: {path}")
    if report.get("reason"):
        print(report["reason"])


def read_requests(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Requests must be a nonempty JSON list")

    ids = set()
    for row in records:
        request_id = row.get("id")
        tokens = row.get("prompt_tokens")
        count = row.get("max_new_tokens")

        if (
            type(request_id) is not int
            or request_id < 0
            or request_id > 2**63 - 1
            or request_id in ids
        ):
            raise ValueError("Request IDs must be unique nonnegative 64-bit integers")
        if not isinstance(tokens, list) or not 1 <= len(tokens) <= 512:
            raise ValueError("Prompts must contain 1..512 tokens")

        for token in tokens:
            if type(token) is not int or not 0 <= token < 128256:
                raise ValueError("Invalid prompt token")

        if type(count) is not int or count < 1 or len(tokens) + count > 2048:
            raise ValueError("Invalid generation length")

        ids.add(request_id)

    return records


def generate_reference(model, records, max_steps):
    import torch

    expected = {}
    teacher_requests = []
    with torch.inference_mode():
        for request in records:
            prompt = request["prompt_tokens"]
            input_ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
            cache = None
            consumed = 0
            teacher = []
            steps = min(request["max_new_tokens"], max_steps)

            for step in range(steps):
                total = consumed + input_ids.shape[1]
                positions = torch.arange(consumed, total, device="cuda").unsqueeze(0)
                attention_mask = torch.ones((1, total), dtype=torch.long, device="cuda")
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )

                logits = output.logits[0, -1].float().cpu().tolist()
                token = max(range(len(logits)), key=logits.__getitem__)
                expected[(request["id"], step)] = {"token": token, "logits": logits}

                cache = output.past_key_values
                consumed = total
                input_ids = torch.tensor([[token]], dtype=torch.long, device="cuda")
                if step + 1 < steps:
                    teacher.append(token)

            teacher_request = dict(request)
            teacher_request["max_new_tokens"] = steps
            teacher_request["teacher_tokens"] = teacher
            teacher_requests.append(teacher_request)

    return expected, teacher_requests


SKIPPED = 77


def reference_child(model_dir, requests_path, steps, output):
    """Runs the Hugging Face model in its own process and saves the results.

    The engine starts only after this process exits, so PyTorch's CUDA context
    and cached allocations cannot reduce the engine's GPU memory. That matters
    on GPUs where the weights and KV cache use most of the memory.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as error:
        output.write_text(json.dumps({"skipped": f"Reference dependencies unavailable: {error}"}))
        return SKIPPED
    if not torch.cuda.is_available():
        output.write_text(json.dumps({"skipped": "A CUDA GPU is required for the BF16 reference run"}))
        return SKIPPED
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to("cuda").eval()
    expected, teacher_requests = generate_reference(model, read_requests(requests_path), steps)
    output.write_text(json.dumps({
        "device": torch.cuda.get_device_name(0),
        "expected": [[key[0], key[1], value] for key, value in expected.items()],
        "teacher_requests": teacher_requests,
    }))
    return 0


def compare_results(path, expected):
    comparisons = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        actual = json.loads(line)
        key = (actual["id"], actual["step"])
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or repeated engine result: {key}")

        reference = expected[key]
        comparison = compare_logits(actual["logits"], reference["logits"])
        comparison.update(
            id=key[0],
            step=key[1],
            token_matches=actual["token"] == reference["token"],
            actual_token=actual["token"],
            expected_token=reference["token"],
        )
        comparisons.append(comparison)
        seen.add(key)

    if seen != set(expected):
        raise ValueError("Engine did not return every requested step")

    return comparisons


def main():
    parser = argparse.ArgumentParser(
        description="Compare public engine outputs with an eager Hugging Face BF16 reference."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine-contract", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=int,
        default=3,
        help="Maximum output steps checked per request (default: 3)",
    )
    parser.add_argument("--engine-arg", action="append", default=[],
                        help="extra engine_contract option, e.g. --engine-arg=--fused-norm (repeatable)")
    parser.add_argument("--keep-reference", action="store_true",
                        help="keep the Hugging Face logits next to the report as <report>.hf.json")
    parser.add_argument("--reference-child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference_child:
        return reference_child(args.model, args.requests, args.steps, args.reference_child)
    if args.steps < 1:
        parser.error("--steps must be positive")

    teacher_path = args.report.with_suffix(".requests.json")
    output_path = args.report.with_suffix(".engine.jsonl")
    for path in (args.report, teacher_path, output_path):
        if path.exists():
            parser.error("A report or its data file already exists; choose a new --report path")

    report = {
        "status": "failed",
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        records = read_requests(args.requests)
        report.update(source_record())
        report.update(
            model_dir=str(args.model),
            model_sha256=digest(args.model / "model.safetensors"),
            requests_sha256=digest(args.requests),
            max_steps_per_request=args.steps,
            engine_args=args.engine_arg,
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        reference_path = args.report.with_suffix(".hf.json")
        try:
            child = subprocess.run([
                sys.executable, str(Path(__file__).resolve()),
                "--model", str(args.model), "--engine-contract", str(args.engine_contract),
                "--requests", str(args.requests), "--report", str(args.report),
                "--steps", str(args.steps), "--reference-child", str(reference_path),
            ])
            saved = json.loads(reference_path.read_text(encoding="utf-8")) if reference_path.exists() else {}
        finally:
            if not args.keep_reference:
                reference_path.unlink(missing_ok=True)
        if "skipped" in saved:
            report.update(status="skipped", reason=saved["skipped"])
            write_report(args.report, report)
            return SKIPPED
        if child.returncode or "expected" not in saved:
            raise RuntimeError(f"Reference process exited {child.returncode}")
        if len(saved["teacher_requests"]) != len(records):
            raise RuntimeError("Reference process returned the wrong number of requests")
        report.update(device=saved["device"])
        expected = {(row[0], row[1]): row[2] for row in saved["expected"]}
        teacher_requests = saved["teacher_requests"]

        teacher_path.write_text(json.dumps(teacher_requests) + "\n", encoding="utf-8")
        command = [
            str(args.engine_contract.resolve()),
            "--model", str(args.model.resolve()),
            "--requests", str(teacher_path.resolve()),
            "--output", str(output_path.resolve()),
            *args.engine_arg,
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(f"Engine exited {completed.returncode}: {completed.stderr.strip()}")

        comparisons = compare_results(output_path, expected)
        passed = all(row["passed"] and row["token_matches"] for row in comparisons)
        report.update(
            status="passed" if passed else "failed",
            comparisons=comparisons,
            engine_output=str(output_path),
            teacher_requests=str(teacher_path),
            note=(
                "Each decode consumes the reference token, so both engines see identical prefixes. "
                "Generation ignores EOS for this numerical check."
            ),
        )
        write_report(args.report, report)
        return 0 if passed else 1
    except Exception as error:
        report.update(status="failed", reason=str(error))
        write_report(args.report, report)
        return 1


if __name__ == "__main__":
    sys.exit(main())
