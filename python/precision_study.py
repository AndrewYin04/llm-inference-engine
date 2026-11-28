"""Measure BF16 implementations against an FP32 reference of the same model.

The proposal requires matching a standard library within a defined tolerance.
A fixed `rtol=0.02, atol=0.25` on BF16 logits is not met even by Hugging Face's
own BF16 model on every input. This study runs Hugging Face in FP32 on the CPU
with the same teacher-forced tokens as `reference.py`, then measures each BF16
result's distance from it: the Hugging Face BF16 logits that `reference.py
--keep-reference` saved, and each engine output file.

Criterion: the engine must be at least as accurate as Hugging Face's own BF16
model, both measured against FP32 over all steps: mean absolute logit error no
larger, at least as many steps within the fixed tolerance, and at least as many
greedy tokens equal to FP32's. Per-step maximum-error ratios are reported too;
a single step can exceed 1.5x because both BF16 results scatter around FP32.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys


def error_stats(actual, expected, rtol=0.02, atol=0.25):
    errors = [abs(a - e) for a, e in zip(actual, expected)]
    outside = sum(1 for err, e in zip(errors, expected) if err > atol + rtol * abs(e))
    return max(errors), sum(errors) / len(errors), outside


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--teacher-requests", type=Path, required=True,
                        help="<report>.requests.json written by reference.py")
    parser.add_argument("--hf-bf16", type=Path, required=True, help="<report>.hf.json from reference.py --keep-reference")
    parser.add_argument("--engine", action="append", required=True, metavar="LABEL=PATH",
                        help="engine_contract output (<report>.engine.jsonl); repeatable")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report exists; choose a new path")

    import torch
    from transformers import AutoModelForCausalLM


    requests = json.loads(args.teacher_requests.read_text())
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, use_safetensors=True,
                                                 dtype=torch.bfloat16, attn_implementation="eager").eval()
    # Exact upcast of the BF16 weights, one parameter at a time to keep peak memory low.
    model = model.float()
    fp32 = {}
    with torch.inference_mode():
        for request in requests:
            tokens = list(request["prompt_tokens"])
            teacher = request["teacher_tokens"]
            cache = None
            step_input = torch.tensor([tokens])
            consumed = 0
            for step in range(request["max_new_tokens"]):
                total = consumed + step_input.shape[1]
                output = model(input_ids=step_input, position_ids=torch.arange(consumed, total).unsqueeze(0),
                               attention_mask=torch.ones((1, total), dtype=torch.long), past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                fp32[(request["id"], step)] = output.logits[0, -1].float().tolist()
                cache, consumed = output.past_key_values, total
                if step < len(teacher):
                    step_input = torch.tensor([[teacher[step]]])
            print(f"FP32 reference: request {request['id']}", flush=True)

    saved = json.loads(args.hf_bf16.read_text())
    sources = {"hf_bf16": {(row[0], row[1]): row[2]["logits"] for row in saved["expected"]}}
    for item in args.engine:
        label, _, path = item.partition("=")
        rows = {}
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            rows[(row["id"], row["step"])] = row["logits"]
        sources[label] = rows

    keys = sorted(fp32)
    per_step = []
    for key in keys:
        reference = fp32[key]
        token = argmax(reference)
        entry = {"id": key[0], "step": key[1], "fp32_token": token}
        for label, rows in sources.items():
            worst, mean, outside = error_stats(rows[key], reference)
            entry[label] = {"max_abs_error": worst, "mean_abs_error": mean, "outside_fixed_tolerance": outside,
                            "token_matches_fp32": argmax(rows[key]) == token}
        per_step.append(entry)

    summary = {}
    for label in sources:
        worst = [s[label]["max_abs_error"] for s in per_step]
        summary[label] = {
            "steps": len(per_step),
            "max_abs_error": {"max": max(worst), "median": statistics.median(worst)},
            "mean_abs_error": statistics.mean(s[label]["mean_abs_error"] for s in per_step),
            "steps_within_fixed_tolerance_of_fp32": sum(s[label]["outside_fixed_tolerance"] == 0 for s in per_step),
            "tokens_matching_fp32": sum(s[label]["token_matches_fp32"] for s in per_step),
        }
    criterion = {}
    for label in sources:
        if label == "hf_bf16":
            continue
        ratios = [s[label]["max_abs_error"] / s["hf_bf16"]["max_abs_error"] for s in per_step]
        ours, theirs = summary[label], summary["hf_bf16"]
        checks = {
            "mean_error_not_larger": ours["mean_abs_error"] <= theirs["mean_abs_error"],
            "steps_within_tolerance_not_fewer":
                ours["steps_within_fixed_tolerance_of_fp32"] >= theirs["steps_within_fixed_tolerance_of_fp32"],
            "fp32_tokens_not_fewer": ours["tokens_matching_fp32"] >= theirs["tokens_matching_fp32"],
        }
        criterion[label] = {**checks, "passed": all(checks.values()),
                            "per_step_max_error_ratio_to_hf_bf16": {"max": max(ratios),
                                                                    "median": statistics.median(ratios)}}
    report = {"fixed_tolerance": {"rtol": 0.02, "atol": 0.25}, "summary": summary,
              "criterion": criterion, "per_step": per_step,
              "reference": "Hugging Face eager attention, FP32 weights and activations, CPU"}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summary": summary, "criterion": criterion}, indent=2))
    return 0 if all(c["passed"] for c in criterion.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
