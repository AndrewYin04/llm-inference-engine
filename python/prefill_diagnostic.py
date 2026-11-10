"""Compare full versus split prefill in the engine and HF without changing tolerances."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from reference import compare_logits, digest, source_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--engine-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    raw_path = args.report.with_suffix(".hf-logits.json")
    if args.report.exists() or raw_path.exists():
        parser.error("Choose a new report path")
    cases = json.loads(args.cases.read_text())
    if len(cases) != 2:
        parser.error("Expected full and split cases from the prefill-split experiment")
    full_case, split_case = cases
    tokens = full_case["prompt_tokens"]
    if not (2 <= len(tokens) <= 512 and
            split_case["prompt_tokens"] == tokens[:-1] and
            split_case.get("teacher_tokens") == [tokens[-1]]):
        parser.error("Split case must consume the identical prompt prefix and final token")
    rows = [json.loads(line) for line in args.engine_output.read_text().splitlines() if line.strip()]
    full_engine = next(r for r in rows if r["id"] == full_case["id"] and r["step"] == 0)
    split_engine = next(r for r in rows if r["id"] == split_case["id"] and r["step"] == 1)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        parser.error("CUDA-enabled PyTorch and a GPU are required")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to("cuda").eval()

    def run(part, position=0, cache=None):
        total = position + len(part)
        return model(
            input_ids=torch.tensor([part], dtype=torch.long, device="cuda"),
            attention_mask=torch.ones((1, total), dtype=torch.long, device="cuda"),
            position_ids=torch.arange(position, total, device="cuda").unsqueeze(0),
            past_key_values=cache, use_cache=True, logits_to_keep=1,
        )

    with torch.inference_mode():
        full_output = run(tokens)
        full_hf = full_output.logits[0, -1].float().cpu().tolist()
        del full_output
        prefix = run(tokens[:-1])
        split_output = run(tokens[-1:], len(tokens) - 1, prefix.past_key_values)
        split_hf = split_output.logits[0, -1].float().cpu().tolist()

    def compare(name, actual, expected):
        result = compare_logits(actual, expected)
        actual_token = max(range(len(actual)), key=actual.__getitem__)
        expected_token = max(range(len(expected)), key=expected.__getitem__)
        result.update(name=name, actual_token=actual_token, expected_token=expected_token,
                      token_matches=actual_token == expected_token)
        failing = [i for i, (a, e) in enumerate(zip(actual, expected))
                   if abs(a - e) > 0.25 + 0.02 * abs(e)]
        failing.sort(key=lambda i: abs(actual[i] - expected[i]), reverse=True)
        result["largest_outside_tolerance"] = [
            {"vocabulary_id": i, "actual": actual[i], "expected": expected[i],
             "absolute_error": abs(actual[i] - expected[i])}
            for i in failing[:10]
        ]
        return result

    report = {
        "status": "recorded", "time_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Diagnostic comparisons, not an overall validation pass. Tolerances unchanged; each pair treats the second named path as expected.",
        **source_record(), "torch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0), "prompt_tokens": len(tokens),
        "cases_sha256": digest(args.cases), "engine_output_sha256": digest(args.engine_output),
        "config_sha256": digest(args.model / "config.json"),
        "comparisons": [
            compare("engine_full_vs_hf_full", full_engine["logits"], full_hf),
            compare("engine_split_vs_hf_split", split_engine["logits"], split_hf),
            compare("hf_full_vs_hf_split", full_hf, split_hf),
            compare("engine_full_vs_engine_split", full_engine["logits"], split_engine["logits"]),
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps({"full": full_hf, "split": split_hf}) + "\n")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    for row in report["comparisons"]:
        print(f"{row['name']}: outside={row['outside_tolerance']}, "
              f"max_error={row['max_absolute_error']}, token_matches={row['token_matches']}")
    print(f"Recorded {args.report}")


if __name__ == "__main__":
    main()
