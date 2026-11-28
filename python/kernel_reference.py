"""Check every original and optimized GPU kernel against PyTorch reference tensors.

Builds inputs and expected outputs with PyTorch on the CPU, using Hugging Face's
own Llama modules where they exist (RMSNorm, Llama 3 rotary embedding) and the
eager attention computation otherwise. `kernel_bench --verify` runs both kernel
versions on the same inputs; each output is compared with
`rtol=0.02, atol=0.02`, and selected tokens must match exactly. No model
weights are needed.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from reference import compare_logits, digest, source_record, write_report

HIDDEN, KV_WIDTH, INTERMEDIATE = 2048, 512, 8192
QKV_WIDTH, GATE_UP_WIDTH = HIDDEN + 2 * KV_WIDTH, 2 * INTERMEDIATE


def build_cases(torch, directory):
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb

    cases, expected = [], {}

    def save(case_id, name, tensor):
        tensor.float().contiguous().numpy().tofile(directory / f"{case_id}.{name}.f32")

    for rows, scale in [(1, 1.0), (3, 0.01), (17, 100.0)]:
        case_id = f"rms-{rows}-{scale:g}"
        x = (torch.randn(rows, HIDDEN) * scale).to(torch.bfloat16)
        weight = (torch.randn(HIDDEN) * 0.1 + 1.0).to(torch.bfloat16)
        norm = LlamaRMSNorm(HIDDEN, eps=1e-5).to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(weight)
            expected[case_id] = norm(x)
        save(case_id, "input", x)
        save(case_id, "weight", weight)
        cases.append({"id": case_id, "op": "rms_norm", "rows": rows, "epsilon": 1e-5})

    for rows in (1, 5):
        case_id = f"add-rms-{rows}"
        x = (torch.randn(rows, HIDDEN) * 3).to(torch.bfloat16)
        addend = torch.randn(rows, HIDDEN).to(torch.bfloat16)
        weight = (torch.randn(HIDDEN) * 0.1 + 1.0).to(torch.bfloat16)
        norm = LlamaRMSNorm(HIDDEN, eps=1e-5).to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(weight)
            expected[case_id] = norm(x + addend)  # BF16 residual add, as in the model
        save(case_id, "input", x)
        save(case_id, "addend", addend)
        save(case_id, "weight", weight)
        cases.append({"id": case_id, "op": "add_rms_norm", "rows": rows, "epsilon": 1e-5})

    positions = [0, 15, 16, 127, 511, 2047]
    for factor in (8.0, 32.0):
        case_id = f"rope-factor-{factor:g}"
        config = LlamaConfig(
            hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=16, num_attention_heads=32,
            num_key_value_heads=8, head_dim=64, max_position_embeddings=131072, rope_theta=500000.0,
            rope_scaling={"rope_type": "llama3", "factor": factor, "low_freq_factor": 1.0,
                          "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
        rotary = LlamaRotaryEmbedding(config)
        rows = len(positions)
        qkv = torch.randn(rows, QKV_WIDTH).to(torch.bfloat16)
        q = qkv[:, :HIDDEN].reshape(rows, 32, 64).transpose(0, 1).unsqueeze(0)
        k = qkv[:, HIDDEN:HIDDEN + KV_WIDTH].reshape(rows, 8, 64).transpose(0, 1).unsqueeze(0)
        cos, sin = rotary(q, torch.tensor([positions]))
        q_rot, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k_rot, _ = apply_rotary_pos_emb(k, k, cos, sin)
        result = qkv.clone()
        result[:, :HIDDEN] = q_rot[0].transpose(0, 1).reshape(rows, HIDDEN)
        result[:, HIDDEN:HIDDEN + KV_WIDTH] = k_rot[0].transpose(0, 1).reshape(rows, KV_WIDTH)
        expected[case_id] = result
        save(case_id, "qkv", qkv)
        cases.append({"id": case_id, "op": "rope", "rows": rows, "positions": positions, "factor": factor})

    rows = 3
    case_id = "silu-3"
    gate_up = (torch.randn(rows, GATE_UP_WIDTH) * 3).to(torch.bfloat16)
    gate, up = gate_up[:, :INTERMEDIATE], gate_up[:, INTERMEDIATE:]
    expected[case_id] = torch.nn.functional.silu(gate) * up  # BF16, as in LlamaMLP
    save(case_id, "gate_up", gate_up)
    cases.append({"id": case_id, "op": "silu", "rows": rows})

    for length in (1, 16, 17, 33, 300, 2048):
        case_id = f"attention-{length}"
        row_positions = list(dict.fromkeys([length - 1, 0, length // 2]))
        rows = len(row_positions)
        query = torch.randn(rows, 32, 64).to(torch.bfloat16)
        key = torch.randn(length, 8, 64).to(torch.bfloat16)
        value = torch.randn(length, 8, 64).to(torch.bfloat16)
        expanded_key = key.repeat_interleave(4, dim=1).transpose(0, 1)
        expanded_value = value.repeat_interleave(4, dim=1).transpose(0, 1)
        # Eager Hugging Face attention: BF16 scores, FP32 softmax, BF16 probabilities.
        scores = torch.matmul(query.transpose(0, 1), expanded_key.transpose(1, 2)) * 0.125
        mask = torch.arange(length)[None, :] > torch.tensor(row_positions)[:, None]
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probabilities = torch.softmax(scores.float(), dim=-1).to(torch.bfloat16)
        expected[case_id] = torch.matmul(probabilities, expanded_value).transpose(0, 1).reshape(rows, HIDDEN)
        save(case_id, "query", query.reshape(rows, HIDDEN))
        save(case_id, "key", key.reshape(length, KV_WIDTH))
        save(case_id, "value", value.reshape(length, KV_WIDTH))
        cases.append({"id": case_id, "op": "attention", "rows": rows, "length": length, "positions": row_positions})

    vocabulary = 8192
    for rows in (1, 4, 16):
        case_id = f"logits-argmax-{rows}"
        x = torch.randn(rows, HIDDEN).to(torch.bfloat16)
        weight = (torch.randn(vocabulary, HIDDEN) * 0.05).to(torch.bfloat16)
        logits = (x.float() @ weight.float().T).to(torch.bfloat16)  # FP32 accumulation, BF16 logits
        expected[case_id] = torch.argmax(logits.float(), dim=-1).float()  # first maximum on ties
        save(case_id, "x", x)
        save(case_id, "weight", weight)
        cases.append({"id": case_id, "op": "logits_argmax", "rows": rows, "vocabulary": vocabulary})

    (directory / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    return cases, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel-bench", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    data = args.report.with_suffix(".data")
    if args.report.exists() or data.exists():
        parser.error("report or its data directory exists; choose a new --report path")
    report = {"status": "failed", "time_utc": datetime.now(timezone.utc).isoformat(), "model_weights_required": False}
    try:
        try:
            import numpy  # noqa: F401  (tensor.numpy() needs it)
            import torch
            import transformers
        except ImportError as error:
            report.update(status="skipped", reason=f"Reference dependencies unavailable: {error}")
            write_report(args.report, report)
            return 77
        torch.manual_seed(37)
        report.update(source_record())
        report.update(torch=torch.__version__, transformers=transformers.__version__, reference_device="cpu",
                      kernel_bench_sha256=digest(args.kernel_bench))
        data.mkdir(parents=True)
        cases, expected = build_cases(torch, data)
        completed = subprocess.run([str(args.kernel_bench.resolve()), "--verify", str(data.resolve())],
                                   capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError(f"kernel_bench exited {completed.returncode}: {completed.stderr.strip()}")
        import numpy as np
        outputs = {row["id"]: row["outputs"] for row in json.loads((data / "outputs.json").read_text())}
        comparisons = []
        for case in cases:
            want = expected[case["id"]].float().flatten().tolist()
            for variant in ("naive", "fast"):
                got = np.fromfile(data / outputs[case["id"]][variant], dtype=np.float32).tolist()
                if case["op"] == "logits_argmax":
                    result = {"passed": got == want, "tokens": got, "expected_tokens": want}
                else:
                    result = compare_logits(got, want, rtol=0.02, atol=0.02)
                result.update(id=case["id"], op=case["op"], variant=variant)
                comparisons.append(result)
                print(f"{case['id']:>20} {variant:>5}: {'passed' if result['passed'] else 'FAILED'}"
                      + (f" (max error {result['max_absolute_error']:.4g})" if "max_absolute_error" in result else ""),
                      flush=True)
        passed = all(row["passed"] for row in comparisons)
        report.update(status="passed" if passed else "failed", comparisons=comparisons, data=str(data))
        write_report(args.report, report)
        return 0 if passed else 1
    except Exception as error:
        report.update(status="failed", reason=str(error))
        write_report(args.report, report)
        return 1


if __name__ == "__main__":
    sys.exit(main())
