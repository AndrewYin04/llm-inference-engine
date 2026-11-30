"""Turn a run_suite.sh output directory into LaTeX tables and plot data.

    python python/report_tables.py RESULTS_DIR report/generated [--label "GH200"]

Writes one .tex file per table, CSV files that pgfplots reads for figures, and
macros.tex with headline numbers (\\NAMEtokens etc.), so the report rebuilds
from new measurements without hand-copying numbers.
"""

import argparse
import csv
import json
from pathlib import Path


def tex_escape(text):
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def tabular(path, header, rows, align):
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", default="", help="prefix for macro names, e.g. msi or vista")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    macros = []

    def macro(name, value):
        macros.append(rf"\newcommand{{\{args.prefix}{name}}}{{{value}}}")

    suite = json.loads((args.results / "bench" / "summary.json").read_text())
    tables = suite["tables"]
    if "ladder" in tables:
        ladder = tables["ladder"]
        tabular(out / f"{args.prefix}ladder.tex",
                ["Configuration", "Tok/s", r"$\times$", "p95 (s)", "TTFT p95 (s)", "ms/step", "Occ."],
                [[r["config"], f"{r['tokens_per_second']:.1f}", f"{r['speedup_vs_serial_naive']:.2f}",
                  f"{r['p95_latency_s']:.2f}", f"{r['p95_ttft_s']:.2f}", f"{r['decode_gpu_ms_per_step']:.1f}",
                  f"{r['slot_occupancy']:.2f}"] for r in ladder], "lrrrrrr")
        write_csv(out / f"{args.prefix}ladder.csv", ["index", "config", "tokens_per_second", "speedup"],
                  [[i, r["config"], r["tokens_per_second"], r["speedup_vs_serial_naive"]] for i, r in enumerate(ladder)])
        by = {r["config"]: r for r in ladder}
        for name, (fixed, cont) in {"Naive": ("fixed-naive", "continuous-naive"),
                                    "Opt": ("fixed-optimized", "preset-optimized")}.items():
            macro(f"sched{name}Throughput", f"{by[cont]['tokens_per_second'] / by[fixed]['tokens_per_second']:.2f}")
            macro(f"sched{name}Latency", f"{by[cont]['p95_latency_s'] / by[fixed]['p95_latency_s']:.2f}")
        macro("serialTokens", f"{by['serial-naive']['tokens_per_second']:.1f}")
        macro("bestTokens", f"{by['preset-optimized']['tokens_per_second']:.1f}")
        macro("ladderSpeedup", f"{by['preset-optimized']['speedup_vs_serial_naive']:.1f}")
        macro("ladderRequests", suite["metadata"]["mixed_workload"]["requests"])
        macro("ladderOutputTokens", suite["metadata"]["mixed_workload"]["output_tokens"])
        macro("ladderRepeats", suite["metadata"]["repeats"])
    if "ops" in tables:
        rows = [r for r in tables["ops"] if r["phase"] == "decode"]
        ops = sorted({r["op"] for r in rows}, key=lambda op: -max(r["ms"] for r in rows if r["op"] == op))
        share = {(r["engine"], r["op"]): r for r in rows}
        tabular(out / f"{args.prefix}ops.tex", ["Decode operation", "Naive ms/step", "Optimized ms/step"],
                [[op, f"{share[('naive', op)]['per_call_ms']:.2f}" if ("naive", op) in share else "--",
                  f"{share[('optimized', op)]['per_call_ms']:.2f}" if ("optimized", op) in share else "--"]
                 for op in ops], "lrr")
    if "batch" in tables:
        write_csv(out / f"{args.prefix}batch.csv", ["policy", "slots", "tokens_per_second", "p95_latency_s"],
                  [[r["policy"], r["slots"], r["tokens_per_second"], r["p95_latency_s"]] for r in tables["batch"]])
    if "load" in tables:
        for policy in ("fixed", "continuous"):
            write_csv(out / f"{args.prefix}load-{policy}.csv", ["load", "tokens_per_second", "p50", "p95", "ttft95"],
                      [[r["load"], r["tokens_per_second"], r["p50_latency_s"], r["p95_latency_s"], r["p95_ttft_s"]]
                       for r in tables["load"] if r["policy"] == policy])
    if "context" in tables:
        runtime = {}
        for r in tables["context"]:
            runtime.setdefault(r["final_context"], {})[r["attention"]] = r["elapsed_s"]
        write_csv(out / f"{args.prefix}context-runtime.csv", ["tokens", "original", "fast"],
                  [[tokens, t["naive"], t["fast"]] for tokens, t in sorted(runtime.items())])
        tabular(out / f"{args.prefix}context.tex", ["Prompt", "Final context", "Attention", "ms/step", "Tok/s"],
                [[r["prompt_tokens"], r["final_context"], r["attention"], f"{r['decode_gpu_ms_per_step']:.1f}",
                  f"{r['tokens_per_second']:.1f}"] for r in tables["context"]], "rrlrr")

    bench_path = args.results / "kernel-bench.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text())
        macro("device", tex_escape(bench["device"]))
        tabular(out / f"{args.prefix}attention.tex",
                ["Phase", "Rows", "Context", r"Naive ($\mu$s)", r"Fast ($\mu$s)", r"$\times$"],
                [[r["phase"], r["rows"], r["context"], f"{r['naive_us']:.0f}", f"{r['fast_us']:.1f}",
                  f"{r['speedup']:.1f}"] for r in bench["attention"]], "lrrrrr")
        write_csv(out / f"{args.prefix}attention-decode.csv", ["rows", "context", "naive_us", "fast_us"],
                  [[r["rows"], r["context"], r["naive_us"], r["fast_us"]] for r in bench["attention"]
                   if r["phase"] == "decode"])
        tabular(out / f"{args.prefix}elementwise.tex",
                ["Operation", "Rows", r"Naive ($\mu$s)", r"Fast ($\mu$s)", r"$\times$"],
                [[r["op"], r["rows"], f"{r['naive_us']:.1f}", f"{r['fast_us']:.1f}", f"{r['speedup']:.1f}"]
                 for r in bench["elementwise"]], "lrrrr")
        tabular(out / f"{args.prefix}projections.tex",
                ["Rows", "Separate", "Fused", "cuBLASLt", "Custom", "Best GB/s"],
                [[r["rows"], f"{r['separate_us']:.0f}", f"{r['fused_us']:.0f}", f"{r['lt_us']:.0f}",
                  f"{r['custom_us']:.0f}", f"{r['best_weight_gbps']:.0f}"] for r in bench["projections"]], "rrrrrr")
        write_csv(out / f"{args.prefix}projections.csv", ["rows", "separate", "fused", "lt", "custom"],
                  [[r["rows"], r["separate_us"], r["fused_us"], r["lt_us"], r["custom_us"]] for r in bench["projections"]])
        tabular(out / f"{args.prefix}output.tex", ["Rows", r"CPU select ($\mu$s)", r"GPU argmax ($\mu$s)",
                                                   r"Fused ($\mu$s)"],
                [[r["rows"], f"{r['cpu_us']:.0f}", f"{r['gpu_us']:.0f}", f"{r['fused_us']:.0f}"]
                 for r in bench["output"]], "rrrr")
        macro("launchUs", f"{bench['launch']['direct_us_per_kernel']:.2f}")
        macro("graphNodeUs", f"{bench['launch']['graph_us_per_kernel']:.2f}")

    precision_path = args.results / "precision-study.json"
    if precision_path.exists():
        study = json.loads(precision_path.read_text())
        s = study["summary"]
        tabular(out / f"{args.prefix}precision.tex",
                ["Against FP32", "HF BF16", "Engine (original)", "Engine (optimized)"],
                [["Mean abs. logit error"] + [f"{s[k]['mean_abs_error']:.4f}" for k in ("hf_bf16", "baseline", "optimized")],
                 ["Median max error"] + [f"{s[k]['max_abs_error']['median']:.3f}" for k in ("hf_bf16", "baseline", "optimized")],
                 ["Steps within fixed tol."] + [f"{s[k]['steps_within_fixed_tolerance_of_fp32']}/{s[k]['steps']}"
                                                for k in ("hf_bf16", "baseline", "optimized")],
                 ["Tokens equal to FP32"] + [f"{s[k]['tokens_matching_fp32']}/{s[k]['steps']}"
                                             for k in ("hf_bf16", "baseline", "optimized")]], "lrrr")

    stages_path = args.results / "stages.tsv"
    if stages_path.exists():
        rows = [line.split("\t") for line in stages_path.read_text().splitlines()[1:] if line.strip()]
        tabular(out / f"{args.prefix}stages.tex", ["Stage", "Status", "Seconds"], rows, "llr")
    (out / f"{args.prefix}macros.tex").write_text("\n".join(macros) + "\n")
    print(f"wrote {len(list(out.iterdir()))} files to {out}")


if __name__ == "__main__":
    main()
