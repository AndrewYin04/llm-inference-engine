import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parents[1]
evidence = root / "docs/validation-results/vista-evidence-20261130-190709-1183811"
figures = root / "report/figures"
generated = root / "report/generated"
figures.mkdir(exist_ok=True)
generated.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.tight_layout(pad=0.5)
    fig.savefig(figures / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def duration(intervals):
    return sum(end - start for start, end in merged(intervals)) / 1e6


def overlap(left, right):
    left, right = merged(left), merged(right)
    total = 0
    i = j = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return total / 1e6


cpu = json.loads((evidence / "cpu/summary.json").read_text())
scaling = sorted((r for r in cpu["table"] if r["workload"] == "scaling" and r["version"] == "cpu"),
                 key=lambda r: r["threads"])
assert cpu["settings"]["dtype"] == "float32"
assert [r["threads"] for r in scaling] == [1, 2, 4, 8, 16, 32, 64, 72]
assert all(r["runs"] == 3 and r["output_tokens"] == 745 for r in scaling)
base = scaling[0]["median_s"]
fig, ax = plt.subplots(figsize=(4.9, 2.8))
threads = [r["threads"] for r in scaling]
ax.plot(threads, [base / r["median_s"] for r in scaling], "o-", color="0.1", label="Measured")
ax.plot([1, 72], [1, 72], ":", color="0.5", label="Ideal")
ax.set(xlabel="CPU threads", ylabel="Speedup over one thread", xticks=[1, 8, 16, 32, 64, 72],
       yticks=[1, 16, 32, 48, 64, 72], xlim=(0, 75), ylim=(0, 75))
speedup = base / scaling[-1]["median_s"]
ax.annotate(f"{speedup:.2f}x at {threads[-1]} threads", xy=(threads[-1], speedup), xytext=(25, 23),
            arrowprops={"arrowstyle": "-", "color": "0.4"}, fontsize=9)
ax.grid(alpha=0.2)
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "cpu-scaling-report")

fig, ax = plt.subplots(figsize=(4.9, 2.8))
size_rows = []
for version, count, label, marker, shade, style in [
        ("cpu", 1, "CPU, 1 thread", "s", "0.15", "-"),
        ("cpu", 32, "CPU, 32 threads", "o", "0.45", "--"),
        ("gpu-serial", None, "GPU, 1 request", "^", "0.1", ":")]:
    rows = sorted((r for r in cpu["table"] if r["workload"].startswith("size-")
                   and r["version"] == version and r["threads"] == count),
                  key=lambda r: int(r["workload"].split("-")[1]))
    assert len(rows) == 5 and all(r["runs"] == 3 and r["output_tokens"] == 32 for r in rows)
    size_rows.extend(rows)
    ax.plot([int(r["workload"].split("-")[1]) for r in rows], [r["median_s"] for r in rows],
            marker=marker, color=shade, linestyle=style, label=label)
ax.set(xlabel="Prompt length (tokens)", ylabel="Generation time (s, log scale)",
       xticks=[16, 64, 128, 256, 512], yscale="log", yticks=[0.01, 0.1, 1, 10, 100])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
ax.grid(which="major", alpha=0.2)
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3)
save(fig, "cpu-size-report")

archive = evidence / "archive"
parts = sorted(archive.glob("*.tar.gz.part-*"))
for line in (archive / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split()
    assert hashlib.sha256((archive / name).read_bytes()).hexdigest() == expected
with tarfile.open(fileobj=io.BytesIO(b"".join(p.read_bytes() for p in parts)), mode="r:gz") as tar:
    prefix = "evidence-20261130-190709-1183811/"
    summary = json.load(tar.extractfile(prefix + "nsys-headline.jsonl.summary.json"))
    database = tar.extractfile(prefix + "nsys-headline.sqlite").read()

with tempfile.TemporaryDirectory() as temporary:
    database_path = Path(temporary) / "headline.sqlite"
    database_path.write_bytes(database)
    con = sqlite3.connect(database_path)
    calls = con.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS "
                        "WHERE end IS NOT NULL ORDER BY start").fetchall()
    calls = [r for r in calls if r[2].startswith(("prefill ", "decode "))]
    calls = calls[-(summary["prefill_calls"] + summary["decode_steps"]):]
    assert sum(r[2].startswith("prefill ") for r in calls) == summary["prefill_calls"]
    assert sum(r[2].startswith("decode ") for r in calls) == summary["decode_steps"]
    start, end = calls[0][0], calls[-1][1]
    scheduler = calls[0][3]
    assert all(r[3] == scheduler for r in calls)

    def intervals(table, condition="", parameters=()):
        rows = con.execute(f"SELECT start,end FROM {table} WHERE end>? AND start<? {condition}",
                           (start, end, *parameters)).fetchall()
        return [(max(a, start), min(b, end)) for a, b in rows]

    kernels = intervals("CUPTI_ACTIVITY_KIND_KERNEL")
    h2d = intervals("CUPTI_ACTIVITY_KIND_MEMCPY", "AND copyKind=1")
    d2h = intervals("CUPTI_ACTIVITY_KIND_MEMCPY", "AND copyKind=2")
    memset = intervals("CUPTI_ACTIVITY_KIND_MEMSET")
    waits = con.execute("SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                        "JOIN StringIds s ON r.nameId=s.id WHERE r.end>? AND r.start<? "
                        "AND r.globalTid=? AND s.value LIKE '%Synchronize%'",
                        (start, end, scheduler)).fetchall()
    waits = [(max(a, start), min(b, end)) for a, b in waits]
    con.close()

window = (end - start) / 1e6
activity = kernels + h2d + d2h + memset
assert abs(sum(duration(x) for x in [kernels, h2d, d2h, memset]) - duration(activity)) < 0.001
phases = {"window_ms": window, "whole_run_ms": summary["elapsed_ms"],
          "outside_window_ms": summary["elapsed_ms"] - window,
          "kernels_ms": duration(kernels), "h2d_ms": duration(h2d), "d2h_ms": duration(d2h),
          "memset_ms": duration(memset), "gpu_gap_ms": window - duration(activity),
          "cpu_sync_wait_ms": duration(waits), "cpu_other_wall_ms": window - duration(waits),
          "gpu_during_cpu_wait_ms": overlap(activity, waits),
          "gpu_during_cpu_other_ms": duration(activity) - overlap(activity, waits),
          "window_start_ns": start, "window_end_ns": end,
          "prefill_calls": summary["prefill_calls"], "decode_calls": summary["decode_steps"]}
assert 0 <= phases["outside_window_ms"] < 5
phases["gpu_idle_cpu_wait_ms"] = phases["cpu_sync_wait_ms"] - phases["gpu_during_cpu_wait_ms"]
phases["gpu_idle_cpu_work_ms"] = phases["cpu_other_wall_ms"] - phases["gpu_during_cpu_other_ms"]
copies = phases["h2d_ms"] + phases["d2h_ms"] + phases["memset_ms"]
# Three partitions of the same window: GPU state, scheduler-thread state, and the two combined.
rows = [
    ("GPU", [(phases["kernels_ms"], "0.25", "", "Kernels"),
             (copies, "#c0560b", "", f"Copies (H2D {phases['h2d_ms']:.2f}, D2H {phases['d2h_ms']:.2f}, "
                                      f"memset {phases['memset_ms']:.2f} ms)"),
             (phases["gpu_gap_ms"], "white", "//", "GPU idle")]),
    ("Scheduler\nCPU thread", [(phases["cpu_other_wall_ms"], "0.85", "..", "CPU work (launch, schedule)"),
                               (phases["cpu_sync_wait_ms"], "0.6", "", "CPU waiting for GPU")]),
    ("Overlap", [(phases["gpu_during_cpu_wait_ms"], "0.45", "", "GPU busy, CPU waiting"),
                 (phases["gpu_during_cpu_other_ms"], "0.7", "xx", "GPU busy, CPU working"),
                 (phases["gpu_idle_cpu_work_ms"], "0.92", "\\\\", "GPU idle, CPU working"),
                 (phases["gpu_idle_cpu_wait_ms"], "white", "", "Both idle or waiting")]),
]
fig, ax = plt.subplots(figsize=(4.9, 3.9))
for row, (_, pieces) in enumerate(rows):
    left = 0
    small = 0
    for value, shade, hatch, label in pieces:
        ax.barh(row, value, left=left, color=shade, hatch=hatch, edgecolor="black", height=0.5,
                linewidth=0.6, label=label)
        if value > 100:
            ax.text(left + value / 2, row, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if shade in ("0.25", "0.45") else "black",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8} if hatch else None)
        elif value > 15:
            # Narrow segments: label above or below the bar so neighbours do not collide.
            above = small % 2 == 0
            small += 1
            ax.text(left + value / 2, row + (-0.3 if above else 0.3), f"{value:.1f}", ha="center",
                    va="bottom" if above else "top", fontsize=7.5)
        left += value
    assert abs(left - window) < 0.01
ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlim=(0, window),
       xlabel=f"Time in the {window:.1f} ms window (ms)")
ax.set_ylim(len(rows) - 0.2, -0.55)  # inverted; room for labels under the last bar
ax.grid(axis="x", alpha=0.15)
ax.legend(loc="upper center", bbox_to_anchor=(0.38, -0.28), ncol=2, frameon=False, fontsize=8)
save(fig, "headline-phases")

record = {"cpu_source": str((evidence / "cpu/summary.json").relative_to(root)),
          "trace_archive_sha256": hashlib.sha256(parts[0].read_bytes()).hexdigest(),
          "trace_window": "First measured prefill through last decode; warm-up excluded",
          "cpu_scaling": scaling, "cpu_size": size_rows,
          "full_workload": [r for r in cpu["table"] if r["workload"] == "full"],
          "headline_phases": phases}
(generated / "performance-evidence.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(phases, indent=2))
