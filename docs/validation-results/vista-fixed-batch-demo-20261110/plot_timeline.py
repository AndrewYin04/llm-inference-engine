"""Render wall-clock scheduling intervals from the user-supplied timing table."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path(__file__).resolve().parent
with (root / "timings-from-transcript.csv").open() as source:
    rows = list(csv.DictReader(source))

fig, ax = plt.subplots(figsize=(12, 6.5))
fig.patch.set_facecolor("white")
colors = {"queue": "#dce2e8", "prefill": "#3568b0", "active": "#159383"}
for i, row in enumerate(rows):
    start, first, end = (float(row[k]) for k in ("prefill_start_ms", "first_token_ms", "finish_ms"))
    ax.barh(i, start, left=0, height=.56, color=colors["queue"])
    ax.barh(i, first - start, left=start, height=.56, color=colors["prefill"])
    ax.barh(i, end - first, left=first, height=.56, color=colors["active"])
    ax.text(end + 8, i, f"{end:.2f} ms", va="center", fontsize=9, color="#334155")

ax.axhline(3.5, color="#94a3b8", linewidth=1)
ax.axvline(550.77, color="#b45309", linestyle="--", linewidth=1.4)
ax.axvspan(82.79, 550.77, ymin=.55, ymax=.98, color="#f59e0b", alpha=.07)
ax.annotate("Two slots freed by 82.79 ms;\nnext group waits until 550.78 ms",
            xy=(325, .1), xytext=(200, -1.05), fontsize=10,
            color="#92400e", arrowprops={"arrowstyle": "->", "color": "#b45309"})
ax.set_yticks(range(8), [f"Request {r['id']} · group {r['group']} · {r['output_tokens']} tokens" for r in rows])
ax.set_ylim(7.7, -1.6)
ax.set_xlim(0, 1190)
ax.set_xlabel("Milliseconds since all eight requests were submitted", labelpad=10)
ax.set_title("Fixed batching delays admission after short requests finish", loc="left", fontsize=15, weight="bold", pad=35)
ax.text(0, 1.035, "Vista GH200 · batch size 4 · 8 requests · 544 output tokens · 1.050 s processing",
        transform=ax.transAxes, fontsize=10, color="#475569")
ax.grid(axis="x", color="#e2e8f0", linewidth=.7)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[Patch(color=colors["queue"], label="Queued before prefill"),
                   Patch(color=colors["prefill"], label="Prefill"),
                   Patch(color=colors["active"], label="Active after first token")],
          loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3, frameon=False)
fig.text(.02, .02, "Wall-clock intervals, not exclusive GPU time. Single run; timings transcribed from supplied terminal output.\n"
         "Continuous batching has not been implemented or measured.", fontsize=9, color="#475569")
fig.subplots_adjust(left=.27, right=.98, top=.81, bottom=.22)
fig.savefig(root / "fixed-batch-timeline.png", dpi=180)
fig.savefig(root / "fixed-batch-timeline.pdf")
plt.close(fig)
