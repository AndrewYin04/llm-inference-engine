# Report and slides

`paper.tex` is the report source. `slides.tex` contains the complete Beamer
deck. The outputs are `paper.pdf`, `slides.pdf` with all 18 slides, and
`slides-present.pdf` with the optional slides omitted from the presentation.
Both slide exports use the same content and preserve its order.

## Build

Install Tectonic and the Arial font used by the slides. From the repository
root, run this on Windows:

```sh
mingw32-make -C report
```

On Linux or macOS, use `make -C report`. Tectonic downloads its TeX support
files on the first build and caches them. The slide source uses fontspec and
needs Tectonic or another XeTeX-compatible engine.

## Regenerate figures

The checked-in figures and tables are sufficient to build the documents.
To regenerate them from recorded results:

```sh
python3 -m pip install -r report/requirements.txt
python3 python/report_cache_results.py
python3 python/report_tables.py results/<run> report/generated
```

The cache script reads the committed GH200 archive and November 30 JSON
records. The table script needs an extracted or newly completed suite run.
The profiling figures use their recorded control configuration, which differs
from the headline optimized preset.

## Submission checks

The report must have at most 10 main pages before references. The
[submission checklist](../docs/final-report-checklist.md) tracks member
confirmation of the role tables and the final reproduction run.

Main contains the report and evidence. Experimental cache-fusion code remains
on `feature/tu-cache-followup` and the review tag `final-review-20261130`.
The team still needs to select the submitted tag and complete a fresh-clone
Vista run at that revision. See the [Vista runbook](../docs/vista-runbook.md)
for the main suite and the separate cache experiment.
