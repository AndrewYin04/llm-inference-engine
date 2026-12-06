# Report and slides

`paper.tex` is the report source and `slides.tex` contains the Beamer deck.
The outputs are `paper.pdf` and `slides.pdf`. The deck includes all 18 main
slides followed by three slides with setup, measurement and demo notes.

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
python3 python/report_performance.py
python3 python/report_tables.py results/<run> report/generated
```

The cache and performance scripts read the committed GH200 archives and
November 30 records. The table script needs an extracted or newly completed
suite run. The [reproduction guide](../docs/report-reproduction.md) gives the
archive extraction and all commands in order. The PDF keeps a shorter recipe.

[Supporting results](../docs/report-results.md) retains the extra sweeps,
counter measurements and older debugging results outside the PDF.

The main phase figure uses the trace of the optimized preset with CUDA graphs.
Supplemental operation timings use a separate configuration with graphs off.
The captions identify each configuration so those results stay distinct.

## Submission checks

This revision targets at most 10 pages including references, followed by
appendices. The
[submission checklist](../docs/final-report-checklist.md) tracks member
confirmation of the role tables and the final reproduction run.

The report includes the saved measurements. Experimental cache-fusion code remains
on `feature/tu-cache-followup` and the review tag `final-review-20261130`.
The team still needs to select the submitted tag and complete a fresh-clone
Vista run at that revision. See the [Vista runbook](../docs/vista-runbook.md)
for the main suite and the separate cache experiment.
