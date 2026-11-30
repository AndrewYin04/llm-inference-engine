# Final report and presentation

The canonical sources are `paper.tex` and `slides.tex` (Beamer). Both PDFs are
built with Tectonic. The report follows the professor's seven headings, with
references on a separate page. The announcement's stricter limit applies:
**at most 10 pages before references**; no appendix is needed to hide main text.

The team confirmed that the instructor approved GPU inference baselines and
GPU slot scaling instead of single/multithreaded CPU inference baselines and
CPU-thread scaling. The report explicitly labels that substitution.

## Evidence included

- November 28 GH200 main suite: 64 requests, 5,571 output tokens, three-run
  ladder medians, 1.80x continuous/fixed throughput, 0.56x p95 latency.
  Slot/context/load sweeps have **one run per point**, not three.
- The largest optimization: grouped-query attention, including the measured
  bottleneck shift from attention to projections.
- BF16 fixed-tolerance failures and the separately qualified FP32 study.
  Numerical success is **partly met**, not universally passed.
- November 30 cache fusion: four component runs, model-free and model-backed
  validation, sanitizers, five-pair controls, a 0.54% fixed-batch throughput
  gain and failed continuous comparisons with differing prefill groups.
  Fusion remains optional and is not included in the original headline preset.
- Required architecture/shared-data tables, proposal risks, all four members'
  owned work and role tables, repository process, and reproduction commands.

See `docs/final-report-checklist.md` for the requirement mapping and remaining
human sign-offs. The four role tables require each member's review; this is
not a claim that every planning action was recorded in Git.

## Build

```sh
# macOS, once:
brew install tectonic

# From the repository root:
TECTONIC_CACHE_DIR="$PWD/.cache/tectonic" make -C report
```

Tectonic downloads TeX support files on first use and caches them. Do not use
`pdflatex slides.tex`: the slide font setup needs XeTeX/fontspec support.
The Makefile now builds **both** documents by default. Arial is the existing
deck font; install it or change the font selection if unavailable.

## Regenerate figures and tables

```sh
python3 -m pip install -r report/requirements.txt
python3 python/report_cache_results.py

# Main-suite tables, when you have extracted or rerun the suite:
python3 python/report_tables.py results/<run> report/generated
```

`report_cache_results.py` reads committed source records directly:

- `docs/validation-results/vista-gh200-20261128/archive/vista-1177672.tar.gz.part-*`
  for the suite summary and Nsight SQLite trace;
- the same archive's batch and context sweep records;
- `docs/validation-results/vista-cache-fusion-20261130/fusion*.json` for paired
  component measurements.

It creates vector PDF figures and PNG previews for slot scaling, context
scaling, end-to-end phase accounting, a measured Nsight window, and cache
fusion. The Nsight profiling control uses custom GEMM/fused output and is
explicitly separate from the headline preset. Event-span accounting is not
claimed to be exclusive kernel time or a measured input-thread overlap fraction.

The old `0.abstract.tex`, `2.background.tex`, `5.related_work.tex` and
`6.conclusion.tex` are historical source fragments and are no longer included
by `paper.tex`. Current content is in the required ordered sections:
`1.introduction.tex` (Summary), `3.approach.tex` (What we built),
`correctness.tex`, `4.evaluation.tex`, `proposal-outcome.tex`,
`team-process.tex`, and `reproduction.tex`.

## Reproduction sign-off

The reviewed code/evidence is on `feature/tu-cache-followup`, not necessarily
merged into `main`. Use the report candidate tag `final-review-20261130` after
it is created, or an explicit reviewed commit. Do not run the historical
branch instructions from older checkpoint notes. The team must select its
actual submitted tag and confirm an exact-tag fresh-clone run on Vista before
submission; successful local document builds do not replace that GPU sign-off.
