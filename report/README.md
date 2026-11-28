# Final report and slides

`paper.tex` (ACM template from the course) and `slides.tex` (Beamer) read
their numbers from `generated/`: `macros.tex` for headline values, one
`.tex` table per result, and `.csv` files that pgfplots draws.

Regenerate `generated/` from a `scripts/run_suite.sh` output directory, then
build:

```sh
python python/report_tables.py results/<run> report/generated
cp <precision study json> results/<run>/precision-study.json   # if it ran elsewhere
make -C report            # pdflatex + bibtex; or any LaTeX engine with pgfplots
```

The committed tables come from the GTX 1650 Ti run in
`docs/validation-results/msi-gtx1650ti-20261128/`. After the Vista run,
regenerate them and recheck the sentences in `4.evaluation.tex` that describe
GTX 1650 Ti behavior; several explain effects specific to a GPU without BF16
tensor cores.
