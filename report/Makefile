# Both sources use XeTeX-compatible packages; Tectonic also handles bibliography passes.
LATEX ?= tectonic
.PHONY: all clean figures
all: paper.pdf slides.pdf slides-present.pdf

paper.pdf: paper.tex *.tex generated/* figures/*.pdf
	$(LATEX) --keep-logs paper.tex

slides.pdf: slides.tex generated/* figures/*.pdf figures/*.png
	$(LATEX) --keep-logs slides.tex

slides-present.pdf: slides-present.tex slides.tex generated/* figures/*.pdf figures/*.png
	$(LATEX) --keep-logs slides-present.tex

figures:
	cd .. && python3 python/report_cache_results.py

clean:
	rm -f *.log *.aux *.dvi *.blg *.bbl *.out *.nav *.snm *.toc *.xdv
