paper.pdf: *.tex generated/*
	pdflatex paper
	bibtex paper
	pdflatex paper
	pdflatex paper

slides.pdf: slides.tex generated/*
	pdflatex slides

clean:
	rm -f *.log *.aux *.dvi *.blg *.bbl *.out *.nav *.snm *.toc
