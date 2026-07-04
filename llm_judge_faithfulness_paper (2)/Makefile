PAPER = main

all: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex references.bib acl.sty
	pdflatex $(PAPER).tex
	bibtex $(PAPER)
	pdflatex $(PAPER).tex
	pdflatex $(PAPER).tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lot *.lof

distclean: clean
	rm -f $(PAPER).pdf

.PHONY: all clean distclean
