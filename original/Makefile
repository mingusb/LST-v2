.PHONY: all clean

all: certification.pdf

certification.pdf: certification.tex
	pdflatex -interaction=nonstopmode certification.tex
	biber certification || true
	pdflatex -interaction=nonstopmode certification.tex
	pdflatex -interaction=nonstopmode certification.tex

clean:
	rm -f *.aux *.bbl *.bcf *.blg *.log *.out *.run.xml
