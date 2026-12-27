# Paper build. pdfLaTeX (the text is English; no CJK support needed).
# Dependencies: texlive-latex-base texlive-latex-recommended texlive-latex-extra
#               texlive-fonts-recommended texlive-pictures latexmk
all: p2m.pdf

p2m.pdf: p2m.tex
	latexmk -pdf -interaction=nonstopmode p2m.tex

clean:
	latexmk -C
	rm -f *.aux *.log *.out *.fls *.fdb_latexmk
.PHONY: all clean
