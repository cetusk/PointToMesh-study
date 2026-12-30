# Paper build. pdfLaTeX (the text is English; no CJK support needed).
# Dependencies: texlive-latex-base texlive-latex-recommended texlive-latex-extra
#               texlive-fonts-recommended texlive-pictures latexmk
PAPERS = p2m.pdf p2m_paper1_core.pdf p2m_paper2_detail_ai.pdf p2m_paper3_svver.pdf p2m_paper4_lean4.pdf

all: $(PAPERS)

%.pdf: %.tex
	latexmk -pdf -interaction=nonstopmode $<

clean:
	latexmk -C
	rm -f *.aux *.log *.out *.fls *.fdb_latexmk
.PHONY: all clean
