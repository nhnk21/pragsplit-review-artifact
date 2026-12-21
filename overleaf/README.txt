PragSplit anonymous ACL review source, revised layout

Upload the contents of this ZIP to Overleaf and set the main document to
main.tex. Use pdfLaTeX and BibTeX. On a local LaTeX installation, the
Vietnamese text requires the T5 font encoding from vntex. The appendix uses the standard multicol package to place full-width tables in reading order. The standard zref-savepos package places appendix line numbers in the outer margins. After layout edits, recompile until references stabilize, as in the full build below.

A full local build:
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  bibtex main
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error main.tex

The architecture figure is included as a vector PDF. To regenerate it,
install Matplotlib and run: python figures/draw_arch_figure.py

The separate data and software companions contain the evaluation artifacts.
To check this source archive after extraction: sha256sum -c CHECKSUMS.sha256
