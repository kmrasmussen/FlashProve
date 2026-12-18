# Makefile for Incremental Multi-Turn Verifiable LLM Inference paper
MAIN = main
TEX_FILES = $(MAIN).tex $(wildcard sections/*.tex) references.bib

# Auto-detect available LaTeX engine (prefers tectonic, then latexmk, then pdflatex)
TECTONIC := $(shell command -v tectonic 2>/dev/null)
LATEXMK  := $(shell command -v latexmk 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
BIBTEX   := $(shell command -v bibtex 2>/dev/null)

.PHONY: all pdf clean distclean check

all: pdf

pdf: $(MAIN).pdf

$(MAIN).pdf: $(TEX_FILES)
ifdef TECTONIC
	$(TECTONIC) -X compile $(MAIN).tex
else ifdef LATEXMK
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error $(MAIN).tex
else ifdef PDFLATEX
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
else
	@echo "ERROR: No LaTeX engine found (tectonic, latexmk, or pdflatex)." >&2
	@echo "On NixOS/Nix, run: nix-shell -p tectonic --run 'make -C paper'" >&2
	@exit 1
endif

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).toc $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz \
	      sections/*.aux

distclean: clean
	rm -f $(MAIN).pdf
