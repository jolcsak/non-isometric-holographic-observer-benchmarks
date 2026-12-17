PYTHON ?= python3
export SOURCE_DATE_EPOCH ?= 0

.PHONY: verify figures pdf all clean

verify:
	$(PYTHON) -W error -B scripts/verify_non_isometric_ir_protection.py
	$(PYTHON) -W error -B scripts/verify_bmv_ppt_threshold_and_petz.py
	$(PYTHON) -W error -B scripts/verify_clpw_finite_crossed_product.py

figures: verify
	$(PYTHON) -W error -B scripts/generate_figures.py

pdf: figures
	cd note && pdflatex -interaction=nonstopmode main.tex > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null

all: pdf

clean:
	rm -f note/*.aux note/*.log note/*.out
	rm -rf scripts/__pycache__
