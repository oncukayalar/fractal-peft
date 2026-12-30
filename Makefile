.PHONY: sync test lint suite plots

sync:
	uv sync

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check src tests scripts
	.venv/bin/ruff format --check src tests scripts

suite:
	.venv/bin/python scripts/run_suite.py

plots:
	.venv/bin/python scripts/plot_mechanism_overview.py
	.venv/bin/python scripts/plot_results.py
	.venv/bin/python scripts/plot_phase3_figures.py
	.venv/bin/python scripts/plot_7b_continual_figures.py
	.venv/bin/python scripts/plot_scaling_and_lifelong_figures.py
