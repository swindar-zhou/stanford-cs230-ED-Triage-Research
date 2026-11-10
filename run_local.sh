#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
if [ "$(uname -s)" = "Linux" ]; then
  .venv/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
else
  .venv/bin/python -m pip install torch==2.7.1
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m src.download_data
.venv/bin/python -m src.build_cohort
.venv/bin/python -m src.experiment
.venv/bin/python -m src.report
.venv/bin/python -m pip freeze > results/environment.txt
if command -v latexmk >/dev/null 2>&1; then
  (cd reports/milestone && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
else
  echo 'Experiments finished. LaTeX source is ready; compile reports/milestone/main.tex with a LaTeX installation or Overleaf.'
fi
echo 'Done. Review reports/results_summary.md and results/ before submitting.'
