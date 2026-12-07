#!/usr/bin/env bash
# Reproduce every table and figure in the paper from the data shipped in data/.
# Takes about two minutes. Data collection (steps 1-7) needs internet access and manual
# coding, so it is not run here; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY scripts/01_collect_and_score_reports.py --self-test
$PY scripts/08_validation_results.py
$PY scripts/09_main_analysis.py
$PY scripts/10_data_quality_checks.py
$PY scripts/11_adoption_dynamics.py
$PY scripts/12_sample_flow.py
$PY scripts/13_figures.py
echo "Done. Tables in results/tables, figures in results/figures."
