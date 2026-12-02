#!/usr/bin/env bash
# Rebuild everything from the pinned ProteinGym tables: tests, experiments,
# numbers, figures and the manuscript.  About seven minutes on two cores.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
PY="${PYTHON:-python3}"
$PY -m pgsub.metadata            # data/model_metadata.csv
$PY -m pytest -q                 # 43 tests
$PY -m pgsub.experiments         # results/*.csv
$PY -m pgsub.numbers             # results/numbers.json
$PY -m pgsub.figures             # paper/figures/*
$PY paper/build.py "$@"          # README.md and paper/manuscript.{md,tex,pdf}; pass --no-pdf without LaTeX
