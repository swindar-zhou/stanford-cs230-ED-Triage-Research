#!/usr/bin/env bash
# Secondary analyses of the locked predictions (configs/locked_test_amendment_1.json), after run_locked_test.sh.
#   bash cloud/aws/run_secondary.sh
# Output for your laptop: results/secondary_export.tar.gz (aggregate tables only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
$PY -m src.subgroup_attrs --mcmed "${MCMED_VISITS:-$HOME/data/mc-med/1.0.1/data/visits.csv}" \
  --edstays "${MIMIC_EDSTAYS:-$HOME/data/mimic/mimic-iv-ed/2.2/ed/edstays.csv.gz}"
$PY -m src.secondary_analysis --split validation
$PY -m src.secondary_analysis --split test
tar -czf results/secondary_export.tar.gz results/secondary_validation results/secondary_test
echo "Done: results/secondary_export.tar.gz"
