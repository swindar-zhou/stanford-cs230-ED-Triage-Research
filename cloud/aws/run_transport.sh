#!/usr/bin/env bash
# Amendment 2 (configs/locked_test_amendment_2.json): why the MIMIC model loses accuracy at Stanford.
#   bash cloud/aws/run_transport.sh
# Output for your laptop: results/transport_export.tar.gz (aggregate tables only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DEVICE=$($PY -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')
# Stanford leave-one-group-out models for the feature-loss Shapley split (validation only).
for g in history comorbidity; do
  $PY -m src.mimic_multimodal --data mcmed --drop-groups "$g" pain --arms xgb_tabular tabular xgb_text fusion --device "$DEVICE"
done
$PY -m src.transport_analysis --split validation --parts B C
$PY -m src.transport_analysis --split test --parts A C --replicates 500
tar -czf results/transport_export.tar.gz results/transport_validation results/transport_test \
  $(find results -maxdepth 1 -type d -name 'mimic_mcmed_drop_*')
echo "Done: results/transport_export.tar.gz"
