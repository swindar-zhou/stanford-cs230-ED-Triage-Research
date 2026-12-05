#!/usr/bin/env bash
# One-time locked test evaluation (configs/locked_test_protocol_ehr.json) plus patient-level bootstrap CIs.
# Run inside tmux on the AWS instance, after run_mcmed.sh, run_mimic_external.sh and run_core_control.sh.
#
#   bash cloud/aws/run_locked_test.sh
#
# Output for your laptop: results/locked_test_export.tar.gz (aggregate metrics and CIs only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DEVICE=$($PY -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')
git describe --tags --exact-match 2>/dev/null | grep -q '^locked-test-ehr-v1$' || { echo "Check out tag locked-test-ehr-v1 first." >&2; exit 1; }

# 1. Patient-level bootstrap CIs for the validation results already on this instance.
$PY -m src.bootstrap_ci --split validation

# 2. Score each locked test split once.
$PY -m src.mimic_multimodal --data mcmed --evaluate-test --device "$DEVICE"
$PY -m src.mimic_multimodal --data mcmed --split temporal --evaluate-test --device "$DEVICE"
for name in mcmed_obs_discharge mcmed_obs_exclude; do
  $PY -m src.mimic_multimodal --data "$name" --evaluate-test --device "$DEVICE"
done
$PY -m src.mimic_multimodal --data mcmed --core-features --evaluate-test --device "$DEVICE"
$PY -m src.mimic_multimodal --data full --external mcmed --evaluate-test --device "$DEVICE"

# 3. Bootstrap CIs on the test predictions.
$PY -m src.bootstrap_ci --split test

# 4. Aggregate-only export.
tar -czf results/locked_test_export.tar.gz results/bootstrap_validation results/bootstrap_test \
  $(find results -maxdepth 2 \( -name 'metrics_test.csv' -o -name 'run_metadata_test.json' \) -path 'results/mimic_*')
echo "Done: results/locked_test_export.tar.gz"
