#!/usr/bin/env bash
# Within-site control for MIMIC -> Stanford external validation: train and validate at Stanford on the shared
# core features only (no prior utilisation, Charlson or pain), the same feature set the external run uses.
# Run inside tmux after run_mcmed.sh. Validation split only.
#
#   SMOKE=1 bash cloud/aws/run_core_control.sh   # code-path check
#   bash cloud/aws/run_core_control.sh           # 5 seeds
#
# Output for your laptop: results/core_control_export.tar.gz (aggregate metrics only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
[ -f data/mimic_processed/mcmed.csv ] || { echo "MC-MED cohort missing. Run run_mcmed.sh first." >&2; exit 1; }
EXTRA=()
[ "${SMOKE:-0}" = 1 ] && EXTRA=(--smoke)
DEVICE=$($PY -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')
$PY -m src.mimic_multimodal --data mcmed --core-features --device "$DEVICE" "${EXTRA[@]}"
tar -czf results/core_control_export.tar.gz results/mimic_mcmed_core_features
echo "Done. Copy to your laptop: results/core_control_export.tar.gz"
