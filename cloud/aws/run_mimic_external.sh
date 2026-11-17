#!/usr/bin/env bash
# MIMIC -> Stanford external validation on the AWS instance. Run inside tmux, after download_mimic.sh
# and after run_mcmed.sh has built the MC-MED cohort. Validation split only; locked test splits are never scored.
#
#   SMOKE=1 bash cloud/aws/run_mimic_external.sh   # quick code-path check (one seed, few epochs)
#   bash cloud/aws/run_mimic_external.sh           # full run, 5 seeds
#
# Output for your laptop: results/mimic_external_export.tar.gz (aggregate metrics only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DEST="${MIMIC_ROOT:-$HOME/data/mimic}"
[ -f data/mimic_processed/mcmed.csv ] || { echo "MC-MED cohort missing. Run run_mcmed.sh first." >&2; exit 1; }
EXTRA=()
[ "${SMOKE:-0}" = 1 ] && EXTRA=(--smoke)
DEVICE=$($PY -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')

# 1. MIMIC-IV-ED cohort (all ED stays, same features and targets as the demo pipeline).
[ -f data/mimic_processed/full.csv ] || \
  $PY -m src.mimic_cohort --ed "$DEST/mimic-iv-ed/2.2/ed" --hosp "$DEST/mimiciv/3.1" --name full

# 2. Train and select on MIMIC, then score every arm unchanged on Stanford's validation split.
$PY -m src.mimic_multimodal --data full --external mcmed --device "$DEVICE" "${EXTRA[@]}"

# 3. Aggregate-only export.
tar -czf results/mimic_external_export.tar.gz $(find results -maxdepth 1 -type d -name 'mimic_full*external_mcmed*')
echo "Done. Copy to your laptop: results/mimic_external_export.tar.gz"
