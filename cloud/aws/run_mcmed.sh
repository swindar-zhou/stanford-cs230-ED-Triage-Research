#!/usr/bin/env bash
# Run the Stanford (MC-MED) analyses on the AWS instance. Run inside tmux; validation split only.
#
#   bash cloud/aws/run_mcmed.sh            # profile + 3 cohorts + Stanford-only models (patient and temporal splits)
#   SMOKE=1 bash cloud/aws/run_mcmed.sh    # quick code-path check first (one seed, few epochs)
#
# The locked test split is never scored here (see configs/final_test_protocol.json).
# Output for your laptop: results/mcmed_export.tar.gz, aggregates only (no visit-level rows, no .npz).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DEST="${MCMED_ROOT:-$HOME/data/mc-med/1.0.1}"
ROOT_DIR=$(dirname "$(find "$DEST" -maxdepth 2 -name 'visits.csv*' | head -1)")
[ -n "$ROOT_DIR" ] && [ "$ROOT_DIR" != "." ] || { echo "visits.csv not found under $DEST. Run download_mcmed.sh first." >&2; exit 1; }
echo "MC-MED tables: $ROOT_DIR"
EXTRA=()
[ "${SMOKE:-0}" = 1 ] && EXTRA=(--smoke)
DEVICE=$($PY -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')

# 1. What the Stanford data shows before any model: destination mix, ESI vs destination,
#    informative missingness, bounce-backs, chief complaints. Compared with NHAMCS where available.
$PY -m src.mcmed_profile --root "$ROOT_DIR"

# 2. Cohorts: observation stays mapped to inpatient (primary), discharge, or excluded (sensitivity).
for obs in inpatient discharge exclude; do
  name=mcmed; [ "$obs" = inpatient ] || name="mcmed_obs_$obs"
  $PY -m src.mcmed_cohort --root "$ROOT_DIR" --name "$name" --observation "$obs"
done

# 3. Stanford-only models on the primary cohort: patient split (MC-MED's own random split) and
#    MC-MED's chronological split; then the observation sensitivity cohorts on the patient split.
$PY -m src.mimic_multimodal --data mcmed --device "$DEVICE" "${EXTRA[@]}"
$PY -m src.mimic_multimodal --data mcmed --split temporal --device "$DEVICE" "${EXTRA[@]}"
for name in mcmed_obs_discharge mcmed_obs_exclude; do
  $PY -m src.mimic_multimodal --data "$name" --device "$DEVICE" "${EXTRA[@]}"
done

# 4. Cross-site (MIMIC-trained, scored on Stanford) only if the full MIMIC cohort exists on this instance.
if [ -f data/mimic_processed/full.csv ]; then
  $PY -m src.mimic_multimodal --data full --external mcmed --device "$DEVICE" "${EXTRA[@]}"
else
  echo "Skipping MIMIC -> Stanford external validation: data/mimic_processed/full.csv not present."
fi

# 5. Aggregate-only export. Small cells (<11 visits) are suppressed in every exported JSON.
$PY -m src.mcmed_profile --sanitize results/mcmed_cohort_*.json
tar -czf results/mcmed_export.tar.gz \
  results/mcmed_profile.json results/mcmed_profile.md results/mcmed_cohort_*.json \
  $(find results -maxdepth 1 -type d \( -name 'mimic_mcmed*' -o -name '*external_mcmed*' \))
echo "Done. Copy to your laptop:  scp -i ~/.ssh/cs230.pem ubuntu@PUBLIC_DNS:$(pwd)/results/mcmed_export.tar.gz ."
