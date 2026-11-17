#!/usr/bin/env bash
# Download only the MIMIC-IV / MIMIC-IV-ED tables that src/mimic_cohort.py reads, onto the AWS instance.
# Run inside tmux. Needs PhysioNet credentialed access with both DUAs signed:
#   https://physionet.org/content/mimic-iv-ed/2.2/   https://physionet.org/content/mimiciv/3.1/
#
#   bash cloud/aws/download_mimic.sh
#
# wget asks for your PhysioNet password once per request (4 times). Nothing is stored.
# Data use agreement: the files stay on this instance; only aggregate metrics leave.
set -euo pipefail

USER_NAME="${PHYSIONET_USER:-swindar}"
DEST="${MIMIC_ROOT:-$HOME/data/mimic}"

fetch() {  # fetch <physionet path, e.g. mimic-iv-ed/2.2> <regex of wanted files>
  local base="https://physionet.org/files/$1/" dir="$DEST/$1"
  mkdir -p "$dir"; cd "$dir"
  if [ ! -s SHA256SUMS.txt ]; then
    echo "Fetching the $1 checksum list..."
    wget -nv -c --user "$USER_NAME" --ask-password "${base}SHA256SUMS.txt" || {
      echo "Download failed. 401 = wrong username or password; 403 = this dataset's DUA is not signed yet: https://physionet.org/content/$1/" >&2; exit 1; }
  fi
  P="$2" awk '$2 ~ ENVIRON["P"]' SHA256SUMS.txt > selected.sha256 || true
  [ -s selected.sha256 ] || { echo "No matching files in $1/SHA256SUMS.txt" >&2; head -20 SHA256SUMS.txt >&2; exit 1; }
  echo "$1: $(wc -l < selected.sha256) files"; awk '{print "  " $2}' selected.sha256
  awk -v base="$base" '{print base $2}' selected.sha256 > selected.urls
  wget -c -x -nH --cut-dirs=3 --user "$USER_NAME" --ask-password -i selected.urls
  sha256sum -c selected.sha256
}

fetch mimic-iv-ed/2.2 '^ed/(edstays|triage)\.csv(\.gz)?$'
fetch mimiciv/3.1    '^(hosp/(patients|admissions|transfers|diagnoses_icd)|icu/icustays)\.csv(\.gz)?$'
echo "Done. MIMIC tables are in $DEST"
