#!/usr/bin/env bash
# Download only the MC-MED tables this project uses, onto the AWS instance. Run inside tmux.
#
#   bash cloud/aws/download_mcmed.sh core       # visits, pmh, split files, docs (enough for every experiment)
#   bash cloud/aws/download_mcmed.sh clinical   # + labs, orders, rads, meds, waveform_summary
#   bash cloud/aws/download_mcmed.sh numerics   # + minute-level numerics.csv (large)
#
# Waveforms (most of the 480 GB) are never downloaded by this script.
# wget asks for your PhysioNet password twice: once for the checksum list, once for the files.
# Nothing is stored: no .netrc, no password in the shell history or process list.
#
# Data use agreement: the files stay on this instance. Do not copy them to your laptop, Git, a public
# S3 bucket, or any online AI service. Only aggregate results leave (see run_mcmed.sh).
set -euo pipefail

TIER="${1:-core}"
USER_NAME="${PHYSIONET_USER:-swindar}"
BASE="https://physionet.org/files/mc-med/1.0.1/"
DEST="${MCMED_ROOT:-$HOME/data/mc-med/1.0.1}"
mkdir -p "$DEST"
cd "$DEST"

core='(^|/)(visits|pmh|split_(random|chrono)_(train|val|test))\.csv(\.gz)?$|(^|/)(README\.md|LICENSE\.txt|data-dictionary\.md)$'
clinical='(^|/)(labs|orders|rads|meds|waveform_summary)\.csv(\.gz)?$'
numerics='(^|/)numerics\.csv(\.gz)?$'
case "$TIER" in
  core) pattern="$core" ;;
  clinical) pattern="$core|$clinical" ;;
  numerics) pattern="$core|$clinical|$numerics" ;;
  *) echo "Unknown tier: $TIER (core | clinical | numerics)" >&2; exit 2 ;;
esac

if [ ! -s SHA256SUMS.txt ]; then
  echo "Fetching the checksum list (about 220 MB, mostly waveform entries)..."
  wget -q --show-progress -c --user "$USER_NAME" --ask-password "${BASE}SHA256SUMS.txt"
fi

# Keep only the tables we want; never a waveform path.
P="$pattern" awk '$2 ~ ENVIRON["P"] && $2 !~ /(^|\/)waveforms\//' SHA256SUMS.txt > selected.sha256 || true
if [ ! -s selected.sha256 ]; then
  echo "No matching files in SHA256SUMS.txt. First lines of the list, to check the layout:" >&2
  grep -v waveforms SHA256SUMS.txt | head -20 >&2
  exit 1
fi
echo "Selected $(wc -l < selected.sha256) files:"
awk '{print "  " $2}' selected.sha256

awk -v base="$BASE" '{print base $2}' selected.sha256 > selected.urls
df -h "$DEST" | tail -1 | awk '{print "Free space here: " $4}'
wget -c -x -nH --cut-dirs=3 --user "$USER_NAME" --ask-password -i selected.urls

echo "Verifying checksums..."
sha256sum -c selected.sha256
echo "Done. MC-MED tables are in $DEST"
