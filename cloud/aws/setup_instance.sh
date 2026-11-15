#!/usr/bin/env bash
# One-time setup on the CS230 AWS instance (Deep Learning Base GPU AMI, Ubuntu 24.04, g4dn.xlarge).
#   git clone <this repo> && cd stanford-cs230-ED-Triage-Research && bash cloud/aws/setup_instance.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

sudo apt-get update -q
sudo apt-get install -y -q git curl tmux wget
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uv-install.sh && sh /tmp/uv-install.sh && rm /tmp/uv-install.sh
fi
. "$HOME/.local/bin/env"

# Python 3.11 as in the README. The default PyPI torch wheel on Linux includes CUDA, so the T4 is used.
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.7.1
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python - <<'EOF'
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
EOF
.venv/bin/python -m pytest -q
df -h / | tail -1 | awk '{print "Disk free: " $4}'
echo "Setup done. Next: tmux new -s mcmed, then bash cloud/aws/download_mcmed.sh core"
