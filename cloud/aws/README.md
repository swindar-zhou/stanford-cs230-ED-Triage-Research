# Running the MC-MED (Stanford ED) analysis on AWS

This follows the CS230 AWS setup guide (us-west-2, g4dn.xlarge, Deep Learning Base GPU AMI on Ubuntu 24.04,
SSH key `cs230.pem`). Only the differences for this project are listed here.

## Before you start (one time)

1. **PhysioNet.** Your account must have MC-MED access: credentialed, CITI training done, DUA signed.
   Check that the Files section of https://physionet.org/content/mc-med/1.0.1/ opens for you.
2. **AWS credits and GPU quota.** Follow the course guide: redeem the CS230 credit, set a budget alert,
   and request 4 vCPUs of *Running On-Demand G and VT instances* in us-west-2.
3. **Launch settings that differ from the guide:**
   - Storage: root volume **150 GiB gp3, encrypted**. Turn on encryption under *Configure storage → Advanced*.
     The core tables are small. Use 300 GiB or more only if you plan to download `numerics`.
   - Security group: SSH from *My IP* only, as in the guide. Keep port 8888 closed.

## Steps on the instance

```sh
ssh -i ~/.ssh/cs230.pem ubuntu@PUBLIC_DNS

# Private repo: authenticate with a GitHub token or `gh auth login`, then clone
git clone https://github.com/swindar-zhou/stanford-cs230-ED-Triage-Research.git
cd stanford-cs230-ED-Triage-Research
bash cloud/aws/setup_instance.sh          # uv, Python 3.11, torch with CUDA, tests

tmux new -s mcmed                         # downloads and runs survive a dropped SSH connection
bash cloud/aws/download_mcmed.sh core     # asks for your PhysioNet password twice; checks SHA-256
SMOKE=1 bash cloud/aws/run_mcmed.sh       # quick pass: one seed, few epochs, checks every code path
bash cloud/aws/run_mcmed.sh               # full run: profile, 3 cohorts, 5 seeds per model
# detach: Ctrl-b d     reattach: tmux attach -t mcmed
```

Copy back only the aggregate export, from your laptop:

```sh
scp -i ~/.ssh/cs230.pem ubuntu@PUBLIC_DNS:stanford-cs230-ED-Triage-Research/results/mcmed_export.tar.gz .
```

**Stop the instance** (EC2 → Instance state → Stop) whenever it is idle. A stopped instance still bills for
storage, but not for the GPU. **Terminate** it at the end of the project. Terminating also deletes the
encrypted copy of the data.

## What the download includes

| tier | files | used for |
|---|---|---|
| `core` | visits, pmh, split_random_*, split_chrono_*, README, data dictionary | every experiment in this repo |
| `clinical` | + labs, orders, rads, meds, waveform_summary | later ED-course work (not triage time) |
| `numerics` | + minute-level vitals | later work; large |

Waveforms make up most of the 480 GB and are never downloaded.

## Data use rules (PhysioNet credentialed DUA)

- The MC-MED files stay on the instance's encrypted volume. Do not copy them to a laptop, Git,
  a shared or public S3 bucket, or another person.
- Do not paste rows, chief-complaint lists or any visit-level output into an online AI service
  (chatbots, coding assistants, etc.). Share only the aggregate export, which suppresses counts under 11 visits.
- `.gitignore` already excludes `data/`. Model outputs saved as `.npz` stay under `data/` and are not exported.
