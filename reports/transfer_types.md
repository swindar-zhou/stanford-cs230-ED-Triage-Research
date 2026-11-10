# Psychiatric vs medical transfer (train 2020 / validation 2021)

**Question.** The `hospital_transfer` label merges two NHAMCS flags: transfer to a psychiatric
hospital (TRANPSYC) and transfer to a non-psychiatric hospital (TRANOTH, called *medical transfer*
here). The flags never co-occur. Are these the same prediction problem?

**Data.** Adult visits in the existing cohort: psychiatric transfers 142 (2020) and 103 (2021);
medical transfers 236 and 267. Psychiatric transfers are 28–38% of all transfers. 2022 not read.
Code: `src/transfer_types.py`, `src/figures_transfer_types.py`; outputs in `results/transfer_types_v1`.

## 1. They are different patients in different hospitals

![Profile](figures/transfer_types_profile.png)

| 2021 validation | Psychiatric transfer | Medical transfer | Critical care |
|---|---:|---:|---:|
| Median age | 37 | 64 | 63 |
| Mental-health reason for visit | 92% | 12% | 11% |
| Homeless | 13% | 0.7% | 1.8% |
| Substance abuse / depression history | 31% / 47% | 8% / 13% | 11% / 13% |
| Pulse oximetry < 92% | 1% | 13% | 13% |
| Non-metro hospital | 12% | 45% | 9% |
| Hospital has EM residency | 46% | 18% | 38% |

Medical transfers look clinically like critical-care admissions (older, hypoxic, more chronic
disease) but happen at non-metro, non-teaching EDs. Psychiatric transfers are young patients with
mental-health complaints, often homeless or with substance use, and they leave teaching hospitals
as often as anywhere else.

![Rates by hospital type](figures/transfer_types_rates.png)

In both years, non-metro EDs transfer about **6.5–6.7%** of adult visits for medical reasons versus
**1.5–1.6%** at metro EDs; psychiatric transfer is *lower* at non-metro EDs (0.4–0.7% vs 0.9–1.4%).

![Top reasons](figures/transfer_types_reasons.png)

## 2. The merged label hides that models mostly find psychiatric transfers

| model (merged label, top 5% by P(transfer)) | psychiatric caught | medical caught |
|---|---:|---:|
| LR, base features (section 1) | 57% | **8%** |
| XGBoost, patient+hospital (section 2) | 55% | 24% |

Section 1's "22% of transfers caught" was mostly psychiatric transfers found through reason codes.
Medical transfers were barely above chance with base features (random alerts would catch 5%); the section 2 hospital features are
what lifted them.

## 3. Separate models confirm two different mechanisms

![Models](figures/transfer_types_models.png)

| separate XGBoost (5 seeds) | hospital only | patient only | patient + hospital |
|---|---:|---:|---:|
| Psychiatric transfer AUROC | 0.55 | **0.95** | 0.94 |
| Medical transfer AUROC | 0.64 | 0.74 | **0.79** |
| Psychiatric recall @5% | 9% | 72% | 69% |
| Medical recall @5% | 19% | 19% | **31%** |

- Psychiatric transfer is predicted almost entirely by **reason codes** (75% of AUPRC lost when they
  are shuffled); hospital features add nothing.
- Medical transfer depends on **hospital characteristics** (60% of AUPRC lost) and base clinical
  features (46%), and only the combination works well.

## Interpretation and limits

The data fit two different stories: psychiatric transfer follows the complaint (patients needing a
psychiatric bed, wherever they present), while medical transfer follows the facility (sick patients
at EDs without the needed capability). NHAMCS has no bed-availability or service-line data, so
"bed shortage vs capability" is a hypothesis consistent with these patterns, not something tested.
Psychiatric counts are small (103 in validation), so subtype estimates are noisy.

**Recommendation:** report the two subtypes separately from now on. Treat psychiatric transfer as a
largely solved coding problem and medical transfer as the hard, facility-dependent target, which
is also the one relevant to inter-hospital transfer coordination.
