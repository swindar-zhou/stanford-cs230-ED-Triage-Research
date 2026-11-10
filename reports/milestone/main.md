# Deep Learning for ED Triage Destination Prediction: Flagging Critical Care and Inter-Hospital Transfer Under an Alert Budget

**Swindar Zhou · swindar@stanford.edu**
**CS230 Project Milestone · Markdown mirror of `main.tex`**

## 1. Introduction

Patients who will need critical care or an inter-hospital transfer benefit when coordination starts early, but clinicians can act on only a limited number of alerts. Our question is therefore: *at triage, under a fixed alert budget, can a model flag the visits that will end in critical-care admission or transfer?* Input: an adult ED visit's demographics, initial vitals, triage level, coded reasons for visit, arrival details, chronic conditions and hospital characteristics. Output: a probability over destinations, ranked to alert on the top *b%* of visits. We predict observed disposition, not the clinically optimal destination. ED admission prediction is well studied [1–3]; we claim no new architecture. Our contribution is an empirical analysis of rare destinations: why minority recall collapses, what class weighting really does, and how much of "transfer" reflects the patient versus the hospital.

**Change from proposal.** MIMIC-IV-ED access is still pending, so we use public NHAMCS data. Free-text and longitudinal models are deferred to MIMIC (Section 4).

## 2. Dataset

We use CDC NHAMCS ED public-use files [4]: 2020 for training (11,066 adult visits after predefined exclusions) and 2021 for validation (11,912). The 2022 file was evaluated once at the proposal stage and is now treated as *viewed*; no experiment below reads it. Destinations come from explicit disposition flags (exclusions: age < 18, death, left before completion, nursing-home or unknown destination, conflicting flags). Our experiments showed that "hospital transfer" mixes two NHAMCS flags, so we now use five classes:

| Year | Discharge | Critical care | Other inpatient | Psychiatric transfer | Medical transfer |
|---|---:|---:|---:|---:|---:|
| 2020 (train) | 9,066 | 320 | 1,302 | 142 | 236 |
| 2021 (validation) | 9,918 | 277 | 1,347 | 103 | 267 |

Features are grouped as *base* (age, sex, six initial vitals, triage level, first reason code), *arrival* (ambulance, transferred in, residence, ED visit within 72 h, pain, arrival time), *reasons* (reason codes 1–5), *history* (23 chronic conditions) and *hospital* (13 facility-survey items, e.g. metro status, EM residency, boarding). Diagnoses, tests, treatments, wait and visit length, payer and race are excluded by design; a unit test enforces this. All preprocessing is fit on 2020. Triage level is missing for 33% of visits. Metrics are unweighted sample estimates unless stated; hospitals and visits are not independent across or within years.

## 3. Approach

**Baselines and models.** The frozen baseline is logistic regression (LR) on base features. We compare LR, XGBoost [5] and MLPs (64–32 ReLU, dropout 0.15, Adam, lr 1e-3, batch 256, early stopping on validation NLL with patience 10). Our main network embeds reason-for-visit codes hierarchically: code *c* (e.g. 10501, chest pain) is represented as e(c) = E1[c₁] + E2[c₁₋₂] + E3[c₁₋₄] + E4[c₁₋₅], so rare codes fall back to their prefixes; slot 1 and the mean of slots 2–5 are concatenated with dense features. We also test a factorised head P(k) = P(leaves ED) · P(k | leaves ED), and three losses: cross-entropy (CE), class-weighted CE (w_k ∝ (N / K n_k)^α) and focal loss [6] (γ = 2).

**Evaluation.** Argmax decisions hide ranking quality for rare classes, so the primary metric is *recall and PPV at a 5% alert budget* (top 596 of 11,912 visits by P(class)), with AUROC/AUPRC, 5 seeds, paired bootstrap CIs, ECE, temperature scaling [7] and decision curves [8]. To test generalisation we add 5-fold cross-validation grouped by hospital, hospital-cluster bootstrap and survey-weighted (PATWT) metrics. Budgets are experimental, not clinically validated.

![Alert-budget pipeline](../figures/milestone_steps.png)

*Figure 1. Alert-budget pipeline. Red marks where minority recall collapses under argmax; green marks the ranking-plus-budget evaluation used throughout. Numbers are from validation 2021.*

## 4. Partial results

![Milestone summary](../figures/milestone_summary.png)

*Figure 2. Validation 2021. (a) The unweighted MLP never predicts transfer under argmax yet ranks transfers far above chance; full class weighting ranks worse. (b) Hospital features help medical transfer on unseen hospitals but not critical care. (c) Most transfers found by the merged-label models are psychiatric.*

| Model (five-class, 2020 → 2021) | Critical AUROC | Critical AUPRC | Critical recall@5% | Medical AUROC | Medical AUPRC | Medical recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| LR, base (baseline) | 0.828 | 0.128 | 32.1% | 0.726 | 0.054 | 15.7% |
| LR, patient+hospital | 0.846 | 0.139 | 33.6% | 0.771 | 0.093 | 27.3% |
| XGBoost, patient | 0.869 | 0.163 | 39.8% | 0.756 | 0.061 | 19.7% |
| **XGBoost, patient+hospital** | **0.874** | **0.179** | **41.0%** [33.6, 48.6] | **0.792** | **0.132** | **31.8%** [23.5, 40.0] |

*Table 2. Held-out validation (2021); brackets are 95% hospital-cluster bootstrap CIs. Prevalence: critical care 2.3%, medical transfer 2.2%; random alerts would catch 5%.*

| | |
|---|---|
| ![Patient flow](../figures/milestone_sankey.png) | ![Per 1,000 visits](../figures/milestone_per_1000.png) |

*Figure 3. What a 5% medical-transfer budget means (XGBoost patient+hospital, seed 230, validation 2021). Left: triage level → alert → destination; 88 of 596 alerts are medical transfers (PPV 15%, recall 33%). Right: the same per 1,000 visits; about 1 in 7 alerts is a real medical transfer.*

**Assumption 1 failed: the MLP's 0% minority recall was not a learning failure.** The unweighted MLP raised no critical-care or transfer alerts under argmax in all 5 seeds, yet its critical-care AUROC was 0.839 [0.818, 0.858], as high as LR (0.828) and XGBoost (0.838). At a 5% budget it flags 30% of critical-care visits (PPV 14%). The problem was the decision rule.

**Class weighting does not beat lowering the threshold.** Comparing each weighted model at its argmax with its unweighted twin given the same number of alerts, full weighting lowered transfer recall by 6.3 [2.8, 10.5] points (LR) and 9.4 [4.7, 14.3] points (MLP), and cut MLP transfer AUROC from 0.736 to 0.629. Focal loss lowered transfer recall by 4.8 points [1.5, 7.7]. Both inflate ECE (transfer: 0.003 → 0.056 for weighted CE), and temperature scaling cannot undo class weighting (admission ECE 0.405 → 0.384), because weighting shifts class priors rather than confidence.

**Assumption 2 failed: "transfer" is two problems.** Psychiatric transfers (28–38% of transfers) are young patients (median age 37) with mental-health complaints (92%); a patient-only model separates them well (AUROC 0.95), and the base LR's apparent transfer skill came almost entirely from them (57% caught vs 8% of medical transfers, Fig. 2c). Medical transfers resemble critical-care patients (median age 64, 13% with SpO₂ < 92%) but cluster in non-metro EDs, which transfer 6.5–6.7% of visits for medical reasons versus 1.5–1.6% at metro EDs in both years.

**Hospital features: real for medical transfer, memorised for critical care.** Adding facility items raised medical-transfer recall at 5% from 19.7% to 31.8% (Table 2). With hospital-grouped folds, about half to two-thirds of that gain survived (AUPRC 0.054 → 0.114 on unseen 2021 hospitals), whereas for critical care hospital features made unseen-hospital performance *worse* (0.184 → 0.165): a gain we initially saw under the random split was memorisation of individual hospitals. Hospital-cluster CIs are 1.4–1.7× wider than visit-bootstrap CIs.

**Neural results.** Reason codes matter: removing them lowered transfer recall by 5.3 points [2.6, 8.3], and the hierarchical embedding beat a flat one by 2.9 points [0.9, 4.8]. However, the embedding MLP matched a one-hot MLP and trailed XGBoost by 7.4 points [4.1, 10.6] on transfer; it overfits after 5–7 epochs with 378 training transfers. The factorised head changed nothing. Survey weighting changed AUROC by ≤ 0.02 but lowered critical-care recall at 5% from 41.0% to 34.5%, so sample performance overstates national performance.

**Remaining work.** (1) Report psychiatric and medical transfer separately, with medical transfer and critical care as primary targets. (2) Use hospital-grouped validation and cluster CIs throughout. (3) Final, one-time test under a protocol locked in the repository before any test data are read: NHAMCS 2023 when released, and the never-viewed 2019 file; 2022 only as a sensitivity analysis. (4) On MIMIC-IV-ED, test whether free-text chief complaints with a pretrained encoder, and predictions at +1 h / +2 h, improve medical-transfer recall at a fixed budget. Limitations: proxy labels, no bed or service-line data, pandemic-era years, and selection-set (validation) estimates. Following TRIPOD+AI [9], code and configs are public in our repository.

## References

1. Hong WS, Haimovich AD, Taylor RA. Predicting hospital admission at emergency department triage using machine learning. *PLOS ONE* 13(7):e0201016, 2018.
2. Raita Y, et al. Emergency department triage prediction of clinical outcomes using machine learning models. *Critical Care* 23:64, 2019.
3. Xie F, et al. Benchmarking emergency department prediction models with machine learning and public electronic health records. *Scientific Data* 9:658, 2022.
4. National Center for Health Statistics. NHAMCS Emergency Department Public Use Data and Documentation, 2020–2022. CDC.
5. Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. *KDD*, 2016.
6. Lin TY, et al. Focal Loss for Dense Object Detection. *ICCV*, 2017.
7. Guo C, et al. On Calibration of Modern Neural Networks. *ICML*, 2017.
8. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making* 26(6):565–574, 2006.
9. Collins GS, et al. TRIPOD+AI statement. *BMJ* 385:e078378, 2024.
