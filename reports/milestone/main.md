# Deep Learning for ED Triage Destination Prediction

**Swindar Zhou · swindar@stanford.edu**
**CS230 Project Milestone · Markdown mirror of `main.tex`**

## 1. Introduction

ICU admissions and transfers to another hospital are rare, but they are the ED destinations that need the most coordination. Starting that coordination early helps, and staff can only act on a few alerts per shift. So we ask a narrower question than in the proposal: at triage, if the model may flag only 5% of visits, how many future critical-care admissions and transfers does it catch? The input is an adult ED visit's demographics, first vitals, triage level, reasons for visit, arrival details, chronic conditions, and hospital characteristics. The output is a probability for each destination. We rank visits by that probability and alert on the top 5%. We predict where patients actually went, not where they should have gone.

Admission prediction at triage is well studied [1, 2, 3], so we do not claim a new architecture. Our contribution is an analysis of the rare destinations: why their recall drops to zero, what class weighting actually changes, and how much of transfer depends on the patient versus the hospital.

**Change from proposal.** We still do not have MIMIC-IV-ED access, so this milestone uses public NHAMCS data. The text encoder and the +1h/+2h models wait for MIMIC (Section 4).

## 2. Dataset

We use the CDC NHAMCS ED public-use files [4]. 2020 is the training set (11,066 adult visits after exclusions) and 2021 is the validation set (11,912). We evaluated 2022 once at the proposal stage, so we treat it as seen and no experiment here reads it. Labels come from the disposition flags. We exclude visits under age 18, deaths, patients who left before care ended, nursing-home or unknown destinations, and visits with conflicting flags. NHAMCS records transfer to a psychiatric hospital and transfer to any other hospital as separate flags. We first merged them, then found they behave very differently (Section 4), so we now use five classes:

| Year | Discharge | Critical care | Other inpatient | Psychiatric transfer | Medical transfer |
|---|---:|---:|---:|---:|---:|
| 2020 (train) | 9,066 | 320 | 1,302 | 142 | 236 |
| 2021 (validation) | 9,918 | 277 | 1,347 | 103 | 267 |

*Table 1. Adult visits per destination (unweighted).*

Features come in five groups. Base: age, sex, six first vitals, triage level, first reason code. Arrival: ambulance, transferred in, residence, ED visit in the last 72 hours, pain score, arrival time. Reasons: reason codes 1–5. History: 23 chronic conditions. Hospital: 13 items from the facility survey, such as metro status, EM residency, and boarding. We leave out diagnoses, tests, treatments, wait time, visit length, payer, and race, and a unit test checks this. All preprocessing is fit on 2020. Triage level is missing for a third of visits. Results are unweighted sample estimates unless noted, and visits from the same hospital are not independent.

## 3. Approach

**Models.** The baseline is logistic regression (LR) on the base features. We compare LR, XGBoost [5], and MLPs with two hidden layers (64 and 32 units, ReLU, dropout 0.15), trained with Adam (learning rate 10⁻³, batch 256) and early stopping on validation loss (patience 10). Our main network learns embeddings for the reason-for-visit codes. These codes are hierarchical: 10501 (chest pain) sits under 1050, 10, and 1. We represent a code as the sum of four embeddings, e(c) = E₁[c₁] + E₂[c₁₋₂] + E₃[c₁₋₄] + E₄[c₁₋₅], so a rare code still gets the embedding of its broader group. The first reason and the mean of reasons 2–5 are joined with the other features. We also try a two-step output, P(k) = P(leaves ED) · P(k | leaves ED), and three losses: cross-entropy (CE), class-weighted CE with w_k ∝ (N / K n_k)^α, and focal loss [6] with γ = 2.

**Evaluation.** Argmax hides how well a model ranks rare classes, so our main metric is recall and PPV when the top 5% of visits get an alert (596 of 11,912). We also report AUROC, AUPRC, five seeds, bootstrap confidence intervals, calibration (ECE, temperature scaling [7]), and decision curves [8]. To check that results carry over to new hospitals, we run 5-fold cross-validation with folds split by hospital, resample whole hospitals in the bootstrap, and repeat key metrics with the NHAMCS survey weights. The 5% budget is our choice for experiments; clinicians would need to set the real one.

![Figure 1](../figures/milestone_steps.png)

*Figure 1. Alert-budget pipeline. Red marks where rare-class recall collapses under argmax. Green marks the ranking and budget evaluation we use instead. Numbers are from the 2021 validation set.*

## 4. Partial results

![Figure 2](../figures/milestone_summary.png)

*Figure 2. Validation 2021. (a) The unweighted MLP never predicts transfer under argmax, but it ranks transfers well above chance. Full class weighting ranks them worse. (b) Hospital features help medical transfer on hospitals the model has not seen, but not critical care. (c) Most transfers that the merged-label models catch are psychiatric.*

| Model (five classes, train 2020, validate 2021) | Critical AUROC | Critical AUPRC | Critical recall@5% | Medical-transfer AUROC | Medical-transfer AUPRC | Medical-transfer recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| LR, base (baseline) | 0.828 | 0.128 | 32.1% | 0.726 | 0.054 | 15.7% |
| LR, patient+hospital | 0.846 | 0.139 | 33.6% | 0.771 | 0.093 | 27.3% |
| XGBoost, patient | 0.869 | 0.163 | 39.8% | 0.756 | 0.061 | 19.7% |
| XGBoost, patient+hospital | **0.874** | **0.179** | **41.0%** | **0.792** | **0.132** | **31.8%** |
| 95% CI, hospitals resampled |  |  | [33.6, 48.6] |  |  | [23.5, 40.0] |

*Table 2. Held-out validation (2021). Critical care is 2.3% of visits and medical transfer 2.2%. Random alerts would catch 5%.*

| | |
|---|---|
| ![Figure 3](../figures/milestone_sankey.png) | ![Figure 3](../figures/milestone_per_1000.png) |

*Figure 3. What a 5% medical-transfer budget looks like (XGBoost, patient+hospital, seed 230, validation 2021). Left: triage level, alert, and actual destination. 88 of 596 alerts are medical transfers (PPV 15%, recall 33%). Right: the same per 1,000 visits. About 1 in 7 alerts is right.*

**The zero recall came from argmax.** In our first baseline, the MLP predicted no critical-care or transfer cases. We assumed it had not learned these classes. That was wrong. Across five seeds it still raised no argmax alerts, but its critical-care AUROC was 0.839 [0.818, 0.858], as high as LR (0.828) and XGBoost (0.838). With a 5% budget it catches 30% of critical-care visits at a PPV of 14%. The rare classes rarely beat discharge in probability, so argmax never picks them.

**Class weighting does not help at a fixed workload.** We compared each weighted model with its unweighted version given the same number of alerts. Full weighting lowered transfer recall by 6.3 points [2.8, 10.5] for LR and 9.4 points [4.7, 14.3] for the MLP, and dropped MLP transfer AUROC from 0.736 to 0.629. Focal loss lowered transfer recall by 4.8 points [1.5, 7.7]. Both losses also hurt calibration (transfer ECE 0.003 to 0.056 with weighting). Temperature scaling did not fix the weighted model (admission ECE 0.405 to 0.384), because weighting changes the class priors, not just the confidence.

**Transfer is two different problems.** Psychiatric transfers are 28–38% of all transfers. These patients are young (median age 37) and 92% come in for a mental-health reason. A patient-only model finds them easily (AUROC 0.95). Most of the base LR's transfer recall came from this group: it caught 57% of psychiatric transfers but only 8% of medical ones (Fig. 2c). Medical transfer patients look like critical-care patients (median age 64, 13% with oxygen saturation below 92%), but they are concentrated in non-metro EDs. Non-metro EDs transferred 6.5–6.7% of visits for medical reasons, compared with 1.5–1.6% at metro EDs, in both years.

**Hospital features help medical transfer, but partly by memorizing hospitals.** Adding the 13 hospital items raised medical-transfer recall at 5% from 19.7% to 31.8% (Table 2). When the folds were split by hospital, about half to two-thirds of that gain remained (AUPRC 0.054 to 0.114 on unseen 2021 hospitals). For critical care, hospital features made results on unseen hospitals worse (0.184 to 0.165), so the small gain we saw on random folds came from memorizing individual hospitals. Resampling hospitals makes the confidence intervals 1.4–1.7 times wider than resampling visits.

**Neural network results.** Reason codes matter. Removing them lowered transfer recall by 5.3 points [2.6, 8.3], and the hierarchical embedding beat a flat embedding by 2.9 points [0.9, 4.8]. Still, the embedding MLP only matched a one-hot MLP and trailed XGBoost by 7.4 points [4.1, 10.6] on transfer. It overfits after 5–7 epochs, with only 378 transfers in training. The two-step output changed nothing. Our proposal said success means beating gradient boosting or explaining why we do not. For now the explanation is data size and coded inputs. Survey weights changed AUROC by at most 0.02 but lowered critical-care recall at 5% from 41.0% to 34.5%, so our sample results overstate national performance.

**Next steps.** We will report psychiatric and medical transfer separately, with critical care and medical transfer as the main targets, and use hospital-split validation throughout. The final test follows a protocol saved in our repository before any test data are read: NHAMCS 2023 when CDC releases it, and the unseen 2019 file, with 2022 only as a sensitivity check. Once MIMIC-IV-ED access comes through, we will test whether free-text chief complaints with a pretrained encoder, and predictions at +1h and +2h, catch more medical transfers at the same budget. Limits: labels are proxies, NHAMCS has no bed or specialty data, the years overlap the pandemic, and all numbers above are validation results.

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
