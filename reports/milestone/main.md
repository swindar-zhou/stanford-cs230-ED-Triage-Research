# Deep Learning for ED Triage Destination Prediction

**Swindar Zhou · swindar@stanford.edu**
**CS230 Project Milestone · Markdown mirror of `main.tex`**

## 1. Introduction

Most emergency department (ED) patients go home. A few need an ICU bed or a transfer to another hospital, and these are the patients who need the most coordination. Coordination works better when it starts early, but staff can respond to only a few alerts per shift. We therefore ask: at triage, if a model may flag only 5% of visits, how many future critical-care admissions and transfers does it catch?

The input is an adult ED visit at triage: demographics, first vital signs, triage level, reasons for visit, arrival details, chronic conditions, and characteristics of the hospital. The output is a probability for each destination. We rank visits by this probability and alert on the top 5%. The labels record where patients actually went, not where they should have gone.

Admission prediction at triage is well studied [1, 2, 3], so we do not claim a new architecture. Instead, we study the rare destinations through three questions.
**Q1:** Why does recall for rare destinations drop to zero, and does class weighting fix it?
**Q2:** Is "transfer" a single outcome?
**Q3:** How much of transfer depends on the hospital, and does that hold for hospitals the model has not seen? This milestone uses public NHAMCS data. We will use MIMIC-IV-ED [10, 11] in the next phase; access approval is pending.

## 2. Dataset

We use the CDC NHAMCS ED public-use files [4]. The 2020 file is the training set (11,066 adult visits after exclusions) and the 2021 file is the validation set (11,912). We evaluated the 2022 file once at the proposal stage, so we treat it as seen; no experiment here reads it.

Labels come from the disposition flags. We exclude visits under age 18, deaths, patients who left before care ended, nursing-home or unknown destinations, and visits with conflicting flags. NHAMCS records transfer to a psychiatric hospital separately from transfer to any other hospital, which we call *medical transfer*. Because these two behave differently (Q2), we use five classes:

| Year | Discharge | Critical care | Other inpatient | Psychiatric transfer | Medical transfer |
|---|---:|---:|---:|---:|---:|
| 2020 (train) | 9,066 | 320 | 1,302 | 142 | 236 |
| 2021 (validation) | 9,918 | 277 | 1,347 | 103 | 267 |

*Table 1. Adult visits per destination (unweighted).*

Features come in five groups. *Base*: age, sex, six first vital signs, triage level, and first reason code. *Arrival*: ambulance, transferred in, residence, ED visit in the last 72 hours, pain score, and arrival time. *Reasons*: reason codes 1–5. *History*: 23 chronic conditions. *Hospital*: 13 facility-survey items, such as metro status, EM residency, and boarding. We exclude diagnoses, tests, treatments, wait time, visit length, payer, and race; a unit test checks this. All preprocessing is fit on 2020. Triage level is missing for a third of visits. Results are unweighted sample estimates unless noted, and visits within a hospital are not independent.

## 3. Approach

**Baselines.** The baseline is logistic regression (LR) on the base features. We also train XGBoost [5] and multilayer perceptrons (MLPs) with two hidden layers of 64 and 32 units (ReLU, dropout 0.15). MLPs use Adam (learning rate 10⁻³, batch 256) and stop early on validation loss (patience 10).

**Reason-code embedding.** Our main network learns an embedding for each reason-for-visit code. The codes form a hierarchy: 10501 (chest pain) falls under 1050, 10, and 1. We represent a code as the sum of one embedding per level, e(c) = E₁[c₁] + E₂[c₁₋₂] + E₃[c₁₋₄] + E₄[c₁₋₅], so a rare code still inherits the embedding of its broader group. The first reason and the mean of reasons 2–5 are concatenated with the other features.

**Losses and output.** We compare cross-entropy (CE), class-weighted CE with w_k ∝ (N / K n_k)^α, and focal loss [6] with γ = 2. We also test a two-step output, P(k) = P(leaves ED) · P(k | leaves ED).

**Evaluation.** Argmax hides how well a model ranks rare classes. Our main metric is therefore recall and positive predictive value (PPV) when the top 5% of visits receive an alert (596 of 11,912). We also report AUROC, AUPRC, five seeds, bootstrap confidence intervals (CIs), calibration (ECE, temperature scaling [7]), and decision curves [8]. To test new hospitals, we split cross-validation folds by hospital and resample whole hospitals in the bootstrap. The 5% budget is an experimental choice; clinicians would need to set the real one.

![Figure 1](../figures/milestone_steps.png)

*Figure 1. Alert-budget pipeline. Red: the step where rare-class recall collapses under argmax. Green: the ranking and budget evaluation used instead. Numbers are from validation 2021.*

## 4. Partial results

Table 2 compares the main models, and Figure 2 summarizes the three findings. We answer Q1–Q3 in order and then report the neural network results.

| Model (five classes, train 2020, validate 2021) | Critical AUROC | Critical AUPRC | Critical recall@5% | Medical-transfer AUROC | Medical-transfer AUPRC | Medical-transfer recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| LR, base (baseline) | 0.828 | 0.128 | 32.1% | 0.726 | 0.054 | 15.7% |
| LR, patient+hospital | 0.846 | 0.139 | 33.6% | 0.771 | 0.093 | 27.3% |
| XGBoost, patient | 0.869 | 0.163 | 39.8% | 0.756 | 0.061 | 19.7% |
| XGBoost, patient+hospital | **0.874** | **0.179** | **41.0%** | **0.792** | **0.132** | **31.8%** |
| 95% CI, hospitals resampled |  |  | [33.6, 48.6] |  |  | [23.5, 40.0] |

*Table 2. Held-out validation (2021). Patient features are the base, arrival, reasons, and history groups. Critical care is 2.3% of visits and medical transfer 2.2%; random alerts would catch 5% of either.*

![Figure 2](../figures/milestone_summary.png)

*Figure 2. Validation 2021. (a) Q1: the unweighted MLP never predicts transfer under argmax, yet it ranks transfers well above chance; full class weighting ranks them worse. (b) Q3: hospital features help medical transfer on unseen hospitals, but not critical care. (c) Q2: most transfers caught by models trained on the merged label are psychiatric.*

**Q1: Zero recall comes from argmax, and class weighting does not fix it.** We first assumed the MLP had not learned the rare classes, because it predicted none of them. This was wrong. Its critical-care AUROC was 0.839 [0.818, 0.858], similar to LR and XGBoost, and at a 5% budget it caught 30% of critical-care visits. Argmax never picks these classes because their probabilities rarely exceed the probability of discharge. Class weighting raises recall only by raising more alerts. At the same number of alerts, full weighting caught fewer transfers than the unweighted model: 6.3 points fewer for LR [2.8, 10.5] and 9.4 for the MLP [4.7, 14.3]. Weighting also distorts probabilities in a way that temperature scaling cannot repair (Table 3).

| Loss (hierarchical-embedding MLP, 5 seeds) | Transfer recall@5% | Transfer ECE | Admission ECE after temperature scaling |
|---|---:|---:|---:|
| Cross-entropy | 25.6% | 0.003 | 0.015 |
| Class-weighted CE (α = 0.5) | 24.2% | 0.056 | 0.090 |
| Focal loss (γ = 2) | 20.8% | 0.032 | 0.058 |

*Table 3. Reweighted losses did not improve recall at a fixed budget and hurt calibration (validation 2021, four-class label).*

**Q2: Transfer is two outcomes.** Psychiatric transfers make up 28–38% of transfers. These patients are young (median age 37), and 92% come in for a mental-health reason, so a patient-only model finds them easily (AUROC 0.95). Medical transfers look like critical-care patients instead (median age 64; 13% with oxygen saturation below 92%). Merging the two hid this difference. The base LR caught 57% of psychiatric transfers but only 8% of medical transfers (Fig. 2c), so most of its apparent transfer skill came from the easier group.

**Q3: The hospital matters for medical transfer.** Medical transfers concentrate in non-metro EDs, which transferred 6.5–6.7% of visits for medical reasons, compared with 1.5–1.6% at metro EDs, in both years. Adding 13 hospital items raised medical-transfer recall at 5% from 19.7% to 31.8% (Table 2). Part of that gain holds for hospitals the model has not seen: with folds split by hospital, AUPRC still rose from 0.054 to 0.114 (Fig. 2b). For critical care, the same items made unseen-hospital performance worse (0.184 to 0.165), so their earlier gain came from memorizing individual hospitals. Resampling hospitals also widens confidence intervals by 1.4–1.7 times.

![Figure 3](../figures/milestone_sankey.png)

*Figure 3. A 5% medical-transfer budget in practice (XGBoost, patient+hospital, seed 230, validation 2021). Visits flow from triage level to alert to actual destination. 88 of 596 alerts are medical transfers (PPV 15%, recall 33%), so about 1 in 7 alerts is correct.*

**Neural networks: reason codes help, but XGBoost still leads.** Removing reason codes lowered transfer recall by 5.3 points [2.6, 8.3], and the hierarchical embedding beat a flat embedding by 2.9 points [0.9, 4.8]. However, the embedding MLP only matched a one-hot MLP and trailed XGBoost by 7.4 points [4.1, 10.6] on transfer. It began to overfit after 5–7 epochs, with only 378 training transfers. The two-step output had no effect. Our proposal defined success as beating gradient boosting or explaining why we do not; so far, the explanation is limited data and coded inputs.

**Next steps and limits.** We will report psychiatric and medical transfer separately, treat critical care and medical transfer as the main targets, and split validation by hospital throughout. The final test follows a protocol committed to our repository before any test data are read: NHAMCS 2023 when CDC releases it, the unseen 2019 file, and 2022 only as a sensitivity check. On MIMIC-IV-ED, we will test whether free-text chief complaints with a pretrained clinical text encoder [12], and predictions at +1h and +2h, catch more medical transfers at the same budget. The labels are proxies, NHAMCS has no bed or specialty data, and the years overlap the pandemic. Survey weighting lowers critical-care recall at 5% from 41.0% to 34.5%, so these sample results overstate national performance. All results above are validation results.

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
10. Johnson A, Bulgarelli L, Pollard T, Celi LA, Mark R, Horng S. MIMIC-IV-ED (version 2.2). PhysioNet, 2023. https://doi.org/10.13026/5ntk-km72
11. Johnson AEW, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data* 10:1, 2023.
12. Alsentzer E, et al. Publicly available clinical BERT embeddings. *Proceedings of the 2nd Clinical NLP Workshop*, 72–78, 2019.
