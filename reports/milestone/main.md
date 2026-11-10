# Deep Learning for ED Triage Destination Prediction from EHR Data

**Swindar Zhou · swindar@stanford.edu**
**CS230 Project Milestone · Reviewed Markdown draft**

## 1. Introduction and research question

Predicting an emergency department (ED) patient's subsequent disposition may support resource planning. Our input is an adult visit's demographic information, initial vital signs, triage urgency, and coded presenting reason. The output is a probability distribution over community discharge, critical-care admission, other inpatient admission, and hospital transfer. We predict observed historical disposition, not the clinically optimal destination.

Prior work already establishes machine learning for ED admission prediction. Hong et al. [1] studied triage/history features using gradient boosting and neural networks. Raita et al. [2] used NHAMCS to predict critical care and hospitalization, combining direct admission and transfer in the hospitalization endpoint. Consequently, neither a neural network nor adding vital signs constitutes our novelty claim. Our empirical extension separates hospital transfer from local admission and evaluates class-specific performance on a later survey year. This is not a claim of the first destination-prediction method.

We test whether richer initial-assessment features improve over urgency alone, and whether nonlinear models improve over full-feature logistic regression. Separating rare destinations may expose failures obscured by overall accuracy. Clinical features could contain complementary signal, but transfer also depends on unobserved hospital capacity and referral processes; this is a motivation, not a causal conclusion from our experiments.

**Change from proposal.** While access to the proposed MIMIC-IV-ED/MIMIC-IV data remains pending, this milestone uses public NHAMCS data and a tabular multilayer perceptron (MLP). Text encoders and longitudinal prediction at one and two hours have not been evaluated. The ED disposition question is retained with narrower inputs and proxy outcome categories.

## 2. Dataset and preprocessing

We downloaded CDC's 2020-2022 NHAMCS ED public-use Stata files [3], recorded archive SHA-256 hashes, and applied common cohort rules. The resulting sample includes 34,142 adult visits. Data are public-use under CDC's applicable use/confidentiality conditions; no patient-level files are committed to the repository.

| Split | Year | Raw visits | Included | Community discharge | Critical care | Other inpatient | Hospital transfer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Training | 2020 | 14,860 | 11,066 | 9,066 | 320 | 1,302 | 378 |
| Validation | 2021 | 16,207 | 11,912 | 9,918 | 277 | 1,347 | 370 |
| Test | 2022 | 16,025 | 11,164 | 9,253 | 329 | 1,318 | 264 |

Adults aged at least 18 are eligible. Exclusions include death, incomplete care, nursing-home destinations, unknown/other dispositions, conflicting explicit destinations, and admissions with unknown unit. Community discharge requires a positive discharge/follow-up flag without a competing explicit destination. Critical care uses `ADMIT=1`; other inpatient uses `ADMIT=2-6`, including stepdown and procedural units. Transfer includes psychiatric and non-psychiatric hospitals. These proxies are not exact home/general-ward/ICU labels.

Ten inputs are used: age, sex, initial temperature, pulse, respiratory rate, systolic/diastolic pressure, oxygen saturation, urgency, and first reason-for-visit code. Special missing codes and out-of-range numeric values are converted to missing values. Training medians, numeric missingness indicators, standardization, and categorical one-hot encoding yield 476 full-model dimensions. Unknown categories are handled without fitting on validation/test data. Urgency is not assumed to be standardized ESI; reason codes are retrospective proxies, not original chief-complaint text. Urgency is missing/nonstandard in 33.7%, 32.8%, and 34.1% of included visits across the three years, which limits the urgency-only baseline.

Outcome fields, discharge diagnoses, later vitals, treatments, length of stay, year, and identifiers are excluded from predictors. Training uses 2020, validation 2021, and test 2022. This is temporal evaluation, not external-hospital validation. Public annual identifiers cannot verify patient independence across years, and hospitals may recur. Metrics are unweighted sample performance, not nationally representative estimates.

## 3. Methods

Comparators are majority prediction, urgency-only logistic regression (LR), full-feature LR, and XGBoost [4]. The proposed MLP has hidden layers of 64 and 32 ReLU units, dropout 0.15, and four softmax outputs. It minimizes ordinary multiclass cross-entropy using Adam, learning rate 0.001, batch size 256, and at most 80 epochs. Validation loss controls early stopping with patience 10; selected epochs are 9 for the full MLP, 5 without vitals, and 18 without the reason code. LR uses L2 regularization with `C=1`; XGBoost uses 250 depth-3 trees, learning rate 0.05, and row/column subsampling 0.8.

All models share the cohort and temporal split. Seed 230 is fixed. No class weighting, test-driven threshold tuning, or post-review retraining was performed. Two prespecified ablations remove vitals or the reason code. Primary evaluation uses macro-F1 from argmax predictions; secondary measures include macro one-vs-rest AUROC and class-specific average precision (AP). AP is not trapezoidal PR area. We also save log loss, multiclass Brier score, and top-label calibration error.

## 4. Partial results and error analysis

| Model | Validation macro-F1 | Test macro-F1 | Test macro-AUROC | Test transfer AP | Test transfer recall |
| --- | --- | --- | --- | --- | --- |
| Majority | 0.2272 | 0.2266 | 0.5000 | 0.0236 | 0.00% |
| Urgency-only LR | 0.2272 | 0.2266 | 0.6803 | 0.0419 | 0.00% |
| Full-feature LR | **0.3083** | **0.3239** | 0.7892 | 0.1123 | 1.14% |
| XGBoost | 0.2933 | 0.3037 | 0.7845 | 0.1128 | 1.52% |
| MLP | 0.2855 | 0.2886 | **0.7935** | 0.0934 | 0.00% |
| MLP without vitals | 0.2420 | 0.2419 | 0.7804 | 0.0711 | 0.00% |
| MLP without reason code | 0.2701 | 0.2708 | 0.7569 | 0.0518 | 0.00% |

**The neural model does not outperform the strongest baseline on the primary metric.** Full-feature LR has the highest observed macro-F1 in both validation and test. MLP test macro-F1 is 0.0353 below LR and 0.0151 below XGBoost. MLP has slightly higher test macro-AUROC, illustrating that ranking performance and argmax classification are distinct. Its 83.32% accuracy is only 0.44 percentage points above the 82.88% majority baseline.

**MLP test confusion matrix.** Rows are observed outcomes; columns are predicted outcomes. Entries are visit counts.

| Observed / predicted | Community discharge | Critical care | Other inpatient | Transfer | Total |
| --- | --- | --- | --- | --- | --- |
| Community discharge | 9,082 | 0 | 171 | 0 | 9,253 |
| Critical care | 243 | 0 | 86 | 0 | 329 |
| Other inpatient | 1,098 | 0 | 220 | 0 | 1,318 |
| Hospital transfer | 245 | 0 | 19 | 0 | 264 |

**The full MLP predicts no critical-care or transfer labels.** It assigns 92.8% of observed transfers to discharge and the remainder to other inpatient admission. Both critical-care and transfer recall are zero. Full LR correctly identifies 27/329 critical-care visits and 3/264 transfers; XGBoost identifies 20/329 and 4/264, respectively. Thus even the best baseline has poor minority recall. Transfer AP of 0.0934 exceeds its 0.0236 prevalence reference, but this ranking signal does not translate into useful recall under the current decision rule. Class imbalance and the unweighted objective are plausible contributors, not established causal explanations.

Removing vitals reduces MLP macro-F1 by 0.0436 on validation and 0.0467 on test; removing the reason code reduces it by 0.0154 and 0.0178. These single-seed comparisons are consistent with complementary predictive information, but do not establish statistical significance or causal feature importance. MLP test top-label ECE is 0.0130; this majority-dominated aggregate does not establish good class-specific calibration for rare outcomes.

![MLP test confusion counts and training/validation loss](../../results/figures/milestone.png)

**Verification.** All 14 saved confusion matrices were checked against sample counts, accuracy, macro-F1, and per-class precision/recall/F1. Cohort accounting, split hashes, and download hashes agree. Probability-based metrics remain those produced by the original run: per-visit probabilities were not retained, so they cannot be independently reconstructed from aggregate matrices. Five pipeline tests passed. The execution used Python 3.13.5; dependency versions and training provenance are saved. A SciPy `iprint` option warning did not interrupt the user-reported execution; convergence diagnostics were not retained for independent confirmation.

## 4.1 Exploratory class-weighting follow-up (2021 validation only)

After reviewing the baseline, we tested training-frequency class weights with exponents 0.5 and 1.0 for LR and MLP. All weights and preprocessing use 2020 only; 2021 selects checkpoints and the candidate. We selected the highest validation macro-F1 among candidates with positive recall for both minority destinations. The same validation set was used for selection and reporting, so these scores are not independent test evidence. The 2022 test set was not read or evaluated in this follow-up. Original baseline files are preserved unchanged.

| Model | Macro-F1 | Critical recall | Critical precision | Transfer recall | Transfer precision | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| full_logistic | 0.3083 | 5.8% | 23.9% | 0.0% | 0.0% | 83.5% |
| mlp | 0.2855 | 0.0% | 0.0% | 0.0% | 0.0% | 83.6% |
| logistic_weighted_0.5 | 0.3853 | 23.1% | 14.5% | 14.9% | 15.5% | 77.9% |
| logistic_weighted_1.0 | 0.3249 | 48.0% | 8.6% | 33.2% | 8.1% | 59.0% |
| mlp_weighted_0.5 | 0.3474 | 10.5% | 19.1% | 0.0% | 0.0% | 80.1% |
| mlp_weighted_1.0 | 0.3345 | 51.6% | 11.5% | 22.7% | 6.6% | 63.4% |

Square-root-weighted LR is selected: critical recall increases from 5.8% to 23.1% and transfer recall from 0% to 14.9%, but there are 377 critical-care false positives and 299 transfer false positives. Precision is 14.5% and 15.5%, respectively, and accuracy decreases to 77.9%. Fully weighted MLP achieves 51.6% critical recall and 22.7% transfer recall, but only 11.5% and 6.6% precision. Improved recall therefore comes with substantial false-alarm cost. Weighted LR log loss worsens from 0.5031 to 0.6358, consistent with a tradeoff in uncorrected probability quality. Class weighting is standard, not an architectural contribution. See the [full weighted comparison](../weighted_results.md).

These results show that zero baseline recall was partly addressable by changing the optimization/decision balance without adding patients; they do not prove adequate sample size or isolate a causal explanation. Survey selection, excluded records, retrospective labels, missingness, and unmeasured hospital capacity remain limitations. Class weighting does not substitute for survey weights or remove those biases.

## 5. Limitations and remaining work

This is a single-seed retrospective study with conservative selection exclusions, substantial urgency missingness, proxy outcome definitions, and no confidence intervals. Pandemic-era differences, survey clustering, recurrent hospitals, and unverifiable cross-year patient overlap limit generalization. Coded presenting reasons may not reproduce real-time availability. Neither clinical benefit nor appropriate destination choice has been demonstrated.

Next, audit label sensitivity and missingness; extend the completed class-weighting comparison with validation-only threshold/calibration analysis; preserve both runs; and assess classwise calibration, multiple seeds, and hospital-cluster uncertainty. Since 2022 results have now been inspected, later work should disclose this and use a fresh evaluation design for confirmatory claims. Once authorized EHR access is available, implement patient-grouped cohorts and the planned text/time-series extensions. These are remaining tasks, not completed results.

## References

1. Hong WS, Haimovich AD, Taylor RA. Predicting hospital admission at emergency department triage using machine learning. *PLOS ONE*. 2018;13(7):e0201016. https://doi.org/10.1371/journal.pone.0201016
2. Raita Y, Goto T, Faridi MK, Brown DFM, Camargo CA, Hasegawa K. Emergency department triage prediction of clinical outcomes using machine learning models. *Critical Care*. 2019;23:64. https://doi.org/10.1186/s13054-019-2351-7
3. National Center for Health Statistics. NHAMCS emergency department public-use files and documentation, 2020-2022. Centers for Disease Control and Prevention. https://www.cdc.gov/nchs/nhamcs/documentation/index.html
4. Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. *KDD*. 2016:785-794. https://doi.org/10.1145/2939672.2939785

---

Provenance: experiments executed from commit `310758f69c3abe62cc5ac1091846baf5d4836e8f`. Review did not retrain models. [Complete metrics and all matrices](../complete_results_review.md) · [Machine-readable review checks](../../results/review_checks.json).

This Markdown version is an editable milestone draft. Markdown has no fixed pagination; compliance with the three-page body limit must be checked after typesetting for course submission.
