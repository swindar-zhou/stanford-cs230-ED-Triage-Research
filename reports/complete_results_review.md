# Complete results review

All 14 saved confusion matrices agree with their count-based metrics. Cohort accounting, split identity hashes, and archive hashes passed. No model was retrained.

Probability-based metrics are reported from the original execution, not independently reconstructed: per-visit probabilities were not saved. No statistical significance is claimed.

| Model | Split | Accuracy | Macro-F1 | Macro-AUROC | Log loss | Brier | Top-label ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| majority | validation | 0.8326 | 0.2272 | 0.5000 | 6.0335 | 0.3348 | 0.1674 |
| majority | test | 0.8288 | 0.2266 | 0.5000 | 6.1698 | 0.3424 | 0.1712 |
| triage_logistic | validation | 0.8326 | 0.2272 | 0.6518 | 0.5617 | 0.2793 | 0.0206 |
| triage_logistic | test | 0.8288 | 0.2266 | 0.6803 | 0.5586 | 0.2797 | 0.0137 |
| full_logistic | validation | 0.8345 | 0.3083 | 0.7915 | 0.5031 | 0.2534 | 0.0101 |
| full_logistic | test | 0.8310 | 0.3239 | 0.7892 | 0.5050 | 0.2563 | 0.0088 |
| xgboost | validation | 0.8364 | 0.2933 | 0.7916 | 0.5000 | 0.2510 | 0.0161 |
| xgboost | test | 0.8320 | 0.3037 | 0.7845 | 0.5084 | 0.2572 | 0.0126 |
| mlp | validation | 0.8360 | 0.2855 | 0.7934 | 0.4989 | 0.2518 | 0.0124 |
| mlp | test | 0.8332 | 0.2886 | 0.7935 | 0.5035 | 0.2549 | 0.0130 |
| mlp_no_vitals | validation | 0.8345 | 0.2420 | 0.7803 | 0.5078 | 0.2554 | 0.0104 |
| mlp_no_vitals | test | 0.8303 | 0.2419 | 0.7804 | 0.5133 | 0.2591 | 0.0091 |
| mlp_no_reason | validation | 0.8346 | 0.2701 | 0.7558 | 0.5200 | 0.2601 | 0.0093 |
| mlp_no_reason | test | 0.8312 | 0.2708 | 0.7569 | 0.5236 | 0.2630 | 0.0119 |

## All confusion matrices

Rows = observed; columns = predicted. Zero precision for an unpredicted class is a reporting convention (`zero_division=0`), not an estimated positive predictive value.

### majority_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9918 | 0 | 0 | 0 |
| critical_care | 277 | 0 | 0 | 0 |
| other_inpatient | 1347 | 0 | 0 | 0 |
| hospital_transfer | 370 | 0 | 0 | 0 |

### majority_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9253 | 0 | 0 | 0 |
| critical_care | 329 | 0 | 0 | 0 |
| other_inpatient | 1318 | 0 | 0 | 0 |
| hospital_transfer | 264 | 0 | 0 | 0 |

### triage_logistic_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9918 | 0 | 0 | 0 |
| critical_care | 277 | 0 | 0 | 0 |
| other_inpatient | 1347 | 0 | 0 | 0 |
| hospital_transfer | 370 | 0 | 0 | 0 |

### triage_logistic_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9253 | 0 | 0 | 0 |
| critical_care | 329 | 0 | 0 | 0 |
| other_inpatient | 1318 | 0 | 0 | 0 |
| hospital_transfer | 264 | 0 | 0 | 0 |

### full_logistic_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9718 | 17 | 182 | 1 |
| critical_care | 209 | 16 | 52 | 0 |
| other_inpatient | 1114 | 25 | 207 | 1 |
| hospital_transfer | 324 | 9 | 37 | 0 |

### full_logistic_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9043 | 19 | 185 | 6 |
| critical_care | 245 | 27 | 57 | 0 |
| other_inpatient | 1090 | 23 | 204 | 1 |
| hospital_transfer | 234 | 1 | 26 | 3 |

### xgboost_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9807 | 16 | 87 | 8 |
| critical_care | 204 | 12 | 60 | 1 |
| other_inpatient | 1184 | 16 | 141 | 6 |
| hospital_transfer | 334 | 5 | 28 | 3 |

### xgboost_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9123 | 11 | 113 | 6 |
| critical_care | 253 | 20 | 56 | 0 |
| other_inpatient | 1148 | 25 | 141 | 4 |
| hospital_transfer | 240 | 3 | 17 | 4 |

### mlp_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9748 | 0 | 170 | 0 |
| critical_care | 201 | 0 | 76 | 0 |
| other_inpatient | 1136 | 0 | 211 | 0 |
| hospital_transfer | 322 | 0 | 48 | 0 |

### mlp_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9082 | 0 | 171 | 0 |
| critical_care | 243 | 0 | 86 | 0 |
| other_inpatient | 1098 | 0 | 220 | 0 |
| hospital_transfer | 245 | 0 | 19 | 0 |

### mlp_no_vitals_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9900 | 0 | 18 | 0 |
| critical_care | 254 | 0 | 23 | 0 |
| other_inpatient | 1306 | 0 | 41 | 0 |
| hospital_transfer | 366 | 0 | 4 | 0 |

### mlp_no_vitals_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9228 | 0 | 25 | 0 |
| critical_care | 314 | 0 | 15 | 0 |
| other_inpatient | 1276 | 0 | 42 | 0 |
| hospital_transfer | 261 | 0 | 3 | 0 |

### mlp_no_reason_validation

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9806 | 1 | 111 | 0 |
| critical_care | 219 | 1 | 57 | 0 |
| other_inpatient | 1212 | 0 | 135 | 0 |
| hospital_transfer | 343 | 0 | 27 | 0 |

### mlp_no_reason_test

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 9142 | 0 | 111 | 0 |
| critical_care | 268 | 1 | 60 | 0 |
| other_inpatient | 1179 | 2 | 137 | 0 |
| hospital_transfer | 251 | 0 | 13 | 0 |

## Interpretation

Full logistic regression has the highest observed macro-F1 in both validation (0.3083) and test (0.3239). MLP has slightly higher test macro-AUROC (0.7935) but lower macro-F1 (0.2886). Ranking and argmax classification answer different questions.

The full MLP predicts only discharge (10,668 visits) and other inpatient admission (496). It predicts zero critical-care or transfer labels. Among 329 critical-care visits, 243 are assigned discharge and 86 other inpatient; among 264 transfers, 245 are assigned discharge and 19 other inpatient. These are retrospective errors, not actual clinical decisions.

Full logistic regression identifies 27/329 critical-care visits and 3/264 transfers; XGBoost identifies 20/329 and 4/264 respectively. Thus the baseline winner also has poor minority recall.

MLP test top-label ECE is 0.0130, but this aggregate is dominated by frequent classes and does not demonstrate well-calibrated ICU/transfer probabilities. Classwise calibration remains future work. Urgency-only LR always predicts discharge under argmax, despite nonconstant probabilities and AUROC above 0.5.

The user-reported run emitted an unknown SciPy solver-option warning for `iprint` and completed; this is not evidence of a failed fit. Saved outputs do not retain convergence diagnostics, so convergence is not independently certified here. The exact executed environment is recorded in results/environment.txt (Python 3.13.5).
