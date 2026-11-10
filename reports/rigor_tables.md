# Rigor tables (train 2020 / validation 2021)

## Cross-validation: visit-random vs hospital-grouped (AUPRC, recall at 5%)

| year | model | feature set | target | AUPRC random | AUPRC grouped | recall random | recall grouped |
|---|---|---|---|---:|---:|---:|---:|
| 2020 | logistic | patient | admission_or_transfer | 0.562 | 0.542 | 20.7% | 20.4% |
| 2020 | logistic | patient | critical_care | 0.211 | 0.181 | 37.5% | 32.5% |
| 2020 | logistic | patient | medical_transfer | 0.057 | 0.051 | 17.4% | 16.5% |
| 2020 | logistic | patient | psych_transfer | 0.231 | 0.219 | 67.6% | 65.5% |
| 2020 | logistic | patient+hospital | admission_or_transfer | 0.574 | 0.521 | 20.5% | 18.9% |
| 2020 | logistic | patient+hospital | critical_care | 0.239 | 0.140 | 43.1% | 28.1% |
| 2020 | logistic | patient+hospital | medical_transfer | 0.101 | 0.080 | 31.8% | 25.8% |
| 2020 | logistic | patient+hospital | psych_transfer | 0.224 | 0.204 | 66.9% | 62.7% |
| 2020 | xgboost | patient | admission_or_transfer | 0.583 | 0.563 | 21.3% | 20.6% |
| 2020 | xgboost | patient | critical_care | 0.260 | 0.235 | 40.6% | 38.8% |
| 2020 | xgboost | patient | medical_transfer | 0.068 | 0.059 | 22.0% | 16.9% |
| 2020 | xgboost | patient | psych_transfer | 0.223 | 0.187 | 72.5% | 69.7% |
| 2020 | xgboost | patient+hospital | admission_or_transfer | 0.593 | 0.560 | 21.1% | 20.0% |
| 2020 | xgboost | patient+hospital | critical_care | 0.296 | 0.221 | 45.3% | 38.1% |
| 2020 | xgboost | patient+hospital | medical_transfer | 0.136 | 0.104 | 31.4% | 27.5% |
| 2020 | xgboost | patient+hospital | psych_transfer | 0.224 | 0.187 | 71.8% | 68.3% |
| 2021 | logistic | patient | admission_or_transfer | 0.563 | 0.532 | 22.4% | 21.0% |
| 2021 | logistic | patient | critical_care | 0.173 | 0.154 | 39.7% | 36.8% |
| 2021 | logistic | patient | medical_transfer | 0.073 | 0.060 | 21.3% | 17.6% |
| 2021 | logistic | patient | psych_transfer | 0.170 | 0.130 | 68.9% | 65.0% |
| 2021 | logistic | patient+hospital | admission_or_transfer | 0.576 | 0.521 | 22.6% | 20.7% |
| 2021 | logistic | patient+hospital | critical_care | 0.227 | 0.149 | 43.7% | 35.0% |
| 2021 | logistic | patient+hospital | medical_transfer | 0.159 | 0.080 | 32.6% | 21.3% |
| 2021 | logistic | patient+hospital | psych_transfer | 0.183 | 0.135 | 65.0% | 58.3% |
| 2021 | xgboost | patient | admission_or_transfer | 0.569 | 0.549 | 22.1% | 21.7% |
| 2021 | xgboost | patient | critical_care | 0.187 | 0.184 | 43.7% | 40.8% |
| 2021 | xgboost | patient | medical_transfer | 0.069 | 0.054 | 16.9% | 16.9% |
| 2021 | xgboost | patient | psych_transfer | 0.176 | 0.137 | 73.8% | 72.8% |
| 2021 | xgboost | patient+hospital | admission_or_transfer | 0.587 | 0.549 | 22.4% | 21.6% |
| 2021 | xgboost | patient+hospital | critical_care | 0.232 | 0.165 | 47.3% | 39.4% |
| 2021 | xgboost | patient+hospital | medical_transfer | 0.182 | 0.114 | 38.2% | 27.7% |
| 2021 | xgboost | patient+hospital | psych_transfer | 0.190 | 0.162 | 75.7% | 71.8% |

## 2020 → 2021 models: unweighted vs survey-weighted

| model | target | metric | unweighted | survey-weighted |
|---|---|---|---:|---:|
| lr_base | critical_care | auroc | 0.828 | 0.817 |
| lr_base | critical_care | auprc | 0.128 | 0.121 |
| lr_base | critical_care | recall_at_budget | 0.321 | 0.241 |
| lr_base | medical_transfer | auroc | 0.726 | 0.740 |
| lr_base | medical_transfer | auprc | 0.054 | 0.047 |
| lr_base | medical_transfer | recall_at_budget | 0.157 | 0.176 |
| lr_base | psych_transfer | auroc | 0.914 | 0.925 |
| lr_base | psych_transfer | auprc | 0.132 | 0.188 |
| lr_base | psych_transfer | recall_at_budget | 0.699 | 0.751 |
| lr_base | admission_or_transfer | auroc | 0.806 | 0.816 |
| lr_base | admission_or_transfer | auprc | 0.473 | 0.472 |
| lr_base | admission_or_transfer | recall_at_budget | 0.188 | 0.176 |
| lr_patient_hospital | critical_care | auroc | 0.846 | 0.847 |
| lr_patient_hospital | critical_care | auprc | 0.139 | 0.153 |
| lr_patient_hospital | critical_care | recall_at_budget | 0.336 | 0.330 |
| lr_patient_hospital | medical_transfer | auroc | 0.771 | 0.783 |
| lr_patient_hospital | medical_transfer | auprc | 0.093 | 0.092 |
| lr_patient_hospital | medical_transfer | recall_at_budget | 0.273 | 0.315 |
| lr_patient_hospital | psych_transfer | auroc | 0.911 | 0.932 |
| lr_patient_hospital | psych_transfer | auprc | 0.135 | 0.182 |
| lr_patient_hospital | psych_transfer | recall_at_budget | 0.641 | 0.720 |
| lr_patient_hospital | admission_or_transfer | auroc | 0.811 | 0.818 |
| lr_patient_hospital | admission_or_transfer | auprc | 0.478 | 0.482 |
| lr_patient_hospital | admission_or_transfer | recall_at_budget | 0.182 | 0.182 |
| xgb_patient | critical_care | auroc | 0.869 | 0.863 |
| xgb_patient | critical_care | auprc | 0.163 | 0.144 |
| xgb_patient | critical_care | recall_at_budget | 0.398 | 0.316 |
| xgb_patient | medical_transfer | auroc | 0.756 | 0.745 |
| xgb_patient | medical_transfer | auprc | 0.061 | 0.048 |
| xgb_patient | medical_transfer | recall_at_budget | 0.197 | 0.206 |
| xgb_patient | psych_transfer | auroc | 0.946 | 0.952 |
| xgb_patient | psych_transfer | auprc | 0.170 | 0.205 |
| xgb_patient | psych_transfer | recall_at_budget | 0.759 | 0.859 |
| xgb_patient | admission_or_transfer | auroc | 0.840 | 0.853 |
| xgb_patient | admission_or_transfer | auprc | 0.556 | 0.573 |
| xgb_patient | admission_or_transfer | recall_at_budget | 0.218 | 0.222 |
| xgb_patient_hospital | critical_care | auroc | 0.874 | 0.869 |
| xgb_patient_hospital | critical_care | auprc | 0.179 | 0.164 |
| xgb_patient_hospital | critical_care | recall_at_budget | 0.410 | 0.345 |
| xgb_patient_hospital | medical_transfer | auroc | 0.792 | 0.791 |
| xgb_patient_hospital | medical_transfer | auprc | 0.132 | 0.111 |
| xgb_patient_hospital | medical_transfer | recall_at_budget | 0.318 | 0.333 |
| xgb_patient_hospital | psych_transfer | auroc | 0.941 | 0.948 |
| xgb_patient_hospital | psych_transfer | auprc | 0.149 | 0.183 |
| xgb_patient_hospital | psych_transfer | recall_at_budget | 0.734 | 0.844 |
| xgb_patient_hospital | admission_or_transfer | auroc | 0.835 | 0.845 |
| xgb_patient_hospital | admission_or_transfer | auprc | 0.543 | 0.552 |
| xgb_patient_hospital | admission_or_transfer | recall_at_budget | 0.215 | 0.214 |

## 95% CIs, XGBoost patient+hospital: visit vs hospital-cluster bootstrap

| target | metric | visit CI | cluster CI |
|---|---|---:|---:|
| admission_or_transfer | auprc | [0.521, 0.566] | [0.499, 0.582] |
| admission_or_transfer | auroc | [0.826, 0.845] | [0.820, 0.848] |
| admission_or_transfer | recall_at_budget | [0.205, 0.226] | [0.199, 0.232] |
| critical_care | auprc | [0.143, 0.222] | [0.136, 0.225] |
| critical_care | auroc | [0.852, 0.893] | [0.849, 0.896] |
| critical_care | recall_at_budget | [0.354, 0.459] | [0.336, 0.486] |
| medical_transfer | auprc | [0.104, 0.175] | [0.081, 0.191] |
| medical_transfer | auroc | [0.763, 0.820] | [0.742, 0.837] |
| medical_transfer | recall_at_budget | [0.268, 0.367] | [0.235, 0.400] |
| psych_transfer | auprc | [0.111, 0.213] | [0.113, 0.204] |
| psych_transfer | auroc | [0.915, 0.962] | [0.916, 0.963] |
| psych_transfer | recall_at_budget | [0.655, 0.816] | [0.614, 0.841] |

## Temperature scaling (mean over seeds)

| model | target | T (half A / B) | ECE before | ECE after | recall@5% before | after |
|---|---|---:|---:|---:|---:|---:|
| hier_emb (section 3) | admission_or_transfer | 1.01 / 1.03 | 0.0151 | 0.0148 | 21.4% | 21.4% |
| hier_emb (section 3) | critical_care | 1.01 / 1.03 | 0.0037 | 0.0038 | 35.0% | 35.1% |
| hier_emb (section 3) | hospital_transfer | 1.01 / 1.03 | 0.0027 | 0.0034 | 25.6% | 25.5% |
| hier_emb_focal (section 3) | admission_or_transfer | 0.74 / 0.79 | 0.1147 | 0.0579 | 20.6% | 20.6% |
| hier_emb_focal (section 3) | critical_care | 0.74 / 0.79 | 0.0118 | 0.0132 | 35.4% | 35.4% |
| hier_emb_focal (section 3) | hospital_transfer | 0.74 / 0.79 | 0.0322 | 0.0178 | 20.8% | 21.7% |
| hier_emb_weighted (section 3) | admission_or_transfer | 0.74 / 0.79 | 0.1336 | 0.0903 | 21.1% | 21.1% |
| hier_emb_weighted (section 3) | critical_care | 0.74 / 0.79 | 0.0316 | 0.0216 | 37.9% | 37.4% |
| hier_emb_weighted (section 3) | hospital_transfer | 0.74 / 0.79 | 0.0562 | 0.0348 | 24.2% | 24.8% |
| mlp_ce (section 1) | admission_or_transfer | 0.99 / 0.99 | 0.0144 | 0.0139 | 19.0% | 19.0% |
| mlp_ce (section 1) | critical_care | 0.99 / 0.99 | 0.0052 | 0.0048 | 30.3% | 30.4% |
| mlp_ce (section 1) | hospital_transfer | 0.99 / 0.99 | 0.0027 | 0.0019 | 16.4% | 16.3% |
| mlp_w1.0 (section 1) | admission_or_transfer | 0.85 / 0.88 | 0.4052 | 0.3844 | 19.2% | 19.2% |
| mlp_w1.0 (section 1) | critical_care | 0.85 / 0.88 | 0.1185 | 0.1136 | 30.6% | 30.6% |
| mlp_w1.0 (section 1) | hospital_transfer | 0.85 / 0.88 | 0.1902 | 0.1810 | 17.9% | 17.7% |
