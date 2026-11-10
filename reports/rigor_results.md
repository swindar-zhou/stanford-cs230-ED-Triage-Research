# Evaluation rigor: unseen hospitals, honest intervals, survey weights, calibration, decision curves

**Scope.** Train 2020 / validate 2021; 2022 not read. From here on hospital transfer is split into
**psychiatric** and **medical** transfer ([transfer_types.md](transfer_types.md)), giving a five-class
label. Primary targets: critical care and medical transfer. Code: `src/rigor_eval.py`,
`configs/rigor_v1.json`; full tables in [rigor_tables.md](rigor_tables.md).

## 1. Does performance survive unseen hospitals?

Five-fold cross-validation inside each year, with folds made either by random visits or by
hospital (every visit from a hospital lands in the same fold, so test hospitals are never seen
in training).

![Grouped vs random CV](figures/rigor_cv_grouped.png)

| XGBoost, AUPRC (2021 / 2020) | random folds | hospital-grouped folds |
|---|---:|---:|
| Medical transfer, patient only | 0.069 / 0.068 | 0.054 / 0.059 |
| Medical transfer, patient+hospital | 0.182 / 0.136 | **0.114 / 0.104** |
| Critical care, patient only | 0.187 / 0.260 | **0.184 / 0.235** |
| Critical care, patient+hospital | 0.232 / 0.296 | 0.165 / 0.221 |

- **Random visit folds overstate performance**, most when hospital features are included: the model
  partly memorises individual hospitals.
- **Medical transfer:** about half (2021) to two-thirds (2020) of the hospital-feature gain survives
  unseen hospitals.
  Recall at 5% with grouped folds is 27.7% vs 16.9% without hospital features (2021; 27.5% vs 16.9% in
  2020). Facility type genuinely predicts medical transfer.
- **Critical care:** with unseen hospitals, adding hospital features makes the model *worse* than
  patient features alone in both years. The section 2 gain for critical care was memorisation.
  The same happens to LR for admission-or-transfer (0.576 → 0.521), confirming the "hospital
  fingerprint" explanation from section 2.

## 2. Honest uncertainty: visits cluster within hospitals

![CI width](figures/rigor_ci_width.png)

Resampling whole hospitals instead of single visits widens the 95% intervals for XGBoost
patient+hospital by 1.4–1.7× for recall at 5% (e.g. medical transfer recall [0.268, 0.367] →
[0.235, 0.400]) and up to 1.9× for AUPRC. Earlier sections used visit bootstrap, so their
intervals are somewhat too narrow; the final test will use hospital-cluster bootstrap.

## 3. Survey weights (PATWT)

![Survey weights](figures/rigor_survey_weights.png)

AUROC moves by at most about 0.02 when visits are weighted to national estimates; AUPRC moves by up
to 0.06 (psychiatric transfer, where weighting raises it). The largest practical change is **critical-care recall at 5%**, which drops from 41.0% to 34.5% for XGBoost (32% → 24%
for base LR): heavily sampled critical-care visits are easier to catch than the national mix.
Psychiatric-transfer recall rises under weighting (73% → 84%). Unweighted sample performance
should not be read as national performance.

## 4. Calibration: temperature scaling

A single temperature was fitted on half of the 2021 hospitals and evaluated on the other half
(and vice versa).

![Temperature scaling](figures/rigor_temperature.png)

- CE-trained networks are already calibrated (T ≈ 1.0; nothing to fix).
- Focal-loss probabilities are partly repaired: admission ECE 0.115 → 0.058, transfer 0.032 → 0.018.
- Class-weighted models are **not** fixed by a temperature (α = 1 MLP: admission ECE 0.405 → 0.384).
  Class weighting shifts class priors, which a single scale on the logits cannot undo; it would
  need a per-class bias (prior) correction. Recall at 5% is unchanged by temperature scaling.

## 5. Decision curves: where is a model worth acting on?

Net benefit counts true alerts per visit and subtracts false alerts weighted by the threshold
odds; a model is useful where it beats both "alert everyone" and "alert no one".

![Decision curves](figures/rigor_decision_curves.png)

- **Critical care:** all models add benefit for alert thresholds of about 2–15% risk; XGBoost stays
  positive to about 20%.
- **Medical transfer:** only XGBoost with hospital features stays above zero beyond about a 15%
  threshold; base LR has essentially no net benefit above 8%.
- **Psychiatric transfer:** useful up to about 15% risk.
- **Admission or transfer:** clear benefit over the whole 2–50% range.

## 6. Final test: locked protocol

![Final test](figures/final_test.png)

CDC has not yet released NHAMCS ED 2023 (checked 2026-11-10; files exist through 2022). The protocol
in `configs/final_test_protocol.json` fixes models, features, targets, metrics and the
hospital-cluster bootstrap before any test data are read. Primary test: 2023 when released.
Secondary: 2019, never viewed (backward in time, pre-pandemic). 2022 is only a sensitivity
analysis because it was viewed once in `baseline_v1`.

## Summary for the write-up

1. Use hospital-grouped validation and cluster bootstrap; random-visit evaluation inflates gains.
2. Hospital characteristics help **medical transfer** on unseen hospitals but not critical care.
3. Report survey-weighted metrics alongside sample metrics; critical-care recall is lower nationally.
4. Keep CE training; temperature scaling cannot rescue class-weighted probabilities.
5. Decision curves give a clinically readable range of useful alert thresholds per target.
