# Class-weighting follow-up: validation only

The original outputs remain unchanged and are archived in `results/baseline_v1` with SHA-256 verification. This follow-up reads only 2020 training and 2021 validation data. The 2022 test set was not loaded or evaluated. Existing test results motivated this exploratory follow-up, so a fresh evaluation design is needed for confirmatory claims.

## Protocol fixed before running

For class c, weight = (N / (4 n_c))^alpha, rescaled so the average training-example weight is 1. Counts come only from training: 9,066 discharge, 320 critical care, 1,302 other inpatient, 378 transfer. We tested alpha=0.5 (square-root inverse frequency) and alpha=1 (inverse frequency), for full-feature LR and the same 64-32 MLP. No thresholds were tuned. Preprocessing is fit on training only. MLP checkpoint selection uses weighted validation cross-entropy with the training-derived weights; this objective differs from baseline checkpoint selection and is part of the intervention. Other hyperparameters and seed 230 are held fixed.

Selection rule: highest validation macro-F1 among candidates with positive recall for both critical care and transfer, with an explicit failure fallback if none qualify. Positive recall is a feasibility condition, not a clinical safety target. The selected validation score is optimistic because the same set selected the candidate.

## Same-set comparison

| Model | Macro-F1 | Critical recall | Critical precision | Transfer recall | Transfer precision | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| full_logistic | 0.3083 | 5.8% | 23.9% | 0.0% | 0.0% | 83.5% |
| mlp | 0.2855 | 0.0% | 0.0% | 0.0% | 0.0% | 83.6% |
| logistic_weighted_0.5 | 0.3853 | 23.1% | 14.5% | 14.9% | 15.5% | 77.9% |
| logistic_weighted_1.0 | 0.3249 | 48.0% | 8.6% | 33.2% | 8.1% | 59.0% |
| mlp_weighted_0.5 | 0.3474 | 10.5% | 19.1% | 0.0% | 0.0% | 80.1% |
| mlp_weighted_1.0 | 0.3345 | 51.6% | 11.5% | 22.7% | 6.6% | 63.4% |

Selected candidate: **logistic_weighted_0.5**. Relative to unweighted full LR, validation macro-F1 rises from 0.3083 to 0.3853 (+0.0770). Critical recall rises from 16/277 (5.8%) to 64/277 (23.1%); transfer recall rises from 0/370 to 55/370 (14.9%). Critical precision falls from 23.9% to 14.5%; the selected model generates 377 false critical-care labels and 299 false transfer labels. Accuracy falls from 83.45% to 77.86%. This is a tradeoff, not an unconditional improvement.

The fully weighted MLP raises critical recall from 0% to 51.6% and transfer recall from 0% to 22.7%, but precision is only 11.5% and 6.6%, with 1,103 and 1,189 false positives. Square-root weighting improves MLP macro-F1 to 0.3474 but still identifies no transfers. Stronger weighting therefore does not automatically provide the best balance.

Uncorrected weighted scores should not be interpreted as calibrated natural-prevalence risks. For selected LR, validation log loss worsens from 0.5031 to 0.6358 and top-label ECE from 0.0101 to 0.0851. Classwise calibration and clinical cost thresholds remain untested. No statistical significance or deployability is claimed.

## What this says about bias, sample size, evaluation, and novelty

- **Class imbalance is not itself proof of sampling bias.** Many ED visits end in discharge. We changed the training loss, not the underlying sample size or information content.
- **Selection and measurement bias remain plausible.** The cohort excludes unclear outcomes and unknown admission units. Adult-only selection narrows the target population. Roughly one-third of urgency values are missing/nonstandard. Historical destination reflects local resources and policies as well as illness. None of these is corrected by class weighting.
- **Survey weighting and class weighting are different.** NHAMCS uses a complex probability sample. Our evaluation is unweighted and cannot claim national representativeness. Class weights prioritize errors, not survey representativeness. See [CDC documentation](https://www.cdc.gov/nchs/nhamcs/documentation/index.html).
- **Minority sample sizes are limited:** only 320 critical and 378 transfer examples in training. However, recall changed using the same data, so zero baseline recall cannot be attributed to small sample size alone. A learning curve across training fractions, repeated seeds, and cluster-aware uncertainty would be needed to study data sufficiency.
- **Evaluation (eval)** means measuring predictions against labels that were not used for gradient fitting. Training fits parameters; validation selects hyperparameters/checkpoints; a fresh test assesses the frozen choice. Here the weighted results are validation/selection results, not new test performance. Recall measures missed cases; precision measures false-alarm burden among positive predictions; macro-F1 balances classes; AP measures ranking; calibration assesses probability reliability.
- **Novelty is empirical, not algorithmic.** Class-weighted cross-entropy and LR are standard. Relative to the cited combined-admission endpoint, the project separates transfer and critical admission and quantifies the recall/false-alarm/calibration tradeoff across years. This is an exploratory extension, not a verified first or a new clinical recommendation system. See [Raita et al.](https://doi.org/10.1186/s13054-019-2351-7).

## Confusion matrices

Rows are observed; columns are predicted. Counts describe 2021 validation visits.

### logistic_weighted_0.5

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 8708 | 197 | 800 | 213 |
| critical_care | 100 | 64 | 98 | 15 |
| other_inpatient | 673 | 155 | 448 | 71 |
| hospital_transfer | 207 | 25 | 83 | 55 |

### logistic_weighted_1.0

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 6315 | 935 | 1528 | 1140 |
| critical_care | 29 | 133 | 74 | 41 |
| other_inpatient | 257 | 415 | 461 | 214 |
| hospital_transfer | 86 | 59 | 102 | 123 |

### mlp_weighted_0.5

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 8974 | 43 | 901 | 0 |
| critical_care | 120 | 29 | 128 | 0 |
| other_inpatient | 748 | 59 | 540 | 0 |
| hospital_transfer | 237 | 21 | 112 | 0 |

### mlp_weighted_1.0

| Observed / predicted | community_discharge | critical_care | other_inpatient | hospital_transfer |
| --- | --- | --- | --- | --- |
| community_discharge | 6902 | 600 | 1453 | 963 |
| critical_care | 34 | 143 | 55 | 45 |
| other_inpatient | 327 | 419 | 420 | 181 |
| hospital_transfer | 110 | 84 | 92 | 84 |

## Verification

All four candidates' saved probability arrays were locally re-evaluated against aggregate metrics and confusion matrices. Baseline hashes match both the archive and original outputs. Per-visit arrays remain ignored under `data/` and are not published. Eight pipeline tests passed.
