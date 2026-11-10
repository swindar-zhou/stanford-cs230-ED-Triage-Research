# Feature groups: more triage information, and patient vs hospital signal (validation 2021)

**Questions.** (1) Section 1 suggested the bottleneck is information, not the loss or decision rule.
Do more triage-time NHAMCS variables help? (2) Is hospital transfer predicted by the patient, or by
the hospital the patient happens to be in?

**Protocol.** Train 2020, validate 2021; 2022 not read. Same LR / XGBoost / MLP recipes as the
baseline (unweighted cross-entropy; XGBoost and MLP 5 seeds). Seven nested feature sets built from
five groups. Targets: critical care, hospital transfer, and admission-or-transfer (1 − P(discharge)).
Metrics: AUROC, AUPRC, recall and PPV at a 5% alert budget (596 alerts). Differences use 500 paired
bootstrap replicates. The `base` set reproduces the section 1 numbers exactly (e.g. LR transfer AUROC
0.752). Full tables: [features_tables.md](features_tables.md). Code: `src/features_v2.py`,
`src/feature_eval.py`, `configs/features_v1.json`.

![Feature groups](figures/feature_groups.png)
![Feature sets](figures/features_set_matrix.png)

Excluded by design: diagnoses, tests, treatments, wait time, visit length, disposition (outcome
leakage); payer and race/ethnicity (fairness); hospital ID and survey weights. A unit test fails if
any of these enter a feature group.

> **Update (section 4, [rigor_results.md](rigor_results.md)).** Hospital-grouped cross-validation shows
> that hospital features still help *medical* transfer on unseen hospitals (about half to two-thirds of
> the gain survives), but the small critical-care gain and LR's admission behaviour were memorisation
> of individual hospitals. Transfer is now split into psychiatric and medical transfer.

## Findings

### 1. Patient information helps critical care and admission modestly

![Recall change vs base](figures/features_recall_delta.png)

| target | best set | model | AUPRC (base → best) | recall @5% (base → best) |
|---|---|---|---:|---:|
| critical care | patient+hospital | XGBoost | 0.140 → 0.175 | 34.4% → 40.1% |
| admission or transfer | patient | XGBoost | 0.489 → 0.558 | 19.4% → 22.2% |
| hospital transfer | patient+hospital | XGBoost | 0.094 → 0.153 | 20.5% → 33.0% |

- **Critical care:** patient groups add about +5 recall points at the same workload (XGBoost and MLP,
  CIs exclude zero). In the nested comparison most of the gain arrives with the arrival group
  (ambulance, transferred in, residence); hospital features add little beyond patient features.
- **Admission or transfer:** each patient group adds a small, consistent gain; chronic-condition
  history is the largest single addition (patient vs base: +0.07 AUPRC for all three models).

### 2. Hospital transfer is driven as much by the hospital as by the patient

![AUPRC ladder](figures/features_auprc_ladder.png)

- Adding the 13 hospital variables to the full patient set raises transfer recall at 5% by
  **+9.5 points for XGBoost [+6.5, +13.0]** and +5.5 for the MLP [+2.9, +8.0]. The same hospital
  variables add little for critical care (+0.012 AUPRC for XGBoost only) and lower admission AUPRC
  (slightly for XGBoost and MLP, strongly for LR).
- In the permutation analysis, hospital features are as important for transfer as the frozen base
  features (AUPRC drop 0.052 vs 0.037 for XGBoost), but near zero for the other targets.
- Hospital features alone are weak (transfer AUROC 0.62): they say *where* transfers are likely,
  not *who*. The gain comes from combining both.

![Group importance](figures/features_group_importance.png)

The raw data show the same pattern. Non-metro hospitals transfer 7.4% of adult visits versus 2.3%
at metro hospitals (2020: 6.9% vs 3.0%), while critical-care admission is not higher there. Ambulance
arrival also raises transfer (5.9% vs 2.4%).

![Where transfers come from](figures/features_transfer_flow.png)

Across 183 validation hospitals, 15 have transfer rates outside 95% binomial limits around the pooled
3.1% (about 9 expected by chance), most at 8–21% with 55–150 sampled visits. 38% of hospitals
recorded no transfers.

![Hospital funnel plot](figures/features_hospital_funnel.png)

### 3. Model notes

- With richer inputs XGBoost is best or tied on every target; the MLP gains more than LR from new
  groups (it was weakest on transfer with base features) but does not overtake XGBoost.
- LR gets *worse* on admission when hospital variables are added (−0.066 AUPRC). A plausible cause is
  that combinations of 13 survey answers act as a fingerprint for individual 2020 hospitals, which
  does not carry over to the 2021 sample. Tree and neural models are less affected. This needs a
  hospital-held-out check before any hospital-feature result is trusted.
- LR fits print a scipy `OptimizeWarning: Unknown solver options: iprint`. This is a
  scipy/scikit-learn version notice about an unused option, not a convergence failure.

## What this means for the project

1. The transfer label mixes patient need with facility capability. Transfer prediction should be
   presented as "likely to need coordination given this hospital", not as clinical need.
   This supports separating "needs higher care" from "this hospital can provide it" (direction B).
2. For a fair comparison, report patient-only and patient+hospital models side by side.
3. Next: hospital-held-out validation (split by hospital within a year) to test whether the
   hospital-feature gain generalises to unseen facilities, then RFV embeddings and a multitask head.

## Limitations

- Validation 2021 early-stops the MLP and is used for all comparisons; the gains are selection-set
  estimates, not confirmatory.
- Hospital codes are not stable across years, so hospital-level overlap between 2020 and 2021 is
  unknown; NHAMCS facility variables are coarse (no bed counts, ICU or specialty capacity).
- Chronic conditions are abstracted from the visit record; availability at triage is assumed.
- Unweighted sample performance; 5% budget is experimental.

## Reproduce

```sh
python -m src.features_v2      # builds data/processed_v2 for 2020 and 2021
python -m src.feature_eval     # ~7 min CPU; writes results/features_v1
python -m src.figures_features # figures + reports/features_tables.md
```
