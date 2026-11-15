# Alignment with the MIMIC-IV-ED benchmark (Xie et al., Sci Data 2022)

Source: [paper](https://doi.org/10.1038/s41597-022-01782-9) and
[nliulab/mimic4ed-benchmark](https://github.com/nliulab/mimic4ed-benchmark) (`extract_master_dataset.py`,
`helpers.py`, `data_general_processing.py`, Task 1/2 notebooks). Demo checks use the open MIMIC-IV-ED
and MIMIC-IV demos (`results/mimic_cohort_demo.json`); demo counts are small and ICU-enriched, so
they show that an issue exists, not how large it is in the full data.

## What the benchmark does

| step | benchmark | this project |
|---|---|---|
| unit | ED stay (`stay_id`) | same |
| exclusions | age < 18; **missing triage acuity** | age < 18; LWBS / eloped / AMA / expired / other (as NHAMCS); missing acuity kept |
| hospitalisation | `hadm_id` not null | `disposition == ADMITTED` with an inpatient unit |
| critical | ICU `intime` ≤ ED `outtime` + 12 h, or in-hospital death | first inpatient unit is ICU (4-class); benchmark composite exported as `bench_critical` |
| split | random 80/20 **by visit** (seed 10) | by patient (80/10/10); benchmark split available as `--split benchmark` |
| vitals | two-tier MIMIC-Extract range rules, °C, median imputation, no indicator | single plausible range, median imputation **with missing indicators** |
| pain | free text → first number; "unable" → NaN | numeric 0–10 plus `pain_status` (numeric / missing / not_reportable / out_of_range) |
| complaint | 10 regex keyword flags | full text (ClinicalBERT); the 10 flags kept as a baseline arm |
| history | prior ED visits, admissions, ICU stays in 30/90/365 d; CCI/ECI from ICD codes of admissions discharged ≤ 5 y before | prior ED / admission / ICU counts added (strictly before arrival); comorbidity indices not yet |
| results (test) | hospitalisation GB AUROC 0.819, MLP 0.822; critical GB 0.880, MLP 0.883; ESI alone 0.711 / 0.804 | — |

## Insights for our processing

1. **`hadm_id` is not proof of admission.** ED-observation encounters receive an `hadm_id`
   (`admission_type = 'EU OBSERVATION'`) even when the patient goes home. In the demo, 15 of 60
   HOME stays and 3 of 5 TRANSFER stays carry one; 12% of the benchmark's "hospitalised" stays are
   not admissions by disposition. The paper's text says observation patients are not counted as
   hospitalised, but the code (`outcome_hospitalization = ~isnull(hadm_id)`) counts them. We keep
   disposition as the label, which matches NHAMCS (`OBSDIS` → discharge, `OBSHOS` → inpatient), and
   report the mismatch in the cohort audit. Benchmark numbers are therefore not directly comparable
   to our admission target, and a reviewer comparing to 0.819 should be told why.
2. **Missing values carry signal; do not drop or silently impute them.** In the demo, any missing
   triage vital: 33% of critical-care stays vs 6–7% of discharges and ward admissions; missing
   acuity 15% vs 3%; non-numeric pain ("unable", "UA", "ett", "Critical") 8/52 critical vs 1/60
   discharges. These are intubated, arrested or unresponsive patients. The benchmark drops stays with
   missing acuity (removing some of the sickest patients) and median-imputes vitals without an
   indicator. We keep missing acuity as a category, add missing indicators, and add `pain_status`.
3. **The benchmark's text features are thin.** Its 10 keyword flags matched 28% of demo chief
   complaints. This is the gap ClinicalBERT can fill, and the benchmark itself is the natural
   baseline: `xgb_keywords` vs `xgb_text` / `fusion` is the clean experiment.
4. **Visit-level random split leaks patients.** 441k visits come from 217k patients; with a random
   visit split the same patient's earlier and later visits sit in train and test. Our patient-level
   split is stricter and may score slightly lower; `--split benchmark` quantifies the gap.
5. **Prior utilisation is a legitimate triage-time feature we were missing.** It is known at arrival
   and ranked in the benchmark's top 10 for hospitalisation. Added: `n_ed_*`, `n_hosp_*`, `n_icu_*`
   for 30/90/365 days, counting only events that began before this arrival (unit-tested).
6. **Our critical-care label agrees with theirs.** On the demo, 51/52 of our critical-care stays meet
   the benchmark's critical outcome; 7 of 97 ward admissions also do (ICU step-up within 12 h or
   in-hospital death). The 4-class label and the composite measure related but different things:
   *where the patient goes from the ED* vs *how sick they turn out to be*.
7. **Deep learning did not beat gradient boosting there either.** MLP ≈ GB on both triage tasks and
   Med2Vec/LSTM were worse, consistent with our NHAMCS findings. The case for a deep model has to come
   from a modality trees handle poorly, here free-text complaints, not from more layers on tabular data.
8. **Report ESI alone.** The benchmark shows nurse triage (ESI) alone reaches AUROC 0.80 for critical
   outcome. Added an `acuity_only` arm so every model is compared with what the triage nurse already provides.

## Added after the first review

- **Charlson comorbidities** (`src/comorbidity.py`): 17 Quan (2005) categories from ICD-9-CM and ICD-10
  codes, the weighted index with the usual hierarchy, and the number of admissions in the look-back.
  Only admissions **discharged before** the ED arrival within 5 years are used (the benchmark's rule);
  implemented from the published code lists, not from the benchmark's GPL code. Unit-tested for both
  code systems and for the timing rule. Elixhauser is not implemented; Charlson covers the conditions
  most tied to acute deterioration and keeps the feature count small.
- **Temporal split** (`--split temporal`): MIMIC shifts each patient's dates, but `anchor_year_group`
  gives the real 3-year window of `anchor_year`, so the stay's real year is known to about +-1 year.
  Default cuts: train <= 2016, validation 2017, test 2018-2019. This mirrors Nguyen et al. (JAMIA 2021,
  Stanford: train 2015-17, validate 2018, test 2019). Returning patients can appear in later splits,
  as in deployment; report the test metrics on all stays and on patients unseen in training.

## Still to do when full access arrives

- Report patient, temporal and benchmark splits and both label definitions in one table, so
  differences from published numbers are explained rather than hidden.
- Check the size of the `hadm_id` / observation discrepancy in the full data (`hadm_id_without_admission`
  in the audit JSON).
- Optional sensitivity label: organ support or death within 24-48 h (vasopressor, invasive ventilation,
  CRRT from `icu.inputevents` / `icu.procedureevents`), which depends less on ICU bed availability than
  the first-unit label.
