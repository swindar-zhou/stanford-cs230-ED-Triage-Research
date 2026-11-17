# Stanford ED (MC-MED) results and MIMIC → Stanford external validation

Runs of 2026-11-16 on AWS (m7i-flex.large, CPU). Code at `main` (PRs #4-#6). Five seeds per neural model, early
stopping on validation. **Validation splits only: the locked MC-MED and MIMIC test splits were not scored.**
Every number here comes from the aggregate exports copied back from AWS:

- `results/mcmed_export/`: profile, three cohorts, models on the patient and temporal splits
- `results/mimic_external_export/`: MIMIC-trained models scored on MIMIC and on Stanford
- `results/core_control_export/`: Stanford-trained models restricted to the features both sites share
  (`--core-features`, run on 2026-11-17)

Exported counts under 11 visits are suppressed (—). Figures: `python -m src.figures_mcmed` writes
`reports/figures/mcmed_fig*.{pdf,png}`. The PDFs use Arial with embedded fonts and Nature column widths
(183 mm double, 89 mm single). Colours follow the Alora AI site: purple `#8e6bbf`, coral `#eb8457`,
deep violet `#5b3f8f`, ink `#1e0f2b`. All three were checked for colour-blind separation.

## Summary

1. **Stanford is a high-acuity ED.** 40.6% of visits ended in admission, observation or ICU, against
   17.4% (admission, critical care or transfer) in the US national sample (NHAMCS 2020-21). Probability thresholds tuned on national data
   will not carry over.
2. **ESI alone misses much of the destination signal.**
   - 16.9% of ICU patients were triaged ESI 3-5.
   - 33.6% of ESI 1-2 patients went home.
   - ESI-only AUROC is 0.67 for admission and 0.83-0.84 for ICU.
3. **Triage-time models add a lot.** Admission AUROC rises from 0.674 (ESI only) to 0.842 (fusion).
   ICU AUPRC roughly doubles, from 0.190 to 0.410. With 5% of visits alerted, ICU recall rises from 37%
   to 60%.
4. **Results hold over time.** Training on earlier visits and validating on later ones (temporal split)
   gives the same ranking and nearly the same AUROC.
5. **Observation stays are the grey zone.** Excluding them raises admission AUROC from 0.842 to 0.871.
   Counting them as discharges lowers admission AUPRC from 0.780 to 0.658.
6. **A MIMIC-trained model still helps at Stanford, but it loses accuracy.** Fusion falls from 0.866 to
   0.799 for admission and from 0.930 to 0.885 for ICU. ICU AUPRC halves, from 0.571 to 0.265. The model
   still beats ESI everywhere except ICU AUROC.
7. **Complaint text transfers worst.** Text-only AUROC drops by 0.10 for admission and 0.09 for ICU.
   For ICU at Stanford, the MIMIC fusion model (0.885) ranks below MIMIC tabular-only models (0.895-0.897).
8. **Half the admission gap is missing features, not the hospital.** Restricting Stanford's own model
   to the shared features costs 0.023 admission AUROC (fusion) and 0.033 (XGBoost tabular). Prior
   utilisation and comorbidity carry real signal for admission. For ICU, almost the whole gap is the
   hospital: feature loss costs ≤ 0.005, site shift costs 0.013-0.035 (Figure 5).
9. **Clinical pretraining does not matter here.** ClinicalBERT and general-domain BERT give the same
   results in every setting (difference ≤ 0.003 AUROC).

## Figure 1. What the Stanford data shows before any model

![Figure 1](figures/mcmed_fig1_profile.png)

- **a.** Disposition mix at Stanford (MC-MED, 118,385 visits) and in the US national sample (NHAMCS
  2020-21, closest class). MC-MED records no transfers. NHAMCS has no separate observation class.
- **b.** Disposition within each ESI level. ESI 5 and unknown ESI are not shown because most cells are
  suppressed (< 11).
- **c.** Shares where triage level and disposition disagree.
- **d.** ESI-only AUROC compared with published values. Populations and outcome windows differ, so read
  each row as a direction, not an equal comparison.
- **e.** Discharged patients who returned within 72 h and were admitted, observed or sent to the ICU, by
  ESI level. Dashed line: all discharges (1.7%). In total 5.5% of discharges return within 72 h.
- **f.** Visits with at least one triage vital sign missing, by disposition.

| Measure | MC-MED | Comparison |
|---|---|---|
| Discharged home | 59.3% | NHAMCS 82.6% |
| Admitted (inpatient) | 24.9% | NHAMCS 11.5% (other inpatient) |
| Observation | 13.4% | not a separate class in NHAMCS |
| ICU | 2.3% | NHAMCS 2.6% (critical care) |
| ICU patients triaged ESI 3-5 | 16.9% | |
| ESI 1-2 discharged home | 33.6% | |
| ESI 3 admitted, observed or to ICU | 36.4% | |
| ESI-only AUROC, ICU vs all | 0.83 | Xie 2022 (MIMIC, critical outcome) 0.80 |
| ESI-only AUROC, ICU among admitted | 0.76 | Nguyen 2021 (Stanford, ICU within 24 h) 0.67 |
| ESI-only AUROC, admitted vs discharged | 0.68 | |
| Discharged, back within 72 h | 5.5% | |
| ... and admitted, observed or ICU | 1.7% | label noise in the "discharge" class |
| Any triage vital missing, ICU vs discharge | 10.9% vs 9.0% | ESI unknown: 1.7% vs 0.4% |

## Figure 2. Models trained and validated at Stanford

![Figure 2](figures/mcmed_fig2_stanford_models.png)

Dots show the mean of 5 seeds; horizontal bars show the seed SD, mostly smaller than the dot.

- **Patient split:** MC-MED's own patient-level random split.
- **Temporal split:** MC-MED's chronological split.
- **Observation excluded:** observation stays removed from training and validation.
- **Admission** means inpatient, observation or ICU versus discharge. In the observation-excluded cohort
  it means inpatient or ICU.
- **Dashed line in c:** ICU prevalence, the AUPRC of a random score.

Patient split. Columns are admission AUROC, admission AUPRC, ICU AUROC, ICU AUPRC, and ICU recall when 5%
of visits are alerted:

| Model | Adm AUROC | Adm AUPRC | ICU AUROC | ICU AUPRC | ICU recall @5% |
|---|---|---|---|---|---|
| ESI only (nurse triage) | 0.674 | 0.532 | 0.838 | 0.190 | 0.37 |
| MLP, complaint text only | 0.724 | 0.619 | 0.803 | 0.136 | 0.28 |
| XGBoost, tabular | 0.818 | 0.747 | 0.913 | 0.398 | 0.56 |
| XGBoost + complaint keywords | 0.821 | 0.752 | 0.914 | 0.397 | 0.56 |
| MLP, tabular | 0.821 | 0.751 | 0.913 | 0.396 | 0.57 |
| XGBoost + ClinicalBERT text | 0.832 | 0.764 | 0.918 | 0.392 | 0.58 |
| Fusion, general BERT | 0.841 | 0.778 | 0.924 | 0.408 | 0.59 |
| **Fusion, ClinicalBERT** | **0.842** | **0.780** | **0.924** | **0.410** | **0.60** |

Sensitivity cohorts, fusion with ClinicalBERT:

| Cohort / split | Adm AUROC | Adm AUPRC | ICU AUROC | ICU AUPRC |
|---|---|---|---|---|
| Observation → inpatient, patient split (primary) | 0.842 | 0.780 | 0.924 | 0.410 |
| Observation → inpatient, temporal split | 0.837 | 0.782 | 0.923 | 0.441 |
| Observation → discharge | 0.835 | 0.658 | 0.925 | 0.406 |
| Observation excluded | 0.871 | 0.764 | 0.929 | 0.439 |

## Figure 3. Trained on MIMIC (Boston), tested on Stanford

![Figure 3](figures/mcmed_fig3_cross_site.png)

Each row is one model, trained and selected on MIMIC-IV-ED (patient split):

- **Grey dot:** MIMIC validation.
- **Purple dot:** the same model scored unchanged on Stanford's validation split.
- **Coral ring:** the same model type trained at Stanford on the same shared features (the fair
  comparison).
- **Violet tick:** the same model type trained at Stanford on all features (Figure 2).

| Model | MIMIC Adm AUROC | Stanford Adm AUROC | MIMIC ICU AUROC | Stanford ICU AUROC | MIMIC ICU AUPRC | Stanford ICU AUPRC |
|---|---|---|---|---|---|---|
| ESI only (nurse triage) | 0.706 | 0.673 | 0.843 | 0.838 | 0.243 | 0.152 |
| MLP, complaint text only | 0.796 | 0.696 | 0.864 | 0.770 | 0.374 | 0.102 |
| XGBoost, tabular | 0.813 | 0.776 | 0.907 | 0.896 | 0.471 | 0.288 |
| XGBoost + complaint keywords | 0.823 | 0.774 | 0.907 | 0.897 | 0.472 | 0.289 |
| MLP, tabular | 0.814 | 0.777 | 0.910 | 0.895 | 0.477 | 0.289 |
| XGBoost + ClinicalBERT text | 0.850 | 0.793 | 0.917 | 0.896 | 0.514 | 0.283 |
| Fusion, general BERT | 0.864 | 0.796 | 0.929 | 0.885 | 0.566 | 0.264 |
| Fusion, ClinicalBERT | 0.866 | 0.799 | 0.930 | 0.885 | 0.571 | 0.265 |

## Figure 4. Which inputs lose the most when moving to Stanford

![Figure 4](figures/mcmed_fig4_transfer_gap.png)

The figure shows Stanford AUROC minus MIMIC AUROC for the same MIMIC-trained model:

- **ESI only:** −0.03 admission, −0.005 ICU
- **Tabular (XGBoost):** −0.04 admission, −0.01 ICU
- **Tabular + text (fusion):** −0.07 admission, −0.05 ICU
- **Text only:** −0.10 admission, −0.09 ICU

Triage vitals and ESI transfer well. Free-text complaints do not.
- **MIMIC:** the complaint is typed free text from the triage nurse.
- **MC-MED:** the complaint looks closer to a pick-list entry.

Admission is also defined differently at the two sites. Stanford counts observation stays as admissions;
MIMIC labels come from the hospital record.

## Figure 5. Feature loss vs site shift

![Figure 5](figures/mcmed_fig5_gap_decomposition.png)

The external model sees fewer features than Stanford's own model, so the gap between them has two parts.
The control run trains at Stanford on exactly the external feature set:

- **Feature loss** (violet) = Stanford, all features − Stanford, shared features.
- **Site shift** (coral) = Stanford, shared features − MIMIC-trained model scored at Stanford.

The bar total is the full gap. AUROC, validation split, 5 seeds:

| Model | Adm: all | Adm: shared | Adm: MIMIC→Stanford | ICU: all | ICU: shared | ICU: MIMIC→Stanford |
|---|---|---|---|---|---|---|
| ESI only (nurse triage) | 0.674 | 0.674 | 0.673 | 0.838 | 0.838 | 0.838 |
| MLP, complaint text only | 0.724 | 0.724 | 0.696 | 0.803 | 0.804 | 0.770 |
| XGBoost, tabular | 0.818 | 0.785 | 0.776 | 0.913 | 0.909 | 0.896 |
| XGBoost + complaint keywords | 0.821 | 0.791 | 0.774 | 0.914 | 0.909 | 0.897 |
| MLP, tabular | 0.821 | 0.787 | 0.777 | 0.913 | 0.908 | 0.895 |
| XGBoost + ClinicalBERT text | 0.832 | 0.810 | 0.793 | 0.918 | 0.915 | 0.896 |
| Fusion, general BERT | 0.841 | 0.818 | 0.796 | 0.924 | 0.921 | 0.885 |
| Fusion, ClinicalBERT | 0.842 | 0.819 | 0.799 | 0.924 | 0.920 | 0.885 |

ICU AUPRC for fusion (ClinicalBERT) is 0.410 with all features, 0.389 with shared features and 0.265
after transfer. With 5% of visits alerted, ICU recall is 60%, 57% and 47%.

What the split shows:

- **Admission.** For tabular models, most of the gap is feature loss: 0.033 of 0.042 for XGBoost. Prior
  ED and hospital use and comorbidities, which MIMIC cannot supply in the same form, matter for
  predicting admission. For fusion the gap splits about evenly: 0.023 feature loss, 0.020 site shift.
- **ICU.** Almost all of the gap is site shift. It is largest for models that use complaint text: 0.035
  for fusion, 0.033 for text only, and 0.013 for XGBoost tabular. Vital signs and ESI predict ICU need
  in much the same way in both hospitals. Complaint text does not.
- **ICU AUPRC** is hit harder than AUROC (0.389 → 0.265 for fusion). Ranking moves a little, but the top
  of the list holds fewer ICU patients, consistent with a different case mix and ICU rate.
- **Practical reading.** A model moved to a new hospital keeps most of its ICU ranking, but local
  utilisation history is worth including where available, and the text branch should be retrained or
  recalibrated locally.

## How this relates to prior work

| Study | Data and timing | Outcome | Reported AUROC | What this project adds |
|---|---|---|---|---|
| Xie 2022 (Sci Data) | MIMIC-IV-ED, triage | hospitalisation; critical outcome | GB 0.819 / 0.880; ESI alone 0.711 / 0.804 | the same benchmark features, trained in Boston and **tested at Stanford** |
| Nguyen 2021 | Stanford, at admission order (~4.9 h after ED arrival, with labs) | ICU within 24 h among admitted | full GB 0.88; vitals + ESI 0.82; ESI alone 0.67 | triage time only (no labs); ESI alone 0.76 and models 0.92 for ICU vs all visits on MC-MED |
| Chiacchia 2026 (preprint) | Stanford medical admissions, longitudinal ED data | organ support or death within 48 h | transformer 0.84 (AUPRC 0.20) | an alert-budget view of ICU recall (37% → 60% at a 5% budget) |
| Raita 2019; Hong 2018 | NHAMCS 2007-15; Yale, 3 EDs | hospitalisation, critical care; admission | different endpoints, not numerically comparable (see `related_work.md`) | ESI over- and under-triage measured, plus a second site |

Published values are quoted from `reports/mimic_benchmark_alignment.md` and
`reports/meeting_prep_christian_rose.md`. Populations, prediction times and outcome definitions differ,
so read this table as context, not as a ranking.

Three things are new here:

1. **Measured ESI mismatch at Stanford.** Under-triage of ICU patients is 16.9%. Over-triage (ESI 1-2
   sent home) is 33.6%.
2. **Cross-site test of the same pipeline.** Trained in Boston, tested at Stanford, with the loss broken
   down by input type. Text is the fragile part.
3. **Label-noise bound.** 1.7% of discharges come back within 72 h and are admitted. That bounds how
   clean the "discharge" label can be.

## Caveats

- **Shared features in the external comparison.** `--external` and `--core-features` use only features
  both sites share (`EXTERNAL_DROP`: no prior utilisation, no Charlson comorbidities, no pain). Figure 5
  separates that feature loss from site shift.
- **ESI only, ICU AUPRC, external (0.152) vs internal (0.190).** AUROC is identical (0.838). The two
  logistic fits differ only in how they score tied ESI levels, which moves AUPRC, not ranking.
- **MC-MED has no hospital-transfer class.** The transfer metrics are empty, and the "No positive
  class" warnings in the AWS log come from that target.
- **No confidence intervals yet.** The ± values are seed SDs, not patient-level bootstrap CIs.
- **MC-MED is one academic ED** and covers adult monitored beds only.

## Reproduce

On the AWS instance (see `cloud/aws/README.md`):

```sh
bash cloud/aws/download_mcmed.sh core && bash cloud/aws/run_mcmed.sh
bash cloud/aws/download_mimic.sh && bash cloud/aws/run_mimic_external.sh
bash cloud/aws/run_core_control.sh
```

On a laptop, from the three aggregate exports only:

```sh
python -m src.figures_mcmed
```
