# Deep Learning for ED Triage Destination Prediction

Stanford CS230 final project (Fall 2026) by Swindar Zhou, supervised by
[Prof. Alexander Ioannidis](https://profiles.stanford.edu/alexander-ioannidis).
**[Read the final report (PDF)](reports/final/main.pdf).**

This is research code. It is not a clinical decision system and does not recommend where a patient should go.

## Summary

At triage, an ED nurse assigns an Emergency Severity Index (ESI) level but does not predict where the patient
will go. From information available at triage (demographics, arrival mode, first vitals, ESI, the chief
complaint and prior utilisation), we predict disposition on three datasets:

| Source | Setting | Visits | Targets |
|---|---|---|---|
| [NHAMCS](https://www.cdc.gov/nchs/nhamcs/) 2020-22 | US national sample (public) | 34,142 | discharge / critical care / inpatient / transfer |
| [MC-MED](https://physionet.org/content/mc-med/) | Stanford ED (credentialed) | 118,385 | admission, ICU |
| [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/) | BIDMC, Boston (credentialed) | 402,356 | admission, ICU |

Models: ESI alone, logistic regression, XGBoost, tabular MLPs, and a fusion network that joins tabular
features with a frozen BERT / ClinicalBERT encoding of the free-text chief complaint.

**Stanford test set (11,665 visits, scored once after all model selection on validation):**

| Model | Admission AUROC | ICU AUROC | ICU recall when alerting 5% of visits |
|---|---|---|---|
| ESI only | 0.683 | 0.812 | 36% |
| XGBoost, tabular | 0.829 | 0.895 | 55% |
| Fusion, general BERT | **0.848** | **0.908** | 59% |
| Fusion, ClinicalBERT | **0.848** | 0.906 | 57% |

Findings:

1. **Triage-time models beat ESI by a wide margin**: +0.165 admission AUROC and +21 points of ICU recall at a fixed 5% alert budget.
2. **Free text helps; clinical pretraining doesn't.** General BERT matches ClinicalBERT within 0.003 AUROC.
3. **Rare destinations are a ranking problem.** Class weighting and focal loss don't beat thresholding a cross-entropy model at the same alert budget, and they make calibration worse.
4. **Transport Boston to Stanford costs 0.04 AUROC.** For ICU this is almost entirely site shift in the text branch: the same complaint wording maps to different outcomes at the two hospitals.

![Stanford test results](reports/figures/mcmed_fig2_stanford_models_test.png)

![Gap decomposition: feature loss vs site shift](reports/figures/mcmed_fig5_gap_decomposition_test.png)

![Why the text branch transfers badly: case mix vs concept shift](reports/figures/supp_fig3_site_shift_mechanism.png)

![NHAMCS patient flow at a 5% alert budget](reports/figures/flow_sankey.png)

<details><summary>Subgroup audit and decision curves (Stanford test)</summary>

![Subgroups](reports/figures/supp_fig1_subgroups.png)

![Decision curves](reports/figures/supp_fig2_decision_curves.png)

</details>

### Data handling

MC-MED and MIMIC-IV are credentialed PhysioNet data. All computation on them ran on an encrypted AWS
instance ([runbook](cloud/aws/README.md)); only aggregate metrics left it, with counts under 11 suppressed.
No row-level restricted data is in this repository, and the aggregate exports are not committed either.
NHAMCS is public and fully reproducible from this repo.

### Report figures

| Figure | Script |
|---|---|
| `reports/figures/mcmed_fig*_test.*` | `python -m src.figures_mcmed` |
| `reports/figures/supp_fig*.*` | `python -m src.figures_supplementary` |
| `reports/figures/pub_*.png` | `python -m src.figures_publication` |

Compile the report with `cd reports/final && latexmk -pdf main.tex` (or `tectonic main.tex`).

The sections below are the project log, from the NHAMCS milestone onward. Numbers in them come from the
validation stage unless stated otherwise; the report uses the locked test results.

## Reproduce

Python 3.11 recommended. Run from this directory:

For a one-command local run: `bash run_local.sh` (requires Python and network access).
On macOS, install PyTorch from the default package index; the CPU-specific index below
is intended for Linux runners.

```sh
python -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q
python -m src.download_data
python -m src.build_cohort
python -m src.experiment
python -m src.report
cd reports/milestone
latexmk -pdf main.tex
```

Alternatively, run **NHAMCS milestone experiment** from GitHub Actions. It installs dependencies,
downloads the three official CDC archives, runs tests, trains all models, compiles the report,
and saves aggregate outputs. Raw/processed visit data are excluded from Git and artifacts.
The local experiment has completed. Read the [reviewed Markdown milestone](reports/milestone/main.md),
[complete results review](reports/complete_results_review.md), and [audit checks](results/review_checks.json).
Full-feature LR has the highest observed test macro-F1 (0.3239); MLP is 0.2886 and predicts
no critical-care or transfer labels under argmax. These are single-seed exploratory results.
The GitHub Actions run was blocked by account billing; these results came from a local run.

## Protocol

- Adult visits, explicit disposition evidence, unknown/conflicting destinations excluded.
- Other inpatient includes stepdown, procedural and psychiatric units; it is not called general ward.
- Both psychiatric and non-psychiatric hospital transfers are included.
- Frozen feature allowlist; outcomes, diagnoses, treatments, length of stay, IDs and year excluded.
- Training-only preprocessing. Validation selects MLP checkpoint. No test-set tuning.
- Majority, urgency-only LR, full LR, XGBoost, MLP, MLP without vitals, MLP without reason code.
- Fixed seed 230; ordinary cross-entropy; all multiclass decisions use argmax.
- Primary metric: macro-F1. Per-class AP, precision/recall, AUROC, calibration and Brier scores included.
- Scores are unweighted sample performance, not US population estimates. Complex survey sampling
  and recurrent hospitals/visits are limitations. Public IDs cannot establish cross-year patient disjointness.
- Do not compare raw scores against papers with different cohorts, labels or splits as if equivalent.

## Data provenance and terms

[CDC NHAMCS official public-use files](https://www.cdc.gov/nchs/nhamcs/documentation/index.html).
Downloads need no PhysioNet approval. Observe CDC public-use confidentiality conditions; do not
attempt re-identification. Dataset terms are separate from code. The repository does not grant
additional rights to CDC data or the supplied NeurIPS template. Archive SHA-256 values are recorded.

## Literature

- Hong et al. (2018), [admission prediction](https://doi.org/10.1371/journal.pone.0201016).
- Raita et al. (2019), [NHAMCS triage outcomes](https://doi.org/10.1186/s13054-019-2351-7).
- Xie et al. (2022), [MIMIC-IV-ED benchmark](https://doi.org/10.1038/s41597-022-01782-9), relevant to the later EHR phase.

## Class-weighting follow-up

Completed four train/validation-only candidates. See [weighted comparison](reports/weighted_results.md)
and the updated [Markdown milestone](reports/milestone/main.md). Original outputs are frozen in
`results/baseline_v1`; no 2022 test evaluation occurred in the follow-up. The selected square-root-weighted
LR improves validation minority recall with substantial false positives. This is not independent test evidence.
Reproduce with `python -m src.weighted_experiment` then `python -m src.report_weighted` after the baseline
archive exists. Do not overwrite the baseline or use the observed test results to tune candidates.

## Alert-budget follow-up

Train/validation only; 2022 not read. Each model ranks visits by P(class) and alerts on the top
1–10% of visits, with 5 seeds and paired bootstrap CIs. Main results: the MLP's 0% rare-class recall
is an argmax artifact (critical-care AUROC 0.839); class weighting is no better than lowering the
threshold at the same alert count, and full weighting reduces transfer ranking quality.
Read the [budget results](reports/budget_results.md) and [tables](reports/budget_tables.md).
Reproduce with `python -m src.budget_eval`, `python -m src.report_budget`,
`python -m src.figures_budget` and `python -m src.figures_flow`.

## Feature-group follow-up

Train/validation only; 2022 not read. Adds triage-time NHAMCS groups (arrival, broad reason codes,
chronic conditions, hospital characteristics) to the frozen baseline features. Patient groups add
about +5 recall points at a 5% budget for critical care; hospital characteristics add +9.5 points
for transfer (XGBoost) but not for critical care, so transfer reflects facility as well as patient.
Read the [feature results](reports/features_results.md) and [tables](reports/features_tables.md).
Reproduce with `python -m src.features_v2`, `python -m src.feature_eval` and
`python -m src.figures_features`.

## Neural-model follow-up

Train/validation only; 2022 not read. Hierarchical reason-code embeddings (module, group, broad,
full code), a factorised "leaves the ED / where to" head, and CE vs weighted CE vs focal loss, on the
patient+hospital features. Reason codes add 5.3 recall points for transfer and the hierarchy beats a
flat embedding (+2.9), but the network does not beat a one-hot MLP and trails XGBoost; the factorised
head has no effect; weighted and focal losses hurt calibration without reliable recall gains.
Read the [neural results](reports/deep_results.md) and [tables](reports/deep_tables.md).
Reproduce with `python -m src.deep_eval` and `python -m src.figures_deep`.

## Psychiatric vs medical transfer and evaluation rigor

Hospital transfer is split into psychiatric and medical transfer ([analysis](reports/transfer_types.md)):
psychiatric transfer follows the complaint, medical transfer follows the facility. Section 4
([rigor results](reports/rigor_results.md), [tables](reports/rigor_tables.md)) adds hospital-grouped
cross-validation, hospital-cluster bootstrap, survey-weighted metrics, temperature scaling and
decision curves. The confirmatory test is locked in `configs/final_test_protocol.json` and has not
been run. Reproduce with `python -m src.transfer_types`, `python -m src.rigor_eval` and
`python -m src.figures_rigor`.

## ClinicalBERT text representations (section 5)

Train/validation only; 2022 not read. Each NHAMCS reason code's official label text (Stata value
labels) is encoded by frozen ClinicalBERT and projected into the network in place of learned code
embeddings. This improves the network on every target (AUPRC +0.015 critical care, +0.019 transfer,
+0.021 admission; critical recall @5% +2.8 points), with the largest gains on rarely seen complaints.
General-domain BERT does equally well, so the gain comes from text-based sharing between related
codes, not clinical pretraining. XGBoost with multi-hot codes remains best for transfer.
Read the [text results](reports/text_results.md). Reproduce with `python -m src.text_eval` and
`python -m src.figures_text` (needs `transformers`; first run downloads the two encoders).

## Stanford ED (MC-MED) and MIMIC → Stanford external validation

Run on AWS on 2026-11-16, validation splits only (final test results are in the summary above). Fusion (triage tabular + ClinicalBERT complaint) reaches
admission AUROC 0.842 and ICU AUROC 0.924 at Stanford, against 0.674 and 0.838 for ESI alone. A model
trained on MIMIC and tested unchanged at Stanford reaches 0.799 and 0.885. Complaint text is the part that
transfers worst. Read the [MC-MED results](reports/mcmed_results.md) (Nature-style figures in
`reports/figures/mcmed_fig*.pdf`, `python -m src.figures_mcmed`).

## MIMIC-IV-ED (pipeline ready)

The open [MIMIC-IV-ED demo](https://physionet.org/content/mimic-iv-ed-demo/2.2/) plus the
[MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/) (`hosp/patients`, `hosp/admissions`,
`hosp/transfers`, `hosp/diagnoses_icd`, `icu/icustays`) under `data/mimic_demo/` exercise the full code path:

```sh
python -m src.mimic_cohort                                   # demo cohort + audit
python -m src.mimic_multimodal --data demo --smoke           # all arms, 1 seed, few epochs
```

With credentialed access (MIMIC-IV-ED 2.2 and MIMIC-IV hosp/icu both need a signed DUA):

```sh
python -m src.mimic_cohort --ed PATH/mimic-iv-ed/2.2/ed --hosp PATH/mimic-iv/3.1 --name full
python -m src.mimic_multimodal --data full                   # frozen-text arms, 5 seeds, validation only
python -m src.mimic_multimodal --data full --split temporal   # train <=2016, select 2017, test 2018-19
python -m src.mimic_multimodal --data full --arms fusion_finetune --device cuda
```

Label mapping, leakage exclusions and the patient-level split are documented in `src/mimic_cohort.py`.
Differences from the Xie et al. (2022) MIMIC-IV-ED benchmark, and what we adopted from it (prior
utilisation, Charlson comorbidities, keyword and acuity-only baselines, temporal and benchmark-split options), are in
[benchmark alignment](reports/mimic_benchmark_alignment.md).
The test split is scored only with `--evaluate-test`. Demo numbers are not results.

**MC-MED (Stanford ED, PhysioNet).** `src/mcmed_cohort.py` builds the same cohort format from MC-MED
(`ED_dispo`: Discharge / ICU / Inpatient / Observation; no transfer class; Celsius temperatures; no pain
score). Cross-site validation trains on one site and scores the other on shared core features:

```sh
python -m src.mcmed_cohort --root PATH/mc-med/1.0.1 --name mcmed        # --observation inpatient|discharge|exclude
python -m src.mimic_multimodal --data full --external mcmed             # MIMIC-trained, scored on Stanford
python -m src.mimic_multimodal --data mcmed --split temporal            # Stanford-only, MC-MED chrono split
```

**Run MC-MED on AWS, not on a laptop:** [cloud/aws/README.md](cloud/aws/README.md). It downloads only the tables
we use (no waveforms), checks their SHA-256 sums, and runs `src.mcmed_profile`. That profile is a model-free
description: destination mix compared with NHAMCS, ESI against destination, informative missingness, 72-hour
bounce-backs after discharge, and observation stays. It then runs the cohorts and models and exports aggregate
results only (counts under 11 suppressed).

**Figures relating this work to published studies** (`python -m src.figures_publication`): recall at
alert budget vs triage level alone, acuity-only vs model AUROC across studies, prediction-time timeline,
missingness by destination, and dataset coverage, all in `reports/figures/pub_*.png`.

![Recall at alert budget](reports/figures/pub_alert_budget_recall.png)

Preparation notes for the Stanford EM conversation (related work by C. Rose and colleagues, how
this project relates, questions, data-access options): [meeting prep](reports/meeting_prep_christian_rose.md).
