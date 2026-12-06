# Deep Learning for ED Triage Destination Prediction

Predicting where emergency department patients go (home, ward, ICU or another hospital) from the
information available at triage. Stanford CS230 final project (Fall 2026) by Swindar Zhou, advised by
[Prof. Alexander Ioannidis](https://profiles.stanford.edu/alexander-ioannidis).

**[Final report (PDF)](reports/final/main.pdf)** · **[Poster (PDF)](reports/poster/main.pdf)** ·
**[Talk to Alora](#working-on-ed-patient-flow-talk-to-alora)** ·
**[Connect on LinkedIn](https://www.linkedin.com/in/swindar-zhou/)**

[![Poster](reports/poster/preview.png)](reports/poster/main.pdf)

> Research code. It is not a clinical decision system and does not recommend where a patient should go.

## Contents

- [Summary](#summary)
- [Data handling](#data-handling)
- [Repository map](#repository-map)
- [Reproduce](#reproduce)
- [Working on ED patient flow? Talk to Alora](#working-on-ed-patient-flow-talk-to-alora)
- [Connect](#connect)
- [Project log](PROJECT_LOG.md)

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

## Data handling

MC-MED and MIMIC-IV are credentialed PhysioNet data. All computation on them ran on an encrypted AWS
instance ([runbook](cloud/aws/README.md)); only aggregate metrics left it, with counts under 11 suppressed.
No row-level restricted data is in this repository, and the aggregate exports are not committed either.
NHAMCS is public and fully reproducible from this repo.

## Repository map

| Path | What is there |
|---|---|
| [`reports/final/`](reports/final/) | Final report (LaTeX + PDF) |
| [`reports/poster/`](reports/poster/) | Poster (LaTeX + PDF) |
| [`reports/figures/`](reports/figures/) | All figures |
| [`src/`](src/) | Cohort building, models, evaluation and figure scripts |
| [`configs/`](configs/) | Experiment and locked-test protocol configs |
| [`cloud/aws/`](cloud/aws/) | Runbook for the credentialed-data runs |
| [`tests/`](tests/) | Unit tests, including feature-leakage checks |
| [`PROJECT_LOG.md`](PROJECT_LOG.md) | Full project log: protocol, follow-up experiments, data terms |

## Reproduce

Python 3.11. The NHAMCS pipeline runs end to end from public CDC files:

```sh
python -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu   # Linux; on macOS use the default index
pip install -r requirements.txt
python -m pytest -q
python -m src.download_data && python -m src.build_cohort && python -m src.experiment
```

| Output | Command |
|---|---|
| Report figures | `python -m src.figures_mcmed`, `python -m src.figures_supplementary`, `python -m src.figures_publication` |
| Final report | `cd reports/final && tectonic main.tex` |
| Poster | `cd reports/poster && tectonic main.tex` |

MC-MED and MIMIC runs need PhysioNet credentialing and follow the [AWS runbook](cloud/aws/README.md).
More detail is in the [project log](PROJECT_LOG.md#reproduce).

## Working on ED patient flow? Talk to Alora

This project asks where an ED patient will go. [**Alora**](https://callalora.ai/) works on what happens
next: getting that patient there.

Alora builds AI-assisted patient transfer coordination software for hospital teams, starting with emergency
interhospital transfers:

- **AI-assisted calls** to receiving facilities
- **Reviewed transfer briefs** and reviewable call summaries
- **Follow-up tracking** until the transfer is settled

It is built for ED physicians, hospitalists and transfer-center teams. Alora supports coordination and
does not make clinical decisions: licensed clinicians decide on transfers, and acceptance happens physician
to physician. Alora is adding a small number of pilot sites.

**Stanford researchers and clinicians:** if you work on ED triage, boarding, interhospital transfer,
hospital capacity or clinical NLP, we would like to hear from you, whether about a research question, a
dataset, or a pilot.

**[Schedule a call](https://callalora.ai/#join)** · [swindar@call-alora.com](mailto:swindar@call-alora.com) ·
[Alora on LinkedIn](https://www.linkedin.com/company/call-alora/)

<sub>Disclosure: Swindar Zhou is a co-founder of Alora AI, Inc. This study is independent coursework;
Alora did not fund it, and the models in this repository are not part of Alora's product.</sub>

## Connect

- LinkedIn: [linkedin.com/in/swindar-zhou](https://www.linkedin.com/in/swindar-zhou/)
- Research questions: [swindar@stanford.edu](mailto:swindar@stanford.edu) or open an issue

Thanks to Prof. Alexander Ioannidis for his support and guidance, and to the CS230 teaching team:
instructors Andrew Ng and Kian Katanforoosh, and course assistant Hyun Dong Lee.
